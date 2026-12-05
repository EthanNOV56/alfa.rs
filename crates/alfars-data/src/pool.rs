use super::feed::event_timestamp;
use super::types::*;
use alfars_core::time::{
    Date, DateRange, Duration, Frequency, Timestamp, TradingDate, VisibilityCtx,
};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

fn read_infallible<T>(lock: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    lock.read().unwrap_or_else(PoisonError::into_inner) // prod-check: allow-poison-recover
}

fn write_infallible<T>(lock: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    lock.write().unwrap_or_else(PoisonError::into_inner) // prod-check: allow-poison-recover
}

use super::archive::Archive;
use super::master::Master;
use super::registry::DatasetRegistry;

// cr-064: rows are date × instrument standard-table rows (the cr-057beta
// date-keyed single-symbol row model is retired; CleanRow.instrument was
// already the axis — the Pool no longer drops it at decode).
type ColumnRow = (
    Date,
    InstrumentId,
    Vec<(FieldName, f64)>,
    Vec<(FieldName, MissingReason)>,
);
type ColumnRows = Vec<ColumnRow>;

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
struct ColumnarTable {
    dates: Vec<Date>,
    instruments: Vec<InstrumentId>,
    field_names: Vec<FieldName>,
    field_index: HashMap<String, usize>,
    values: Vec<Vec<f64>>,
    missing_codes: Vec<Vec<u8>>,
    missing_reasons: Vec<MissingReason>,
    overflow_reasons: HashMap<(usize, usize), MissingReason>,
    /// Tracks which dates have been materialized per canonical field name so
    /// projected incremental syncs skip already-resident columns.
    materialized_columns: HashMap<String, HashSet<Date>>,
}

const CELL_PRESENT: u8 = 0;
const CELL_ABSENT: u8 = 1;
const CELL_REASON_BASE: u8 = 2;
const CELL_REASON_OVERFLOW: u8 = 255;

impl ColumnarTable {
    fn len(&self) -> usize {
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

    fn reason_at(&self, col: usize, row: usize) -> Option<MissingReason> {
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

    fn push_row(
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

    fn push_rows_batch(&mut self, rows: ColumnRows, mark_columns: Option<&[String]>) {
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

    fn merge_projected_rows(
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
    fn merge_projected_columnar(&mut self, batch: ColumnarBatch, mark_columns: Option<&[String]>) {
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

    fn remove_dates(&mut self, dates: &HashSet<Date>) {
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

    fn materialize_row(&self, row_idx: usize) -> ColumnRow {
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

    fn retained_bytes(&self) -> u64 {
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

type ColumnMap = RwLock<HashMap<DatasetHandle, ColumnarTable>>;
type VectorMap = RwLock<HashMap<DatasetHandle, Vec<VectorField>>>;
type NeighborMap = RwLock<HashMap<DatasetHandle, Vec<(InstrumentId, Vec<NeighborEntry>)>>>;
type EventMap = RwLock<HashMap<DatasetHandle, Vec<(InstrumentId, Vec<FeedEvent>)>>>;

#[derive(Debug, Clone, PartialEq)]
struct PoolSnapshotRecord {
    members: Vec<InstrumentId>,
    version: DataVersion,
}

/// Data-owned proof that a complete explicit `PoolContract` has passed the
/// canonical Pool validator. Private fields prevent callers from substituting
/// an opaque fingerprint for the resolved contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedExplicitUniverseSelection {
    contract_fingerprint: String,
}

impl ResolvedExplicitUniverseSelection {
    pub fn contract_fingerprint(&self) -> &str {
        &self.contract_fingerprint
    }
}

type MembershipMap = RwLock<HashMap<PoolMembershipKey, BTreeMap<Timestamp, PoolSnapshotRecord>>>;

pub struct Pool {
    members: MembershipMap,
    columns: ColumnMap,
    vectors: VectorMap,
    neighbors: NeighborMap,
    events: EventMap,
    coverage: RwLock<HashMap<DatasetHandle, CoverageDecl>>,
    /// cr-057alpha §B: the archive is held, no longer dropped — composite
    /// slices take their version from it (`try_current_version`, never a
    /// panic) and the stale check compares member current versions against
    /// the materialized lineage inputs through it. cr-057beta §B: held
    /// shared (`Arc`, the same share the Feed holds) instead of borrowed —
    /// the lab retains the assembled env plus the long-lived row-face Pool
    /// in one struct, which a borrowing Pool makes self-referential.
    archive: Arc<Archive>,
    registry: DatasetRegistry,
    /// cr-057alpha §B: handles declared/known as composite; the slice
    /// composite branch keys off this set (a composite never stitched is
    /// still a composite — its query is `Unmaterialized`, not an empty
    /// physical slice). Pre-populated at construction from the registry
    /// (T-3: the guarantee is structural, not caller discipline);
    /// `mark_composite` remains for composites registered after Pool
    /// construction (stitch re-marks, idempotently).
    composites: RwLock<HashSet<DatasetHandle>>,
    /// Data-owned calendar and symbol registry needed by derived Panel owners.
    /// They are bound only by `AssembledDataEnv::pool`, never caller supplied
    /// at a financial calculation boundary.
    bound_calendar: RwLock<Option<Arc<BoundCalendar>>>,
    symbol_ids: RwLock<BTreeMap<u64, String>>,
    research_only_sources: RwLock<BTreeSet<SourceId>>,
    default_version: DataVersion,
}

impl Pool {
    pub fn new(archive: Arc<Archive>, _master: &Master, registry: &DatasetRegistry) -> Self {
        Self {
            members: RwLock::new(HashMap::new()),
            columns: RwLock::new(HashMap::new()),
            vectors: RwLock::new(HashMap::new()),
            neighbors: RwLock::new(HashMap::new()),
            events: RwLock::new(HashMap::new()),
            coverage: RwLock::new(HashMap::new()),
            archive,
            registry: registry.clone(),
            composites: RwLock::new(registry.composite_handles().into_iter().collect()),
            bound_calendar: RwLock::new(None),
            symbol_ids: RwLock::new(BTreeMap::new()),
            research_only_sources: RwLock::new(registry.research_only_sources().clone()),
            default_version: DataVersion {
                // DEBT-038: all-zero default version must not be returned as real
                dataset: DatasetHandle(0),
                schema: SchemaVersion { major: 1, minor: 0 },
                fingerprint: String::new(),
                created_at: Timestamp::from_micros(0),
                supersedes: None,
            },
        }
    }

    fn require_ordinary_dataset(&self, dataset: &DatasetHandle) -> Result<(), DataError> {
        let restricted = self
            .research_only_sources
            .read()
            .map_err(|_| DataError::Internal {
                reason: "pool research_only_sources lock poisoned".to_string(),
            })?;
        if restricted.is_empty() {
            return Ok(());
        }
        let rejected = if let Some(descriptor) = self.registry.find(dataset) {
            restricted.contains(&descriptor.source)
        } else if let Some(composite) = self.registry.composite(dataset) {
            // Registry rejects nested composites; every field names a physical member.
            for field in &composite.decl.fields {
                let descriptor =
                    self.registry
                        .find(&field.from)
                        .ok_or_else(|| DataError::Contract {
                            detail: "composite physical member is absent".into(),
                        })?;
                if restricted.contains(&descriptor.source) {
                    return Err(DataError::Contract {
                        detail: "security code history requires bounded research owners; ordinary composite reads are unsupported".into(),
                    });
                }
            }
            false
        } else {
            return Err(DataError::UnknownReference {
                kind: ReferenceKind::Dataset,
                key: format!("{dataset:?}"),
            });
        };
        if rejected {
            return Err(DataError::Contract {
                detail: "security code history requires bounded research owners; ordinary Pool reads are unsupported".into(),
            });
        }
        Ok(())
    }

    pub fn bind_panel_authority(
        &self,
        calendar: Option<Arc<BoundCalendar>>,
        symbol_ids: BTreeMap<u64, String>,
    ) {
        *write_infallible(&self.bound_calendar) = calendar;
        *write_infallible(&self.symbol_ids) = symbol_ids;
    }

    pub fn bound_panel_calendar(&self) -> Option<Arc<BoundCalendar>> {
        self.bound_calendar.read().ok()?.clone()
    }

    pub fn bound_symbol_ids(&self) -> BTreeMap<u64, String> {
        let mut symbols = read_infallible(&self.symbol_ids).clone();
        // File-backed sources discover instruments while DataSync
        // materializes rows, after the startup registry snapshot was bound.
        // Merge those Data-owned row identities so derived Panel owners do
        // not reject a legitimate post-startup instrument as caller-unknown.
        for table in read_infallible(&self.columns).values() {
            for &instrument in &table.instruments {
                symbols
                    .entry(instrument.as_u64())
                    .or_insert_with(|| format!("instrument-{}", instrument.as_u64()));
            }
        }
        symbols
    }

    pub fn panel_registry(&self) -> &DatasetRegistry {
        &self.registry
    }

    /// Resolve the complete explicit contract through Data before Expr may
    /// include its identity in a stable factor release.
    pub fn resolve_explicit_selection(
        &self,
        contract: &PoolContract,
    ) -> Result<ResolvedExplicitUniverseSelection, DataError> {
        if !matches!(contract.base, PoolBase::Explicit(_)) {
            return Err(DataError::Internal {
                reason: "explicit universe selection requires PoolBase::Explicit".to_string(),
            });
        }
        Ok(ResolvedExplicitUniverseSelection {
            contract_fingerprint: pool_contract_fingerprint(contract)?,
        })
    }

    pub fn publish_snapshot(
        &self,
        contract: &PoolContract,
        at: Timestamp,
        members: Vec<InstrumentId>,
        version: DataVersion,
    ) -> Result<(), DataError> {
        if matches!(contract.base, PoolBase::Explicit(_)) {
            return Err(DataError::Internal {
                reason: "explicit PoolContract membership is not published".to_string(),
            });
        }
        if !members.windows(2).all(|pair| pair[0] < pair[1]) {
            return Err(DataError::Internal {
                reason: "published pool members must be strictly increasing and unique".to_string(),
            });
        }
        if version.dataset.0 == 0 || version.fingerprint.is_empty() {
            return Err(DataError::Internal {
                reason: "published pool snapshot requires a non-placeholder DataVersion"
                    .to_string(),
            });
        }
        let key = pool_membership_key(contract)?;
        let record = PoolSnapshotRecord { members, version };
        let mut all_members = self.members.write().map_err(|_| DataError::Internal {
            reason: "pool members lock poisoned".to_string(),
        })?;
        let timeline = all_members.entry(key).or_default();
        match timeline.get(&at) {
            Some(existing) if existing == &record => Ok(()),
            Some(_) => Err(DataError::Internal {
                reason: format!(
                    "non-idempotent pool snapshot publication at {}",
                    at.micros()
                ),
            }),
            None => {
                timeline.insert(at, record);
                Ok(())
            }
        }
    }

    pub fn insert_row(
        &self,
        dataset: DatasetHandle,
        date: Date,
        instrument: InstrumentId,
        fields: Vec<(FieldName, f64)>,
        missing: Vec<(FieldName, MissingReason)>,
    ) {
        write_infallible(&self.columns)
            .entry(dataset)
            .or_default()
            .push_row(date, instrument, fields, missing);
    }

    pub fn insert_rows_batch(
        &self,
        dataset: DatasetHandle,
        rows: ColumnRows,
        mark_columns: Option<&[String]>,
    ) {
        write_infallible(&self.columns)
            .entry(dataset)
            .or_default()
            .push_rows_batch(rows, mark_columns);
    }

    pub fn merge_projected_rows(
        &self,
        dataset: DatasetHandle,
        pulled_dates: &HashSet<Date>,
        rows: ColumnRows,
        projected_columns: &[String],
    ) {
        write_infallible(&self.columns)
            .entry(dataset)
            .or_default()
            .merge_projected_rows(pulled_dates, rows, projected_columns);
    }

    pub fn merge_projected_columnar(
        &self,
        dataset: DatasetHandle,
        batch: ColumnarBatch,
        mark_columns: Option<&[String]>,
    ) {
        write_infallible(&self.columns)
            .entry(dataset)
            .or_default()
            .merge_projected_columnar(batch, mark_columns);
    }

    pub fn replace_columnar(
        &self,
        dataset: DatasetHandle,
        batch: ColumnarBatch,
        mark_columns: Option<&[String]>,
    ) {
        let mut guard = write_infallible(&self.columns);
        let table = guard.entry(dataset).or_default();
        *table = ColumnarTable::default();
        table.merge_projected_columnar(batch, mark_columns);
    }

    /// Return the subset of `expected_dates` for which at least one column in
    /// `required_columns` has not yet been materialized into `dataset`.
    pub fn missing_dates_for_columns(
        &self,
        dataset: &DatasetHandle,
        required_columns: &[String],
        expected_dates: &[Date],
    ) -> Vec<Date> {
        let columns = read_infallible(&self.columns);
        let Some(table) = columns.get(dataset) else {
            return expected_dates.to_vec();
        };
        if required_columns.is_empty() {
            return Vec::new();
        }
        expected_dates
            .iter()
            .copied()
            .filter(|d| {
                required_columns.iter().any(|col| {
                    table
                        .materialized_columns
                        .get(col)
                        .is_none_or(|dates| !dates.contains(d))
                })
            })
            .collect()
    }

    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    pub fn insert_vector(&self, dataset: DatasetHandle, field: VectorField) {
        write_infallible(&self.vectors)
            .entry(dataset)
            .or_default()
            .push(field);
    }

    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    pub fn insert_neighbors(
        &self,
        dataset: DatasetHandle,
        key: InstrumentId,
        entries: Vec<NeighborEntry>,
    ) {
        write_infallible(&self.neighbors)
            .entry(dataset)
            .or_default()
            .push((key, entries));
    }

    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    pub fn insert_events(
        &self,
        dataset: DatasetHandle,
        events: Vec<(InstrumentId, Vec<FeedEvent>)>,
    ) {
        write_infallible(&self.events).insert(dataset, events);
    }

    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    pub fn insert_coverage(&self, dataset: DatasetHandle, decl: CoverageDecl) {
        write_infallible(&self.coverage).insert(dataset, decl);
    }

    /// cr-057alpha §B: mark a handle as composite — `Pool::new` pre-marks
    /// every composite registered at construction (T-3), so this channel
    /// remains only for composites registered AFTER the Pool exists;
    /// `Feed::stitch_composite` re-marks at materialization (idempotent).
    /// The slice composite branch keys off this set (a never-stitched
    /// composite still resolves here, so its query is `Unmaterialized`,
    /// not an empty physical slice).
    pub fn mark_composite(&self, dataset: DatasetHandle) {
        write_infallible(&self.composites).insert(dataset);
    }

    /// cr-057alpha §B: raw columnar rows of a dataset — stitch reads member
    /// rows through this channel (the archive intentionally has no data
    /// read face, review-2 F-9).
    pub fn column_rows(&self, dataset: &DatasetHandle) -> ColumnRows {
        read_infallible(&self.columns)
            .get(dataset)
            .map(|table| (0..table.len()).map(|i| table.materialize_row(i)).collect())
            .unwrap_or_default()
    }

    /// Incremental-sync rollback snapshot: only the rows whose dates the pull
    /// actually returned can be mutated by the reload, so the pre-load copy
    /// is bounded by those dates instead of cloning the whole retained
    /// dataset on every chunk.
    pub fn column_rows_for_dates(
        &self,
        dataset: &DatasetHandle,
        dates: &HashSet<Date>,
    ) -> ColumnRows {
        read_infallible(&self.columns)
            .get(dataset)
            .map(|table| {
                table
                    .dates
                    .iter()
                    .enumerate()
                    .filter(|(_, d)| dates.contains(d))
                    .map(|(i, _)| table.materialize_row(i))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Conservative retained-bytes accounting for the columnar Pool plus the
    /// archive's compact physical entries. Charges actual Vec capacities across
    /// dates, instruments, dense f64/u8 columns, interned field metadata, and
    /// coverage sets.
    pub fn versions_compatible_under_projection(
        &self,
        dataset_name: &str,
        fp_a: &str,
        fp_b: &str,
    ) -> bool {
        let Ok(handle) = self.registry.resolve(dataset_name) else {
            return false;
        };
        self.archive
            .versions_compatible_under_projection(handle, fp_a, fp_b)
    }

    pub fn retained_data_bytes(&self) -> u64 {
        let columns = read_infallible(&self.columns);
        let mut bytes = 0_u64;
        for table in columns.values() {
            bytes = bytes.saturating_add(table.retained_bytes());
        }
        bytes.saturating_add(self.archive.retained_bytes())
    }

    /// cr-057alpha §B: drop all columnar rows of a dataset — stitch
    /// re-materialization replaces rows wholesale, and the append-failure
    /// rollback restores the prior rows after clearing.
    pub fn clear_rows(&self, dataset: &DatasetHandle) {
        write_infallible(&self.columns).remove(dataset);
    }

    /// cr-057beta §A-ter: per-date replacement for incremental sync reload
    /// — drop the dataset's rows whose date is in `dates` (ONLY the dates
    /// the pull actually returned; unpulled window dates stay untouched,
    /// review-3 F-8).
    pub fn remove_dates(&self, dataset: &DatasetHandle, dates: &HashSet<Date>) {
        if let Some(table) = write_infallible(&self.columns).get_mut(dataset) {
            table.remove_dates(dates);
        }
    }
}

fn push_len_prefixed(bytes: &mut Vec<u8>, value: &[u8]) {
    bytes.extend_from_slice(&(value.len() as u64).to_be_bytes());
    bytes.extend_from_slice(value);
}

fn canonical_pool_contract(contract: &PoolContract) -> Result<Vec<u8>, DataError> {
    let mut bytes = Vec::new();
    match &contract.base {
        PoolBase::AllListed => bytes.push(0),
        PoolBase::Index { index, version } => {
            if version.dataset.0 == 0 || version.fingerprint.is_empty() {
                return Err(DataError::Internal {
                    reason: "index PoolContract requires a non-placeholder component version"
                        .to_string(),
                });
            }
            bytes.push(1);
            bytes.extend_from_slice(&index.as_u64().to_be_bytes());
            push_len_prefixed(&mut bytes, version.fingerprint.as_bytes());
        }
        PoolBase::Explicit(members) => {
            bytes.push(2);
            let mut canonical_members = members.clone();
            canonical_members.sort();
            canonical_members.dedup();
            bytes.extend_from_slice(&(canonical_members.len() as u64).to_be_bytes());
            for member in canonical_members {
                bytes.extend_from_slice(&member.as_u64().to_be_bytes());
            }
        }
    }
    bytes.push(u8::from(contract.include_delisted));
    bytes.push(match &contract.permission_floor {
        Permission::Full => 0,
        Permission::Restricted => 1,
        Permission::Forbidden => 2,
    });
    // cr-066 (M-7): the mask fingerprint joins the canonical byte stream —
    // absent keeps the stream byte-identical to the pre-cr-066 form.
    match &contract.mask_fingerprint {
        None => bytes.push(0),
        Some(fp) => {
            bytes.push(1);
            push_len_prefixed(&mut bytes, fp.as_bytes());
        }
    }
    Ok(bytes)
}

pub fn pool_contract_fingerprint(contract: &PoolContract) -> Result<String, DataError> {
    let digest = Sha256::digest(canonical_pool_contract(contract)?);
    Ok(digest.iter().map(|byte| format!("{byte:02x}")).collect())
}

fn pool_membership_key(contract: &PoolContract) -> Result<PoolMembershipKey, DataError> {
    Ok(PoolMembershipKey(pool_contract_fingerprint(contract)?))
}

// ---------------------------------------------------------------------------
// §3.8 Pool
// ---------------------------------------------------------------------------

impl Pool {
    pub fn snapshot(
        &self,
        ctx: &VisibilityCtx,
        at: Timestamp,
        contract: &PoolContract,
    ) -> Result<PoolSnapshot, DataError> {
        // cr-055: query point ≤ ctx visible upper bound (fail-closed, no
        // silent clamp); the members lookup below is itself the point query,
        // so no row-level filter applies here.
        ctx.check_query_point(at)
            .map_err(|e| DataError::VisibilityBreach {
                reason: format!("snapshot.at: {e}"),
            })?;
        if let PoolBase::Explicit(declared) = &contract.base {
            let mut members = declared.clone();
            members.sort();
            members.dedup();
            return Ok(PoolSnapshot {
                taken_at: at,
                members,
                contract: contract.clone(),
                version: PoolSnapshotVersion::ExplicitContract {
                    fingerprint: pool_contract_fingerprint(contract)?,
                },
            });
        }
        let key = pool_membership_key(contract)?;
        let all_members = self.members.read().map_err(|_| DataError::Internal {
            reason: "pool members lock poisoned".to_string(),
        })?;
        let found = all_members
            .get(&key)
            .and_then(|timeline| timeline.range(..=at).next_back());
        let Some((taken_at, record)) = found else {
            return Err(DataError::SnapshotUnavailable {
                at,
                contract_key: key.0,
            });
        };
        // cr-064 (as_of ruling, corrected 2026-08-18): the pre-lake past
        // relaxes publication gates on the informational face too — see
        // the panel.rs validate_data_version note.
        let _ = (record.version.created_at, at);
        Ok(PoolSnapshot {
            taken_at: *taken_at,
            members: record.members.clone(),
            contract: contract.clone(),
            version: PoolSnapshotVersion::Published(record.version.clone()),
        })
    }

    pub fn slice(
        &self,
        ctx: &VisibilityCtx,
        dataset: &DatasetHandle,
        instrument: InstrumentId,
        window: DateRange,
        columns: &[FieldName],
    ) -> Result<ColumnSlice, DataError> {
        self.require_ordinary_dataset(dataset)?;
        // cr-057alpha §B: composite handles read the same in-memory
        // columnar store, but the version comes from the archive's
        // materialized version — never `default_version` — and the query is
        // fail-closed: never stitched = `Unmaterialized` Err (N-13, no
        // panic); any member's current version diverging from the
        // materialized inputs = `StaleComposite` Err (F-5/N-11 — the
        // archive's lineage steps are the only inputs store, no self-made
        // version storage; fingerprints carry version identity here).
        let is_composite = self
            .composites
            .read()
            .map_err(|_| DataError::Internal {
                reason: "pool composites lock poisoned".to_string(),
            })?
            .contains(dataset);
        let slice_version = if is_composite {
            let Some(version) = self.archive.try_current_version(dataset) else {
                return Err(DataError::Unmaterialized {
                    dataset: format!("{dataset:?}"),
                });
            };
            for step in &self.archive.try_lineage(&version)?.steps {
                let Some(input) = &step.input else {
                    continue;
                };
                let diverged = self
                    .archive
                    .try_current_version(&input.dataset)
                    .map(|current| current.fingerprint != input.fingerprint)
                    .unwrap_or(true);
                if diverged {
                    return Err(DataError::StaleComposite {
                        dataset: format!("{dataset:?}"),
                        member: format!("{:?}", input.dataset),
                    });
                }
            }
            Some(version)
        } else {
            // cr-057beta (review-3 N-9): physical handles take their version
            // from the archive too (`try_current_version`, never a panic) —
            // same reroute as the composite branch (cr-057alpha precedent).
            // `default_version` remains only while no version exists yet.
            self.archive.try_current_version(dataset)
        };
        let rows_data = self.columns.read().map_err(|_| DataError::Internal {
            reason: "pool columns lock poisoned".to_string(),
        })?;
        let table = rows_data.get(dataset);
        // cr-055: rows are day-keyed — the visibility filter is the
        // day-granularity mechanical dispatch (`admits_day`).
        let mut selected_idx: Vec<(Date, usize)> = if let Some(table) = table {
            table
                .dates
                .iter()
                .zip(&table.instruments)
                .enumerate()
                .filter_map(|(idx, (&d, &inst))| {
                    (inst == instrument
                        && d >= window.start()
                        && d <= window.end()
                        && ctx.admits_day(TradingDate::from_days(d.days() as u64)))
                    .then_some((d, idx))
                })
                .collect()
        } else {
            Vec::new()
        };
        selected_idx.sort_by_key(|(d, _)| *d);
        let rows: Vec<TradingDate> = selected_idx
            .iter()
            .map(|(d, _)| TradingDate::from_days(d.days() as u64))
            .collect();
        let mut out_columns: Vec<(FieldName, Vec<f64>)> = columns
            .iter()
            .map(|c| (c.clone(), Vec::with_capacity(selected_idx.len())))
            .collect();
        let mut out_missing: Vec<(FieldName, Vec<Option<MissingReason>>)> = columns
            .iter()
            .map(|c| (c.clone(), Vec::with_capacity(selected_idx.len())))
            .collect();
        if let Some(table) = table {
            let col_indices: Vec<Option<usize>> = columns
                .iter()
                .map(|c| table.field_index.get(c.as_str()).copied())
                .collect();
            for (_, row_idx) in &selected_idx {
                for (ci, ((_, vec), (_, mvec))) in col_indices
                    .iter()
                    .zip(out_columns.iter_mut().zip(out_missing.iter_mut()))
                {
                    match ci {
                        Some(col) => {
                            let reason = table.reason_at(*col, *row_idx);
                            if reason.is_none() {
                                vec.push(table.values[*col][*row_idx]);
                                mvec.push(None);
                            } else {
                                vec.push(f64::NAN);
                                mvec.push(reason);
                            }
                        }
                        None => {
                            vec.push(f64::NAN);
                            mvec.push(Some(MissingReason::Missing));
                        }
                    }
                }
            }
        }
        Ok(ColumnSlice {
            dataset: *dataset,
            window,
            rows,
            columns: out_columns,
            missing: out_missing,
            marks: vec![],
            // cr-057alpha §B + cr-057beta (N-9): composite handles carry
            // the materialized archive version, physical handles their
            // archive current version when one exists; `default_version`
            // stays reserved for never-versioned data (the other five
            // sites are untouched).
            version: slice_version.unwrap_or_else(|| self.default_version.clone()),
        })
    }

    /// cr-066: many-instrument slice over ONE dataset — a single scan of
    /// the dataset's rows serves every request (the universe-driven panel
    /// axis makes N inputs ≈ the whole market over one table; a
    /// per-instrument `slice` was a full-table pass per input). Output[i]
    /// is byte-identical to `slice(ctx, dataset, requests[i].0, window,
    /// &requests[i].1)` — same version resolution (including the
    /// composite Unmaterialized/StaleComposite guards), same row
    /// filtering/ordering, same column/missing construction.
    pub fn slice_many(
        &self,
        ctx: &VisibilityCtx,
        dataset: &DatasetHandle,
        requests: &[(InstrumentId, Vec<FieldName>)],
        window: DateRange,
    ) -> Result<Vec<ColumnSlice>, DataError> {
        self.require_ordinary_dataset(dataset)?;
        let slice_version = self.resolve_dataset_version(dataset)?;
        // One scan buckets the in-window, admitted rows per requested
        // instrument (scan order; sorted by date per bucket below, same
        // ordering discipline as `slice`).
        let mut buckets: std::collections::HashMap<
            InstrumentId,
            Vec<(alfars_core::time::Date, usize)>,
        > = std::collections::HashMap::new();
        let rows_data = self.columns.read().map_err(|_| DataError::Internal {
            reason: "pool columns lock poisoned".to_string(),
        })?;
        let table = rows_data.get(dataset);
        if let Some(table) = table {
            let wanted: std::collections::HashSet<InstrumentId> =
                requests.iter().map(|(instrument, _)| *instrument).collect();
            for (index, (&d, &inst)) in table.dates.iter().zip(&table.instruments).enumerate() {
                if wanted.contains(&inst)
                    && d >= window.start()
                    && d <= window.end()
                    && ctx.admits_day(TradingDate::from_days(d.days() as u64))
                {
                    buckets.entry(inst).or_default().push((d, index));
                }
            }
        }
        let mut out = Vec::with_capacity(requests.len());
        for (instrument, columns) in requests {
            let selected_idx: Vec<(Date, usize)> = buckets
                .get(instrument)
                .map(|bucket| {
                    let mut bucket = bucket.clone();
                    bucket.sort_by_key(|(d, _)| *d);
                    bucket
                })
                .unwrap_or_default();
            let rows: Vec<TradingDate> = selected_idx
                .iter()
                .map(|(d, _)| TradingDate::from_days(d.days() as u64))
                .collect();
            let mut out_columns: Vec<(FieldName, Vec<f64>)> = columns
                .iter()
                .map(|c| (c.clone(), Vec::with_capacity(selected_idx.len())))
                .collect();
            let mut out_missing: Vec<(FieldName, Vec<Option<MissingReason>>)> = columns
                .iter()
                .map(|c| (c.clone(), Vec::with_capacity(selected_idx.len())))
                .collect();
            if let Some(table) = table {
                let col_indices: Vec<Option<usize>> = columns
                    .iter()
                    .map(|c| table.field_index.get(c.as_str()).copied())
                    .collect();
                for (_, row_idx) in &selected_idx {
                    for (ci, ((_, vec), (_, mvec))) in col_indices
                        .iter()
                        .zip(out_columns.iter_mut().zip(out_missing.iter_mut()))
                    {
                        match ci {
                            Some(col) => {
                                let reason = table.reason_at(*col, *row_idx);
                                if reason.is_none() {
                                    vec.push(table.values[*col][*row_idx]);
                                    mvec.push(None);
                                } else {
                                    vec.push(f64::NAN);
                                    mvec.push(reason);
                                }
                            }
                            None => {
                                vec.push(f64::NAN);
                                mvec.push(Some(MissingReason::Missing));
                            }
                        }
                    }
                }
            }
            out.push(ColumnSlice {
                dataset: *dataset,
                window,
                rows,
                columns: out_columns,
                missing: out_missing,
                marks: vec![],
                version: slice_version
                    .clone()
                    .unwrap_or_else(|| self.default_version.clone()),
            });
        }
        Ok(out)
    }

    fn resolve_dataset_version(
        &self,
        dataset: &DatasetHandle,
    ) -> Result<Option<DataVersion>, DataError> {
        let is_composite = self
            .composites
            .read()
            .map_err(|_| DataError::Internal {
                reason: "pool composites lock poisoned".to_string(),
            })?
            .contains(dataset);
        if is_composite {
            let Some(version) = self.archive.try_current_version(dataset) else {
                return Err(DataError::Unmaterialized {
                    dataset: format!("{dataset:?}"),
                });
            };
            for step in &self.archive.try_lineage(&version)?.steps {
                let Some(input) = &step.input else {
                    continue;
                };
                let diverged = self
                    .archive
                    .try_current_version(&input.dataset)
                    .map(|current| current.fingerprint != input.fingerprint)
                    .unwrap_or(true);
                if diverged {
                    return Err(DataError::StaleComposite {
                        dataset: format!("{dataset:?}"),
                        member: format!("{:?}", input.dataset),
                    });
                }
            }
            Ok(Some(version))
        } else {
            Ok(self.archive.try_current_version(dataset))
        }
    }

    pub fn coverage(&self, dataset: &DatasetHandle) -> CoverageDecl {
        read_infallible(&self.coverage)
            .get(dataset)
            .cloned()
            .unwrap_or(CoverageDecl {
                start: None,
                end: None,
                gaps: vec![],
            })
    }

    // DEBT-060: no VisibilityCtx / query-point check; `values` are not
    // window-clipped and misalign with `rows` — close before first consumer.
    pub fn vector_slice(
        &self,
        dataset: &DatasetHandle,
        window: DateRange,
        fields: &[FieldName],
    ) -> Result<VectorSlice, DataError> {
        self.require_ordinary_dataset(dataset)?;
        let columns: Vec<VectorField> = self
            .vectors
            .read()
            .map_err(|_| DataError::Internal {
                reason: "pool vectors lock poisoned".to_string(),
            })?
            .get(dataset)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter(|v| fields.iter().any(|f| f == &v.name))
            .collect();
        for v in &columns {
            if v.values.iter().any(|row| row.len() != v.dim) {
                return Err(DataError::Internal {
                    reason: format!("vector dim mismatch for {}", v.name.as_str()),
                });
            }
        }
        let rows = self
            .columns
            .read()
            .map_err(|_| DataError::Internal {
                reason: "pool columns lock poisoned".to_string(),
            })?
            .get(dataset)
            .map(|table| {
                table
                    .dates
                    .iter()
                    .copied()
                    .filter(|d| *d >= window.start() && *d <= window.end())
                    .map(|d| TradingDate::from_days(d.days() as u64))
                    .collect()
            })
            .unwrap_or_default();
        Ok(VectorSlice {
            dataset: *dataset,
            window,
            rows,
            columns,
            marks: vec![],
            version: self.default_version.clone(),
        })
    }

    // DEBT-060: no VisibilityCtx / time filter; NeighborEntry has no time
    // dimension — close before first consumer.
    pub fn neighbor_view(
        &self,
        spec: &RelationSpec,
        at: Timestamp,
    ) -> Result<NeighborView, DataError> {
        self.require_ordinary_dataset(&spec.dataset)?;
        Ok(NeighborView {
            at,
            entries: self
                .neighbors
                .read()
                .map_err(|_| DataError::Internal {
                    reason: "pool neighbors lock poisoned".to_string(),
                })?
                .get(&spec.dataset)
                .cloned()
                .unwrap_or_default(),
            version: self.default_version.clone(),
        })
    }

    pub fn panel(
        &self,
        ctx: &VisibilityCtx,
        calendar: &BoundCalendar,
        spec: &PanelSpec,
    ) -> Result<Panel, DataError> {
        for input in &spec.inputs {
            self.require_ordinary_dataset(&input.dataset)?;
        }
        ctx.check_query_point(spec.as_of)
            .map_err(|error| DataError::VisibilityBreach {
                reason: format!("panel.as_of: {error}"),
            })?;
        if spec.frequency != Frequency::D1 {
            return Err(DataError::UnsupportedFrequency {
                reference: format!("{:?}", spec.frequency),
            });
        }
        if spec.usage == Usage::Execution && spec.price_basis != PanelPriceBasis::Raw {
            return Err(DataError::Internal {
                reason: "Execution Panel requires raw price basis".to_string(),
            });
        }
        if spec.market != "CN"
            || calendar.semantics().market() != spec.market
            || calendar.lineage().market() != spec.market
            || calendar.lineage().kind() != &CalendarKind::Trading
        {
            return Err(DataError::Internal {
                reason: format!(
                    "PanelSpec market {:?} does not match bound calendar market {:?}",
                    spec.market,
                    calendar.lineage().market()
                ),
            });
        }
        // cr-064 (B10 as_of fix, mirrors PanelSpec): the calendar is a
        // pre-announced schedule fact — day-capped by the panel window
        // (end ≤ as_of trading day), not publication-gated; informational
        // inputs keep their publication gates. Pre-lake history declares
        // revision-ignorance (unrecoverable snapshots); from the lake era
        // on, per-observation versioning makes revisions detectable.
        let as_of_day = calendar
            .semantics()
            .trading_date_of(spec.as_of)
            .map_err(|error| DataError::Internal {
                reason: format!("PanelSpec as_of trading date lookup failed: {error}"),
            })?;
        if TradingDate::from(spec.window.end()) > as_of_day {
            return Err(DataError::Internal {
                reason: format!(
                    "PanelSpec window end {:?} is later than as_of trading date {:?}",
                    spec.window.end(),
                    as_of_day
                ),
            });
        }

        let dates: Vec<TradingDate> = calendar
            .semantics()
            .trading_days_in(spec.window)
            .iter()
            .copied()
            .filter(|date| ctx.admits_day(*date))
            .collect();

        let mut instruments: Vec<InstrumentId> =
            spec.inputs.iter().map(|input| input.instrument).collect();
        instruments.sort();
        instruments.dedup();
        let universe_version = if let Some(contract) = &spec.universe {
            let snapshot = self.snapshot(ctx, spec.as_of, contract)?;
            let members: HashSet<InstrumentId> = snapshot.members.into_iter().collect();
            instruments.retain(|instrument| members.contains(instrument));
            Some(snapshot.version)
        } else {
            None
        };

        let mut input_fields: Vec<FieldName> = spec
            .inputs
            .iter()
            .flat_map(|input| input.fields.iter().cloned())
            .collect();
        input_fields.sort_by(|left, right| left.as_str().cmp(right.as_str()));
        input_fields.dedup_by(|left, right| left.as_str() == right.as_str());
        let fields = spec.output_fields.clone();

        let input_cell_count = input_fields
            .len()
            .checked_mul(dates.len())
            .and_then(|count| count.checked_mul(instruments.len()))
            .ok_or_else(|| DataError::Internal {
                reason: "Panel shape product overflow".to_string(),
            })?;
        let mut values = if input_cell_count >= 500_000 {
            use rayon::prelude::*;
            let mut v = vec![0.0_f64; input_cell_count];
            v.par_chunks_mut(65_536).for_each(|c| c.fill(f64::NAN));
            v
        } else {
            let mut v = Vec::new();
            v.try_reserve_exact(input_cell_count)
                .map_err(|error| DataError::Internal {
                    reason: format!("Panel value allocation failed: {error}"),
                })?;
            v.resize(input_cell_count, f64::NAN);
            v
        };
        let mut missing = if input_cell_count >= 500_000 {
            use rayon::prelude::*;
            let mut m: Vec<Option<MissingReason>> = vec![None; input_cell_count];
            m.par_chunks_mut(65_536)
                .for_each(|c| c.fill(Some(MissingReason::Missing)));
            m
        } else {
            let mut m = Vec::new();
            m.try_reserve_exact(input_cell_count)
                .map_err(|error| DataError::Internal {
                    reason: format!("Panel missing allocation failed: {error}"),
                })?;
            m.resize(input_cell_count, Some(MissingReason::Missing));
            m
        };
        let mut written = if input_cell_count >= 500_000 {
            vec![false; input_cell_count]
        } else {
            let mut w = Vec::new();
            w.try_reserve_exact(input_cell_count)
                .map_err(|error| DataError::Internal {
                    reason: format!("Panel authority allocation failed: {error}"),
                })?;
            w.resize(input_cell_count, false);
            w
        };

        let date_indices: BTreeMap<TradingDate, usize> = dates
            .iter()
            .copied()
            .enumerate()
            .map(|(index, date)| (date, index))
            .collect();
        // O(1) dense day -> date_index lookup avoiding BTreeMap lookups per row.
        let (date_lut_min_day, date_lut): (u32, Vec<usize>) =
            if let (Some(first), Some(last)) = (dates.first(), dates.last()) {
                if let (Ok(first_d), Ok(last_d)) = (Date::try_from(*first), Date::try_from(*last)) {
                    let min_d = first_d.days();
                    let max_d = last_d.days();
                    let span = max_d
                        .checked_sub(min_d)
                        .and_then(|d| usize::try_from(d).ok())
                        .and_then(|d| d.checked_add(1));
                    if let Some(span) = span
                        && span <= 1_000_000
                    {
                        let mut lut = vec![usize::MAX; span];
                        for (index, td) in dates.iter().enumerate() {
                            if let Ok(d) = Date::try_from(*td)
                                && let Some(off) = d
                                    .days()
                                    .checked_sub(min_d)
                                    .and_then(|v| usize::try_from(v).ok())
                                && off < lut.len()
                            {
                                lut[off] = index;
                            }
                        }
                        (min_d, lut)
                    } else {
                        (0, Vec::new())
                    }
                } else {
                    (0, Vec::new())
                }
            } else {
                (0, Vec::new())
            };
        let lookup_date_index = |d: Date, td: TradingDate| -> Option<usize> {
            if !date_lut.is_empty() {
                let day = d.days();
                if day >= date_lut_min_day {
                    let off = (day - date_lut_min_day) as usize;
                    if off < date_lut.len() {
                        let idx = date_lut[off];
                        return (idx != usize::MAX).then_some(idx);
                    }
                }
                return None;
            }
            date_indices.get(&td).copied()
        };

        let instrument_indices: BTreeMap<InstrumentId, usize> = instruments
            .iter()
            .copied()
            .enumerate()
            .map(|(index, instrument)| (instrument, index))
            .collect();
        let field_indices: BTreeMap<&str, usize> = input_fields
            .iter()
            .enumerate()
            .map(|(index, field)| (field.as_str(), index))
            .collect();
        let marks = Vec::new();
        let mut lineages = Vec::new();

        // Direct columnar scatter per dataset: avoids materializing N
        // per-instrument `ColumnSlice` copies while enforcing the exact same
        // version, visibility, calendar, finite/NaN, and authority checks.
        let mut by_dataset: HashMap<DatasetHandle, Vec<usize>> = HashMap::new();
        for (index, input) in spec.inputs.iter().enumerate() {
            by_dataset.entry(input.dataset).or_default().push(index);
        }
        let mut dataset_versions: HashMap<DatasetHandle, DataVersion> =
            HashMap::with_capacity(by_dataset.len());
        let n_dates = dates.len();
        let n_instruments = instruments.len();
        let plane_len = n_dates * n_instruments;
        {
            let rows_data = self.columns.read().map_err(|_| DataError::Internal {
                reason: "pool columns lock poisoned".to_string(),
            })?;
            for (&dataset, indices) in &by_dataset {
                let version = self
                    .resolve_dataset_version(&dataset)?
                    .unwrap_or_else(|| self.default_version.clone());
                if version.dataset != dataset || version.fingerprint.is_empty() {
                    return Err(DataError::Internal {
                        reason: format!(
                            "dataset {dataset:?} slice has a placeholder or mismatched DataVersion"
                        ),
                    });
                }
                let _ = (version.created_at, spec.as_of);
                dataset_versions.insert(dataset, version);
                let Some(table) = rows_data.get(&dataset) else {
                    continue;
                };
                // Map instrument -> list of (instrument_index, Vec<(channel, Option<table_col>, field_name)>).
                let mut per_inst: HashMap<
                    InstrumentId,
                    Vec<(usize, Vec<(usize, Option<usize>, &str)>)>,
                > = HashMap::with_capacity(indices.len());
                for &idx in indices {
                    let input = &spec.inputs[idx];
                    let Some(instrument_index) = instrument_indices.get(&input.instrument).copied()
                    else {
                        continue;
                    };
                    let mut bindings = Vec::with_capacity(input.fields.len());
                    for field in &input.fields {
                        let channel = *field_indices.get(field.as_str()).ok_or_else(|| {
                            DataError::UnknownReference {
                                kind: ReferenceKind::Field,
                                key: field.as_str().to_string(),
                            }
                        })?;
                        let table_col = table.field_index.get(field.as_str()).copied();
                        bindings.push((channel, table_col, field.as_str()));
                    }
                    per_inst
                        .entry(input.instrument)
                        .or_default()
                        .push((instrument_index, bindings));
                }
                if per_inst.is_empty() {
                    continue;
                }

                // Fast path: every instrument in this dataset has a single target with identical
                // (channel, table_col) bindings (the standard 1d_panel / research layout).
                // Resolve (row_idx -> plane_cell) ONCE with last-instrument caching + O(1) date LUT,
                // then scatter channel-by-channel in parallel so each thread touches one contiguous
                // plane instead of striding across all channels simultaneously.
                let mut uniform_bindings: Option<&[(usize, Option<usize>, &str)]> = None;
                let mut is_uniform = true;
                for targets in per_inst.values() {
                    if targets.len() != 1 {
                        is_uniform = false;
                        break;
                    }
                    let b = targets[0].1.as_slice();
                    match uniform_bindings {
                        None => uniform_bindings = Some(b),
                        Some(first) if first == b => {}
                        Some(_) => {
                            is_uniform = false;
                            break;
                        }
                    }
                }

                if is_uniform
                    && plane_len > 0
                    && let Some(bindings) = uniform_bindings
                    && !bindings.is_empty()
                {
                    let mut inst_to_col: ahash::AHashMap<InstrumentId, usize> =
                        ahash::AHashMap::with_capacity(per_inst.len());
                    for (&inst, targets) in &per_inst {
                        inst_to_col.insert(inst, targets[0].0);
                    }
                    // Precompute row -> cell mapping once; bucket by date_index so plane writes
                    // stay sequential inside each row (~44 KB -> L1/L2 cache hot).
                    let mut date_counts = vec![0usize; n_dates];
                    let mut row_cells: Vec<(usize, usize)> = Vec::with_capacity(table.dates.len());
                    let mut last_inst: Option<(InstrumentId, Option<usize>)> = None;
                    for (row_idx, (&d, &inst)) in
                        table.dates.iter().zip(&table.instruments).enumerate()
                    {
                        if d < spec.window.start() || d > spec.window.end() {
                            continue;
                        }
                        let td = TradingDate::from_days(d.days() as u64);
                        if !ctx.admits_day(td) {
                            continue;
                        }
                        let instrument_index = match last_inst {
                            Some((li, idx_opt)) if li == inst => match idx_opt {
                                Some(i) => i,
                                None => continue,
                            },
                            _ => {
                                let idx_opt = inst_to_col.get(&inst).copied();
                                last_inst = Some((inst, idx_opt));
                                match idx_opt {
                                    Some(i) => i,
                                    None => continue,
                                }
                            }
                        };
                        let date_index =
                            lookup_date_index(d, td).ok_or_else(|| DataError::Internal {
                                reason: format!(
                                    "dataset {dataset:?} returned row {td:?} outside the calendar Panel axis"
                                ),
                            })?;
                        date_counts[date_index] += 1;
                        row_cells.push((row_idx, date_index * n_instruments + instrument_index));
                    }

                    // O(N) counting sort by date_index so writes into each channel plane are
                    // cache-local row-by-row instead of striding 44 KB per element.
                    let mut date_offsets = vec![0usize; n_dates];
                    let mut running = 0usize;
                    for d_i in 0..n_dates {
                        date_offsets[d_i] = running;
                        running += date_counts[d_i];
                    }
                    let mut ordered_cells: Vec<(usize, usize)> = vec![(0, 0); row_cells.len()];
                    for &(row_idx, cell) in &row_cells {
                        let d_i = cell / n_instruments;
                        let pos = date_offsets[d_i];
                        date_offsets[d_i] = pos + 1;
                        ordered_cells[pos] = (row_idx, cell);
                    }
                    drop(row_cells);

                    // Build a channel -> (table_col, field_name) lookup for parallel per-channel scatter.
                    let mut chan_map: Vec<Option<(Option<usize>, &str)>> =
                        vec![None; input_fields.len()];
                    for &(channel, table_col, field_name) in bindings {
                        if chan_map[channel].is_some() {
                            return Err(DataError::Internal {
                                reason: format!(
                                    "duplicate Panel authority at field {field_name:?} in dataset {dataset:?}"
                                ),
                            });
                        }
                        chan_map[channel] = Some((table_col, field_name));
                    }

                    use rayon::prelude::*;
                    let no_overflow = table.overflow_reasons.is_empty();
                    let scatter_res: Result<(), DataError> = values
                        .par_chunks_mut(plane_len)
                        .zip(missing.par_chunks_mut(plane_len))
                        .zip(written.par_chunks_mut(plane_len))
                        .enumerate()
                        .try_for_each(|(channel, ((val_plane, miss_plane), writ_plane))| {
                            let Some((table_col, field_name)) = chan_map[channel] else {
                                return Ok(());
                            };
                            match table_col {
                                Some(col) => {
                                    let src_vals = table.values[col].as_slice();
                                    let src_codes = table.missing_codes[col].as_slice();
                                    for &(row_idx, cell) in &ordered_cells {
                                        if writ_plane[cell] {
                                            let td = TradingDate::from_days(
                                                table.dates[row_idx].days() as u64,
                                            );
                                            let inst = table.instruments[row_idx];
                                            return Err(DataError::Internal {
                                                reason: format!(
                                                    "duplicate Panel authority at field {field_name:?}, date {td:?}, instrument {inst:?}"
                                                ),
                                            });
                                        }
                                        let code = src_codes[row_idx];
                                        if code == CELL_PRESENT {
                                            let v = src_vals[row_idx];
                                            if !v.is_finite() {
                                                return Err(DataError::Internal {
                                                    reason: format!(
                                                        "dataset {dataset:?} field {field_name:?} has a non-finite present value"
                                                    ),
                                                });
                                            }
                                            val_plane[cell] = v;
                                            miss_plane[cell] = None;
                                        } else {
                                            let reason = if code == CELL_ABSENT {
                                                Some(MissingReason::Missing)
                                            } else if no_overflow || code != CELL_REASON_OVERFLOW {
                                                Some(
                                                    table.missing_reasons
                                                        [usize::from(code - CELL_REASON_BASE)]
                                                    .clone(),
                                                )
                                            } else {
                                                table.reason_at(col, row_idx)
                                            };
                                            val_plane[cell] = f64::NAN;
                                            miss_plane[cell] = reason;
                                        }
                                        writ_plane[cell] = true;
                                    }
                                }
                                None => {
                                    for &(row_idx, cell) in &ordered_cells {
                                        if writ_plane[cell] {
                                            let td = TradingDate::from_days(
                                                table.dates[row_idx].days() as u64,
                                            );
                                            let inst = table.instruments[row_idx];
                                            return Err(DataError::Internal {
                                                reason: format!(
                                                    "duplicate Panel authority at field {field_name:?}, date {td:?}, instrument {inst:?}"
                                                ),
                                            });
                                        }
                                        val_plane[cell] = f64::NAN;
                                        miss_plane[cell] = Some(MissingReason::Missing);
                                        writ_plane[cell] = true;
                                    }
                                }
                            }
                            Ok(())
                        });
                    scatter_res?;
                    continue;
                }

                for (row_idx, (&d, &inst)) in table.dates.iter().zip(&table.instruments).enumerate()
                {
                    if d < spec.window.start() || d > spec.window.end() {
                        continue;
                    }
                    let td = TradingDate::from_days(d.days() as u64);
                    if !ctx.admits_day(td) {
                        continue;
                    }
                    let Some(targets) = per_inst.get(&inst) else {
                        continue;
                    };
                    let date_index =
                        lookup_date_index(d, td).ok_or_else(|| DataError::Internal {
                            reason: format!(
                                "dataset {dataset:?} returned row {td:?} outside the calendar Panel axis"
                            ),
                        })?;
                    for (instrument_index, bindings) in targets {
                        for &(channel, table_col, field_name) in bindings {
                            let (value, reason) = match table_col {
                                Some(col) => {
                                    let r = table.reason_at(col, row_idx);
                                    if r.is_none() {
                                        (table.values[col][row_idx], None)
                                    } else {
                                        (f64::NAN, r)
                                    }
                                }
                                None => (f64::NAN, Some(MissingReason::Missing)),
                            };
                            match &reason {
                                None if !value.is_finite() => {
                                    return Err(DataError::Internal {
                                        reason: format!(
                                            "dataset {dataset:?} field {field_name:?} has a non-finite present value"
                                        ),
                                    });
                                }
                                Some(_) if !value.is_nan() => {
                                    return Err(DataError::Internal {
                                        reason: format!(
                                            "dataset {dataset:?} field {field_name:?} missing value is not NaN"
                                        ),
                                    });
                                }
                                _ => {}
                            }
                            let offset = (channel * n_dates + date_index) * n_instruments
                                + *instrument_index;
                            if written[offset] {
                                return Err(DataError::Internal {
                                    reason: format!(
                                        "duplicate Panel authority at field {field_name:?}, date {td:?}, instrument {inst:?}"
                                    ),
                                });
                            }
                            values[offset] = value;
                            missing[offset] = reason;
                            written[offset] = true;
                        }
                    }
                }
            }
        }
        for input in &spec.inputs {
            if !instrument_indices.contains_key(&input.instrument) {
                continue;
            }
            let version = dataset_versions
                .get(&input.dataset)
                .expect("dataset version validated above")
                .clone();
            lineages.push(PanelInputLineage::new(
                input.instrument,
                input.fields.clone(),
                version,
            ));
        }

        let (output_values, output_missing) = apply_panel_price_basis(
            &input_fields,
            &fields,
            &dates,
            &instruments,
            spec.price_basis,
            values,
            missing,
        )?;
        let core = PanelCore::try_new(
            fields.len(),
            dates,
            instruments,
            output_values,
            output_missing,
        )?;
        let version = PanelVersion::try_new(
            &self.registry,
            fields,
            lineages,
            spec.as_of,
            calendar.lineage().clone(),
            universe_version,
            spec.price_basis,
            &core,
        )?;
        Panel::try_new(core, marks, version)
    }

    /// Bounded strict-factor panel construction (CR-072a C10). The bound
    /// covers the task-owned canonical output buffers and is checked before
    /// the general panel path allocates them; it is never inferred from host
    /// free memory and never treated as a second run-level default.
    pub fn panel_bounded(
        &self,
        ctx: &VisibilityCtx,
        calendar: &BoundCalendar,
        spec: &PanelSpec,
        allocation_budget_bytes: u64,
    ) -> Result<Panel, DataError> {
        for input in &spec.inputs {
            self.require_ordinary_dataset(&input.dataset)?;
        }
        if allocation_budget_bytes == 0 {
            return Err(DataError::Internal {
                reason: "panel_bounded allocation_budget_bytes must be positive".into(),
            });
        }
        let dates = calendar.semantics().trading_days_in(spec.window).len();
        let mut instruments = spec
            .inputs
            .iter()
            .map(|input| input.instrument)
            .collect::<Vec<_>>();
        instruments.sort();
        instruments.dedup();
        let cells = dates
            .checked_mul(instruments.len())
            .and_then(|value| value.checked_mul(spec.output_fields.len()))
            .ok_or_else(|| DataError::Internal {
                reason: "panel_bounded shape overflow".into(),
            })?;
        let numeric = cells
            .checked_mul(std::mem::size_of::<f64>())
            .ok_or_else(|| DataError::Internal {
                reason: "panel_bounded numeric allocation overflow".into(),
            })?;
        let missing = cells
            .checked_mul(std::mem::size_of::<Option<MissingReason>>())
            .ok_or_else(|| DataError::Internal {
                reason: "panel_bounded missing allocation overflow".into(),
            })?;
        let axes = dates
            .checked_mul(std::mem::size_of::<TradingDate>())
            .and_then(|value| {
                instruments
                    .len()
                    .checked_mul(std::mem::size_of::<InstrumentId>())
                    .and_then(|instrument_bytes| value.checked_add(instrument_bytes))
            })
            .ok_or_else(|| DataError::Internal {
                reason: "panel_bounded axis allocation overflow".into(),
            })?;
        let required = numeric
            .checked_add(missing)
            .and_then(|value| value.checked_add(axes))
            .ok_or_else(|| DataError::Internal {
                reason: "panel_bounded allocation total overflow".into(),
            })?;
        if required as u64 > allocation_budget_bytes {
            return Err(DataError::Internal {
                reason: format!(
                    "panel_bounded requires {required} bytes, allocation budget is {allocation_budget_bytes}"
                ),
            });
        }
        self.panel(ctx, calendar, spec)
    }

    pub fn event_view(
        &self,
        ctx: &VisibilityCtx,
        dataset: &DatasetHandle,
        instruments: &[InstrumentId],
        window: Duration,
        at: Timestamp,
        filter: Option<EventFilter>,
    ) -> Result<EventView, DataError> {
        self.require_ordinary_dataset(dataset)?;
        // cr-055: query point ≤ ctx visible upper bound; the existing
        // `t ≤ at` row filter then implies `t ≤ bound` — no separate row
        // pass needed.
        ctx.check_query_point(at)
            .map_err(|e| DataError::VisibilityBreach {
                reason: format!("event_view.at: {e}"),
            })?;
        let events: Vec<(InstrumentId, Vec<FeedEvent>)> = self
            .events
            .read()
            .map_err(|_| DataError::Internal {
                reason: "pool events lock poisoned".to_string(),
            })?
            .get(dataset)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter(|(id, _)| instruments.contains(id))
            .map(|(id, evs)| {
                let filtered: Vec<FeedEvent> = evs
                    .into_iter()
                    // DEBT-062: unclosed bars (closed=false) are not filtered
                    // here — I-09 is only enforced in Feed::replay's
                    // in-memory branch.
                    .filter(|e| {
                        let t = event_timestamp(e);
                        t.micros() <= at.micros()
                            && t.micros() + window.micros() >= at.micros()
                            && match &filter {
                                Some(EventFilter::ByType(kind)) => feed_event_kind(e) == *kind,
                                _ => true,
                            }
                    })
                    .collect();
                (id, filtered)
            })
            .collect();
        Ok(EventView {
            dataset: *dataset,
            at,
            window,
            filter,
            events,
            version: self.default_version.clone(),
        })
    }
}

fn feed_event_kind(event: &FeedEvent) -> FeedEventKind {
    match event {
        FeedEvent::Bar { .. } => FeedEventKind::Bar,
        FeedEvent::Trade { .. } => FeedEventKind::Trade,
        FeedEvent::Quote { .. } => FeedEventKind::Quote,
        FeedEvent::Status { .. } => FeedEventKind::Status,
        FeedEvent::Auction { .. } => FeedEventKind::Auction,
        FeedEvent::Correction { .. } => FeedEventKind::Correction,
    }
}

// ---------------------------------------------------------------------------
// tests (cr-057alpha I-44 anchors)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    fn sy() -> crate::types::InstrumentId {
        crate::sources::stable_instrument_id("600731.SH")
    }

    use super::super::feed::Feed;
    use super::super::gateway::Gateway;
    use super::super::registry::{CompositeDatasetDecl, CompositeField, DatasetRegistry};
    use super::super::store::Store;
    use super::*;
    use alfars_core::time::Frequency;

    fn d(day: u8) -> Date {
        Date::from_civil(2024, 1, day).unwrap()
    }

    fn wide_window() -> DateRange {
        DateRange::new(
            Date::from_civil(2024, 1, 1).unwrap(),
            Date::from_civil(2024, 12, 31).unwrap(),
        )
        .unwrap()
    }

    fn no_boundary() -> VisibilityCtx {
        VisibilityCtx::Prod(alfars_core::time::ProdCtx)
    }

    fn d1_contract(fields: &[(&str, FieldDType, &str)]) -> DataContract {
        DataContract {
            fields: fields
                .iter()
                .map(|(n, dt, u)| FieldSpec {
                    name: FieldName::new(*n),
                    dtype: dt.clone(),
                    unit: (*u).to_string(),
                    range: None,
                })
                .collect(),
            timestamp: TimestampSemantics {
                zone: ZoneBasis::ExchangeLocal,
                bar_endpoint: BarEndpoint::Close,
                precision: Precision::Micro,
            },
            missing: MissingDecl {
                three_state: true,
                max_consecutive_missing: 3,
                min_coverage: 0.9,
            },
            cross_rules: vec![],
            bar_composition: BarCompositionRule {
                default_components: vec![TradePhase::Continuous],
                allow_auction: false,
                allow_after_hours: false,
                block_isolated: true,
            },
            frequency_source: FrequencySource::Direct,
            coverage: CoverageDecl {
                start: None,
                end: None,
                gaps: vec![],
            },
            rounding: RoundingRule {
                method: RoundMethod::HalfUp,
                digits: 2,
            },
            supply: SupplyStatus::Active,
            price_basis: PriceBasisDecl {
                day_price: DayPriceKind::Close,
                limit_benchmark: LimitBenchmark::PrevClose,
            },
        }
    }

    fn descriptor(name: &str, contract: DataContract) -> DatasetDescriptor {
        DatasetDescriptor {
            name: name.to_string(),
            market: "CN".to_string(),
            asset_class: AssetClass::Equity,
            contract,
            caliber: CaliberDecl { entries: vec![] },
            disclosure: DisclosureDecl {
                ready_by: "18:00".to_string(),
                pit_rule: PitRule::EarliestKnowable,
            },
            frequency: Frequency::D1,
            source: SourceId(1),
            storage: StorageHandle(1),
        }
    }

    fn composite_decl(pq: DatasetHandle, ch: DatasetHandle) -> CompositeDatasetDecl {
        CompositeDatasetDecl {
            name: "stock_1d".to_string(),
            market: "CN".to_string(),
            asset_class: AssetClass::Equity,
            contract: d1_contract(&[
                ("open", FieldDType::Price, "CNY"),
                ("close", FieldDType::Price, "CNY"),
                ("volume", FieldDType::Volume, "shares"),
                ("amount", FieldDType::Amount, "CNY"),
            ]),
            caliber: CaliberDecl { entries: vec![] },
            disclosure: DisclosureDecl {
                ready_by: "18:00".to_string(),
                pit_rule: PitRule::EarliestKnowable,
            },
            frequency: Frequency::D1,
            fields: vec![
                CompositeField {
                    field: FieldName::new("open"),
                    from: pq,
                },
                CompositeField {
                    field: FieldName::new("close"),
                    from: pq,
                },
                CompositeField {
                    field: FieldName::new("volume"),
                    from: ch,
                },
                CompositeField {
                    field: FieldName::new("amount"),
                    from: ch,
                },
            ],
            rule_version: "v1".to_string(),
        }
    }

    fn member_batch(dataset: DatasetHandle, tag: f64) -> CleanBatch {
        CleanBatch {
            raw_version: DataVersion::new(dataset, "", Timestamp::from_micros(0)),
            rows: CleanRows::Numeric(vec![CleanRow {
                instrument: InstrumentId(1),
                fields: vec![(FieldName::new("close"), tag)],
                missing: None,
            }]),
            marks: vec![QualityMark {
                rule: "member".to_string(),
                disposition: Disposition::Pass,
                missing: None,
                source: SourceId(1),
                at: Timestamp::from_micros(100),
            }],
            verdict: Disposition::Pass,
        }
    }

    /// (registry, pq, ch, composite) with both members registered and the
    /// composite declared — nothing materialized yet.
    fn composite_registry() -> (DatasetRegistry, DatasetHandle, DatasetHandle, DatasetHandle) {
        let mut reg = DatasetRegistry::new();
        let pq = reg
            .register(descriptor(
                "stock_1d_pq",
                d1_contract(&[
                    ("open", FieldDType::Price, "CNY"),
                    ("close", FieldDType::Price, "CNY"),
                ]),
            ))
            .unwrap();
        let ch = reg
            .register(descriptor(
                "stock_1d_ch",
                d1_contract(&[
                    ("volume", FieldDType::Volume, "shares"),
                    ("amount", FieldDType::Amount, "CNY"),
                ]),
            ))
            .unwrap();
        let composite = reg.register_composite(composite_decl(pq, ch)).unwrap();
        (reg, pq, ch, composite)
    }

    /// cr-057alpha I-44 anchor: once any member's current version diverges
    /// from the materialized lineage inputs, the composite query is an
    /// explicit `StaleComposite` Err — a stale slice never leaves the query
    /// face. Before the divergence the slice carries the materialized
    /// archive version (never `default_version`).
    #[test]
    fn composite_stale_read_fail_closed() {
        let store = Store::with_fingerprint_enabled(true);
        let (reg, pq, ch, composite) = composite_registry();
        let gateway = Gateway::new();
        let mut feed = Feed::new(&reg, &gateway).with_archive(Archive::new(&store));
        let archive = feed.archive_arc().unwrap();
        let master = Master::new(&archive, &reg);
        let pool = Pool::new(archive.clone(), &master, &reg);
        pool.insert_row(
            pq,
            d(2),
            sy(),
            vec![
                (FieldName::new("open"), 1.0),
                (FieldName::new("close"), 2.0),
            ],
            vec![],
        );
        pool.insert_row(
            ch,
            d(3),
            sy(),
            vec![
                (FieldName::new("volume"), 100.0),
                (FieldName::new("amount"), 1000.0),
            ],
            vec![],
        );
        archive.append(member_batch(pq, 1.0)).unwrap();
        archive.append(member_batch(ch, 2.0)).unwrap();
        let receipt = feed.stitch_composite(&pool, &composite, None).unwrap();

        // Fresh read: data from the in-memory columnar store, version = the
        // materialized archive version; the authoritative member's absent
        // day is a field-level missing per §A-bis.
        let cols = [FieldName::new("open"), FieldName::new("volume")];
        let slice = pool
            .slice(&no_boundary(), &composite, sy(), wide_window(), &cols)
            .unwrap();
        assert_eq!(slice.version, receipt.version);
        assert_ne!(slice.version, pool.default_version);
        assert_eq!(slice.rows.len(), 2);
        let open_missing = &slice.missing[0].1;
        let volume_missing = &slice.missing[1].1;
        assert_eq!(open_missing, &vec![None, Some(MissingReason::Missing)]);
        assert_eq!(volume_missing, &vec![Some(MissingReason::Missing), None]);

        // A member re-versions → the composite is stale → explicit Err, no
        // stale slice.
        archive.append(member_batch(ch, 3.0)).unwrap();
        let err = pool
            .slice(&no_boundary(), &composite, sy(), wide_window(), &cols)
            .unwrap_err();
        assert!(matches!(err, DataError::StaleComposite { .. }));

        // Re-materialization restores readability with the new version.
        let receipt2 = feed.stitch_composite(&pool, &composite, None).unwrap();
        let slice = pool
            .slice(&no_boundary(), &composite, sy(), wide_window(), &cols)
            .unwrap();
        assert_eq!(slice.version, receipt2.version);

        // Non-composite datasets are untouched: no archive version, no
        // stale check, `default_version` as before.
        let physical = DatasetHandle(77);
        pool.insert_row(
            physical,
            d(2),
            sy(),
            vec![(FieldName::new("open"), 9.0)],
            vec![],
        );
        let slice = pool
            .slice(&no_boundary(), &physical, sy(), wide_window(), &cols)
            .unwrap();
        assert_eq!(slice.version, pool.default_version);
    }

    /// cr-057alpha I-44 anchor (N-13/N-18 + acceptance re-review T-3): a
    /// composite handle that was never stitched answers queries with an
    /// explicit `Unmaterialized` Err — never a panic (`Archive::current_version`
    /// panics on versionless datasets, so the composite branch goes through
    /// `try_current_version`). T-3: the guarantee is STRUCTURAL — this test
    /// never calls `mark_composite`; `Pool::new` pre-marks every composite
    /// the registry holds at construction, so a registered-but-never-stitched
    /// composite can no longer fall through to the empty physical branch.
    #[test]
    fn composite_unmaterialized_read_fail_closed() {
        let store = Store::with_fingerprint_enabled(true);
        let (reg, _pq, _ch, composite) = composite_registry();
        let archive = Arc::new(Archive::new(&store));
        let master = Master::new(&archive, &reg);
        let pool = Pool::new(archive.clone(), &master, &reg);
        // No mark_composite call anywhere: registration + Pool construction
        // alone must route the query to the composite branch.
        let cols = [FieldName::new("open")];
        let err = pool
            .slice(&no_boundary(), &composite, sy(), wide_window(), &cols)
            .unwrap_err();
        assert!(matches!(err, DataError::Unmaterialized { .. }));

        // A physical dataset with no version still reads as before
        // (`default_version`), proving `Unmaterialized` is composite-only.
        let physical = DatasetHandle(77);
        let slice = pool
            .slice(&no_boundary(), &physical, sy(), wide_window(), &cols)
            .unwrap();
        assert_eq!(slice.version, pool.default_version);
    }

    #[test]
    fn data_explicit_universe_selection_capability_owner() {
        let store = Store::new();
        let registry = DatasetRegistry::new();
        let archive = Arc::new(Archive::new(&store));
        let master = Master::new(&archive, &registry);
        let pool = Pool::new(archive, &master, &registry);
        let contract = PoolContract {
            base: PoolBase::Explicit(vec![InstrumentId::new(2), InstrumentId::new(1)]),
            include_delisted: false,
            permission_floor: Permission::Full,
            mask_fingerprint: None,
        };
        let resolved = pool.resolve_explicit_selection(&contract).unwrap();
        assert_eq!(
            resolved.contract_fingerprint(),
            pool_contract_fingerprint(&contract).unwrap()
        );
        let named = PoolContract {
            base: PoolBase::AllListed,
            ..contract
        };
        assert!(pool.resolve_explicit_selection(&named).is_err());
    }
}

/// Shared dense-plane price finalization for Pool and bounded Data acquisition.
pub fn apply_panel_price_basis(
    input_fields: &[FieldName],
    fields: &[FieldName],
    dates: &[TradingDate],
    instruments: &[InstrumentId],
    basis: PanelPriceBasis,
    values: Vec<f64>,
    missing: Vec<Option<MissingReason>>,
) -> Result<(Vec<f64>, Vec<Option<MissingReason>>), DataError> {
    let field_indices: BTreeMap<&str, usize> = input_fields
        .iter()
        .enumerate()
        .map(|(i, f)| (f.as_str(), i))
        .collect();
    let cells_per_channel =
        dates
            .len()
            .checked_mul(instruments.len())
            .ok_or_else(|| DataError::Internal {
                reason: "Panel channel shape overflow".to_string(),
            })?;
    let (output_values, output_missing) = match basis {
        PanelPriceBasis::Raw => {
            if input_fields != fields {
                return Err(DataError::Internal {
                    reason: "Raw Panel input/output fields diverged after validation".to_string(),
                });
            }
            (values, missing)
        }
        PanelPriceBasis::BackwardAdjusted {
            anchor: AdjustmentAnchor::FirstValid,
        } => {
            let output_cell_count =
                fields
                    .len()
                    .checked_mul(cells_per_channel)
                    .ok_or_else(|| DataError::Internal {
                        reason: "adjusted Panel shape overflow".to_string(),
                    })?;
            let mut adjusted_values = Vec::new();
            adjusted_values
                .try_reserve_exact(output_cell_count)
                .map_err(|error| DataError::Internal {
                    reason: format!("adjusted Panel value allocation failed: {error}"),
                })?;
            let mut adjusted_missing = Vec::new();
            adjusted_missing
                .try_reserve_exact(output_cell_count)
                .map_err(|error| DataError::Internal {
                    reason: format!("adjusted Panel missing allocation failed: {error}"),
                })?;
            for field in fields {
                let channel = *field_indices.get(field.as_str()).ok_or_else(|| {
                    DataError::UnknownReference {
                        kind: ReferenceKind::Field,
                        key: field.as_str().to_string(),
                    }
                })?;
                let start = channel * cells_per_channel;
                adjusted_values.extend_from_slice(&values[start..start + cells_per_channel]);
                adjusted_missing.extend_from_slice(&missing[start..start + cells_per_channel]);
            }
            let adjustment_channel =
                *field_indices
                    .get("adj_factor")
                    .ok_or_else(|| DataError::UnknownReference {
                        kind: ReferenceKind::Field,
                        key: "adj_factor".to_string(),
                    })?;
            let price_channels: Vec<(usize, usize)> = fields
                .iter()
                .enumerate()
                .filter(|(_, field)| matches!(field.as_str(), "close" | "vwap"))
                .map(|(output, field)| {
                    let input = *field_indices
                        .get(field.as_str())
                        .expect("output field is an input field");
                    (output, input)
                })
                .collect();
            if price_channels.is_empty() {
                return Err(DataError::Internal {
                    reason: "BackwardAdjusted Panel requires close or vwap".to_string(),
                });
            }
            for (instrument_index, instrument) in instruments.iter().enumerate() {
                let any_price_present = (0..dates.len()).any(|date_index| {
                    price_channels.iter().any(|(_, input_channel)| {
                        let offset = input_channel * cells_per_channel
                            + date_index * instruments.len()
                            + instrument_index;
                        missing[offset].is_none()
                    })
                });
                if !any_price_present {
                    // Window-inactive instrument (e.g., redeemed/delisted before window
                    // or suspended with no valid price bars in [start, end]): keep its
                    // output price cells all-NaN / Missing without failing panel assembly.
                    continue;
                }
                let anchor = (0..dates.len()).find_map(|date_index| {
                    let adjustment_offset = adjustment_channel * cells_per_channel
                        + date_index * instruments.len()
                        + instrument_index;
                    let factor_present = missing[adjustment_offset].is_none()
                        && values[adjustment_offset].is_finite()
                        && values[adjustment_offset] > 0.0;
                    let price_present = price_channels.iter().any(|(_, input_channel)| {
                        let offset = input_channel * cells_per_channel
                            + date_index * instruments.len()
                            + instrument_index;
                        missing[offset].is_none()
                    });
                    (factor_present && price_present).then_some(values[adjustment_offset])
                });
                let anchor = anchor.ok_or_else(|| DataError::PriceUnavailable {
                    reason: format!(
                        "instrument {:?} has no first valid adjustment anchor in the Panel window",
                        instrument
                    ),
                })?;
                for (date_index, date) in dates.iter().enumerate() {
                    let adjustment_offset = adjustment_channel * cells_per_channel
                        + date_index * instruments.len()
                        + instrument_index;
                    for (output_channel, input_channel) in &price_channels {
                        let input_offset = input_channel * cells_per_channel
                            + date_index * instruments.len()
                            + instrument_index;
                        if missing[input_offset].is_some() {
                            continue;
                        }
                        if missing[adjustment_offset].is_some()
                            || !values[adjustment_offset].is_finite()
                            || values[adjustment_offset] <= 0.0
                        {
                            return Err(DataError::PriceUnavailable {
                                reason: format!(
                                    "instrument {:?} has present price but invalid adj_factor on {:?}",
                                    instrument, date
                                ),
                            });
                        }
                        let adjusted = values[input_offset] * values[adjustment_offset] / anchor;
                        if !adjusted.is_finite() {
                            return Err(DataError::PriceUnavailable {
                                reason: format!(
                                    "instrument {:?} adjustment is non-finite on {:?}",
                                    instrument, date
                                ),
                            });
                        }
                        let output_offset = output_channel * cells_per_channel
                            + date_index * instruments.len()
                            + instrument_index;
                        adjusted_values[output_offset] = adjusted;
                    }
                }
            }
            (adjusted_values, adjusted_missing)
        }
        PanelPriceBasis::BackwardAdjusted {
            anchor: AdjustmentAnchor::Cumulative,
        } => {
            let output_cell_count =
                fields
                    .len()
                    .checked_mul(cells_per_channel)
                    .ok_or_else(|| DataError::Internal {
                        reason: "cumulative adjusted Panel shape overflow".to_string(),
                    })?;
            let mut adjusted_values = Vec::new();
            adjusted_values
                .try_reserve_exact(output_cell_count)
                .map_err(|error| DataError::Internal {
                    reason: format!("cumulative adjusted Panel value allocation failed: {error}"),
                })?;
            let mut adjusted_missing = Vec::new();
            adjusted_missing
                .try_reserve_exact(output_cell_count)
                .map_err(|error| DataError::Internal {
                    reason: format!("cumulative adjusted Panel missing allocation failed: {error}"),
                })?;
            let needs_adj = fields
                .iter()
                .any(|f| super::panel::is_cumulative_adjusted_field(f.as_str()));
            let adjustment_channel = if needs_adj {
                Some(*field_indices.get("adj_factor").ok_or_else(|| {
                    DataError::UnknownReference {
                        kind: ReferenceKind::Field,
                        key: "adj_factor".to_string(),
                    }
                })?)
            } else {
                None
            };
            for (output_channel, field) in fields.iter().enumerate() {
                let physical_name = super::panel::raw_escape_hatch_physical_field(field.as_str())
                    .unwrap_or(field.as_str());
                let input_channel = *field_indices.get(physical_name).ok_or_else(|| {
                    DataError::UnknownReference {
                        kind: ReferenceKind::Field,
                        key: physical_name.to_string(),
                    }
                })?;
                let start = input_channel * cells_per_channel;
                adjusted_values.extend_from_slice(&values[start..start + cells_per_channel]);
                adjusted_missing.extend_from_slice(&missing[start..start + cells_per_channel]);

                let is_price = super::panel::is_cumulative_adjusted_price_field(field.as_str());
                let is_volume = super::panel::is_cumulative_adjusted_volume_field(field.as_str());
                if !is_price && !is_volume {
                    continue;
                }
                let adj_channel = adjustment_channel.expect("needs_adj checked above");
                for (date_index, date) in dates.iter().enumerate() {
                    for (instrument_index, instrument) in instruments.iter().enumerate() {
                        let cell_index = date_index * instruments.len() + instrument_index;
                        let input_offset = input_channel * cells_per_channel + cell_index;
                        if missing[input_offset].is_some() {
                            continue;
                        }
                        let adjustment_offset = adj_channel * cells_per_channel + cell_index;
                        if missing[adjustment_offset].is_some()
                            || !values[adjustment_offset].is_finite()
                            || values[adjustment_offset] <= 0.0
                        {
                            return Err(DataError::PriceUnavailable {
                                reason: format!(
                                    "instrument {:?} has present {:?} but invalid adj_factor on {:?}",
                                    instrument,
                                    field.as_str(),
                                    date
                                ),
                            });
                        }
                        let adjusted = if is_price {
                            values[input_offset] * values[adjustment_offset]
                        } else {
                            values[input_offset] / values[adjustment_offset]
                        };
                        if !adjusted.is_finite() {
                            return Err(DataError::PriceUnavailable {
                                reason: format!(
                                    "instrument {:?} cumulative adjustment for {:?} is non-finite on {:?}",
                                    instrument,
                                    field.as_str(),
                                    date
                                ),
                            });
                        }
                        let output_offset = output_channel * cells_per_channel + cell_index;
                        adjusted_values[output_offset] = adjusted;
                    }
                }
            }
            (adjusted_values, adjusted_missing)
        }
    };
    Ok((output_values, output_missing))
}
