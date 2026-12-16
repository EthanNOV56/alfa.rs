//! Direct in-memory `AssembledDataEnv` assembly and pure-Rust sidecar left-join (L1).
//!
//! Eliminates temporary `view.parquet`, `panel_1d.parquet`, `trade_cal.parquet`, and
//! `lab.toml` disk round-trips for `AlfarsLab.from_parquet`, `from_dataframe`,
//! `from_data_spec`, and `lab.data.attach` while preserving 100% of Rust `Pool`,
//! `Feed`, `Archive`, `BoundCalendar`, `DatasetRegistry`, and `MarketInputBinding`
//! invariants.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::Path;
use std::sync::Arc;

use crate::Sha256Hasher;
use ahash::AHashMap;
use arrow::array::Array;
use chrono::NaiveDate;

use alfars_core::time::{Date, DateRange, Frequency, Timestamp};

use crate::schema::types::ColumnarBatch;
use crate::storage::config::{
    InstrumentSymbol, MarketInputBinding, SourceDecl, SourceKind, assemble_schema_map,
    derive_dataset_contract,
};
use crate::storage::sources::tushare::source::{TushareHiveSource, TushareProduct};
use crate::storage::sources::{ParquetFileSource, stable_category_hash_i64, stable_instrument_id};
use crate::{
    Archive, AssembledDataEnv, AssetClass, BoundCalendar, CalendarDay, CalendarFacts, CalendarKind,
    CalendarVersion, CaliberDecl, Capability, DataContract, DataError, DataSource,
    DatasetDescriptor, DatasetHandle, DatasetRegistry, DisclosureDecl, Feed, FeedStream,
    FieldDType, FieldName, FieldSpec, Gateway, InstrumentId, PitRule, RawBatch, RawRow, RawRows,
    ReferenceKind, SourceCapabilities, SourceId, SourceSchemaMap, StorageHandle, Store,
    SubscriptionList, SyncCursor,
};

use super::table::{
    ColumnData, ColumnKind, DataTable, epoch_days_to_naive_date, naive_date_to_epoch_days,
};

/// Options controlling direct in-memory `AssembledDataEnv` construction from a `DataTable`.
#[derive(Debug, Clone)]
pub struct InMemoryEnvOptions {
    pub symbols: Option<Vec<String>>,
    pub fields: Option<Vec<String>>,
    pub rename: Option<BTreeMap<String, String>>,
    pub aliases: Option<BTreeMap<String, String>>,
    pub calendar_source: Option<std::path::PathBuf>,
    pub calendar_dates: Option<Vec<NaiveDate>>,
    pub custom_fields: Option<Vec<String>>,
    pub allow_custom_fields: bool,
    pub market: String,
    pub scope: String,
    pub precomputed_symbols: Option<Vec<String>>,
    pub cutoff: Option<NaiveDate>,
}

impl Default for InMemoryEnvOptions {
    fn default() -> Self {
        Self {
            symbols: None,
            fields: None,
            rename: None,
            aliases: None,
            calendar_source: None,
            calendar_dates: None,
            custom_fields: None,
            allow_custom_fields: true,
            market: "CN".to_string(),
            scope: "research".to_string(),
            precomputed_symbols: None,
            cutoff: None,
        }
    }
}

/// Summary metadata resolved during in-memory environment construction.
#[derive(Debug, Clone)]
pub struct InMemoryEnvMeta {
    pub physical_date_col: String,
    pub physical_symbol_col: Option<String>,
    pub rename_map: BTreeMap<String, String>,
    pub symbols: Vec<String>,
    pub content_fingerprint: String,
}

/// In-memory `DataSource` backed directly by an `Arc<DataTable>`.
///
/// Serves `Feed::sync_projected` via `pull_columnar_projected` with zero disk I/O
/// and zero intermediate Parquet/TOML serialization.
pub struct InMemoryTableSource {
    id: SourceId,
    table: Arc<DataTable>,
    schema_map: SourceSchemaMap,
    physical_date_col: String,
    physical_symbol_col: Option<String>,
    /// Pre-parsed row dates `(epoch_days, valid)` matching `table` rows.
    parsed_dates: (Vec<i32>, Vec<u8>),
}

impl InMemoryTableSource {
    pub fn new(
        id: SourceId,
        table: Arc<DataTable>,
        schema_map: SourceSchemaMap,
        physical_date_col: String,
        physical_symbol_col: Option<String>,
    ) -> Result<Self, DataError> {
        let parsed_dates = table
            .column(&physical_date_col)
            .ok_or_else(|| DataError::UnknownReference {
                kind: ReferenceKind::Field,
                key: format!("{physical_date_col} (in-memory 1d_panel trade_date column)"),
            })?
            .to_date32();
        Ok(Self {
            id,
            table,
            schema_map,
            physical_date_col,
            physical_symbol_col,
            parsed_dates,
        })
    }

    fn canonical_to_physical(&self, canonical: &str) -> String {
        self.schema_map
            .entries
            .iter()
            .find(|e| e.field.as_str() == canonical)
            .map(|e| e.source_column.clone())
            .unwrap_or_else(|| canonical.to_string())
    }

    /// True if the backing `DataTable` contains a `ColumnData::Str` column addressable by
    /// `col_name` (either canonical or physical name) (AF-130).
    pub fn has_string_column(&self, col_name: &str) -> bool {
        let phys = self.canonical_to_physical(col_name);
        self.table
            .column(&phys)
            .or_else(|| self.table.column(col_name))
            .is_some_and(|c| matches!(c, ColumnData::Str(_)))
    }

    /// Canonical names of non-key string columns retained in the backing `DataTable` (AF-130).
    pub fn string_column_names(&self) -> Vec<String> {
        let mut names = BTreeSet::new();
        for (phys, col) in self.table.columns() {
            if !matches!(col, ColumnData::Str(_)) {
                continue;
            }
            if phys == &self.physical_date_col
                || self.physical_symbol_col.as_deref() == Some(phys.as_str())
            {
                continue;
            }
            let canon = self
                .schema_map
                .entries
                .iter()
                .find(|e| e.source_column == *phys)
                .map(|e| e.field.as_str().to_string())
                .unwrap_or_else(|| phys.clone());
            names.insert(canon);
        }
        names.into_iter().collect()
    }

    /// Look up exact original string values for each `(date, symbol)` cell in row-major order
    /// (`dates.len() * codes.len()`), returning `None` for missing or null cells (AF-130).
    ///
    /// Respects any physical cutoff already applied to `self.table`.
    pub fn string_column_panel(
        &self,
        col_name: &str,
        dates: &[NaiveDate],
        codes: &[String],
    ) -> Result<Vec<Option<String>>, DataError> {
        let phys = self.canonical_to_physical(col_name);
        let col = self
            .table
            .column(&phys)
            .or_else(|| self.table.column(col_name))
            .ok_or_else(|| DataError::UnknownReference {
                kind: ReferenceKind::Field,
                key: format!("{col_name} (in-memory string column)"),
            })?;
        let ColumnData::Str(str_arr) = col else {
            return Err(DataError::Contract {
                detail: format!(
                    "column {col_name:?} is not a string column (kind: {:?})",
                    col.kind()
                ),
            });
        };

        let n_dates = dates.len();
        let n_codes = codes.len();
        if n_dates == 0 || n_codes == 0 {
            return Ok(Vec::new());
        }

        let sym_arr = match &self.physical_symbol_col {
            Some(sc) => Some(
                self.table
                    .column(sc)
                    .ok_or_else(|| DataError::UnknownReference {
                        kind: ReferenceKind::Field,
                        key: format!("{sc} (in-memory 1d_panel symbol column)"),
                    })?
                    .to_str_array(),
            ),
            None => None,
        };

        let mut date_positions: AHashMap<i32, Vec<usize>> = AHashMap::with_capacity(n_dates);
        for (di, &dt) in dates.iter().enumerate() {
            date_positions
                .entry(naive_date_to_epoch_days(dt))
                .or_default()
                .push(di);
        }

        let mut code_positions: AHashMap<&str, Vec<usize>> = AHashMap::with_capacity(n_codes);
        for (ci, code) in codes.iter().enumerate() {
            code_positions.entry(code.as_str()).or_default().push(ci);
        }

        let single_code_slice = [0usize];
        let mut out: Vec<Option<String>> = vec![None; n_dates * n_codes];
        let (ref d_days, ref d_valid) = self.parsed_dates;
        let n_rows = self.table.num_rows();

        for (r, (&day, &valid)) in d_days.iter().zip(d_valid.iter()).enumerate().take(n_rows) {
            if valid == 0 {
                continue;
            }
            let Some(d_idxs) = date_positions.get(&day) else {
                continue;
            };
            let c_idxs: &[usize] = match &sym_arr {
                Some(arr) => {
                    if arr.is_null(r) {
                        continue;
                    }
                    let Some(idxs) = code_positions.get(arr.value(r)) else {
                        continue;
                    };
                    idxs.as_slice()
                }
                None => {
                    if n_codes == 1 {
                        &single_code_slice
                    } else {
                        continue;
                    }
                }
            };
            let cell_val = (!str_arr.is_null(r)).then(|| str_arr.value(r).to_string());
            for &di in d_idxs {
                let row_off = di * n_codes;
                for &ci in c_idxs {
                    if let Some(slot) = out.get_mut(row_off + ci) {
                        *slot = cell_val.clone();
                    }
                }
            }
        }

        Ok(out)
    }
}

impl DataSource for InMemoryTableSource {
    fn capabilities(&self) -> SourceCapabilities {
        SourceCapabilities {
            source: self.id,
            capabilities: vec![Capability::BatchPull, Capability::FileScan],
            schema_map: self.schema_map.clone(),
            derived_fields: Vec::new(),
        }
    }

    fn subscribe(&mut self, _list: &SubscriptionList) -> Result<FeedStream, DataError> {
        Err(DataError::UnsupportedCapability {
            source: self.id,
            capability: Capability::Stream,
        })
    }

    fn pull_batch(
        &mut self,
        _dataset: &DatasetHandle,
        _window: Option<DateRange>,
        _cursor: Option<&SyncCursor>,
    ) -> Result<RawBatch, DataError> {
        // Columnar fast path (`pull_columnar_projected`) always handles D1 row-face pulls;
        // provide an explicit empty text batch fallback only if called directly.
        Ok(RawBatch {
            source: self.id,
            rows: RawRows::Text(Vec::<RawRow>::new()),
            received_at: Timestamp::from_micros(0),
            encoding_applied: true,
        })
    }

    fn cursor(&self, _dataset: &DatasetHandle) -> Result<Option<SyncCursor>, DataError> {
        Ok(None)
    }

    fn ack(&mut self, _dataset: &DatasetHandle, _cursor: &SyncCursor) -> Result<(), DataError> {
        Ok(())
    }

    fn is_single_file_panel(&self) -> bool {
        true
    }

    fn pull_columnar_projected(
        &mut self,
        _dataset: &DatasetHandle,
        window: Option<DateRange>,
        projected_canonical_fields: Option<&[String]>,
        contract: &DataContract,
        supply: Option<&HashSet<String>>,
    ) -> Result<Option<ColumnarBatch>, DataError> {
        let n_rows = self.table.num_rows();

        // Determine which canonical fields to project
        let wanted_canon: Option<HashSet<&str>> = projected_canonical_fields.map(|fields| {
            let mut s: HashSet<&str> = HashSet::with_capacity(fields.len() + 4);
            for f in fields {
                s.insert(f.as_str());
                if f == "vwap" {
                    s.insert("amount");
                    s.insert("volume");
                }
            }
            s
        });

        let mut col_specs: Vec<(String, FieldName)> = Vec::new();
        let mut seen_canon: HashSet<&str> = HashSet::new();
        for spec in &contract.fields {
            let cname = spec.name.as_str();
            if cname == "trade_date" || cname == "symbol" || spec.dtype == FieldDType::Text {
                continue;
            }
            if let Some(ref w) = wanted_canon
                && !w.contains(cname)
            {
                continue;
            }
            if !seen_canon.insert(cname) {
                continue;
            }
            let phys = self.canonical_to_physical(cname);
            if !self.table.has_column(&phys) {
                return Err(DataError::UnknownReference {
                    kind: ReferenceKind::Field,
                    key: format!("{phys} (in-memory panel column for {cname})"),
                });
            }
            col_specs.push((phys, spec.name.clone()));
        }

        let sym_arr = match &self.physical_symbol_col {
            Some(sc) => Some(
                self.table
                    .column(sc)
                    .ok_or_else(|| DataError::UnknownReference {
                        kind: ReferenceKind::Field,
                        key: format!("{sc} (in-memory 1d_panel symbol column)"),
                    })?
                    .to_str_array(),
            ),
            None => None,
        };

        let active_supply = supply.filter(|s| !s.is_empty());
        let mut sym_cache: AHashMap<&str, (InstrumentId, bool)> = AHashMap::with_capacity(2048);

        let mut out_dates: Vec<Date> = Vec::with_capacity(n_rows);
        let mut out_instruments: Vec<InstrumentId> = Vec::with_capacity(n_rows);
        let mut keep_rows: Vec<usize> = Vec::with_capacity(n_rows);
        let mut saw_in_window_row = false;

        let (ref d_days, ref d_valid) = self.parsed_dates;
        for (r, (&day_i32, &valid)) in d_days.iter().zip(d_valid.iter()).enumerate().take(n_rows) {
            if valid == 0 {
                continue;
            }
            if day_i32 < 0 {
                return Err(DataError::Transport {
                    source: self.id,
                    reason: format!("pre-epoch Date32 {day_i32} is unsupported"),
                });
            }
            let row_date = Date::from_days(day_i32 as u32);
            if let Some(w) = window
                && (row_date < w.start() || row_date > w.end())
            {
                continue;
            }
            saw_in_window_row = true;

            let inst = match &sym_arr {
                None => {
                    if active_supply.is_some() {
                        continue;
                    }
                    InstrumentId(0)
                }
                Some(arr) => {
                    if arr.is_null(r) {
                        if active_supply.is_some() {
                            continue;
                        }
                        InstrumentId(0)
                    } else {
                        let s = arr.value(r);
                        let (id, ok) = *sym_cache.entry(s).or_insert_with(|| {
                            let ok = active_supply.is_none_or(|sup| sup.contains(s));
                            (stable_instrument_id(s), ok)
                        });
                        if !ok {
                            continue;
                        }
                        id
                    }
                }
            };

            out_dates.push(row_date);
            out_instruments.push(inst);
            keep_rows.push(r);
        }

        if active_supply.is_some() && saw_in_window_row && out_dates.is_empty() {
            return Err(DataError::Internal {
                reason: "source window non-empty but the declared supply matched zero rows"
                    .to_string(),
            });
        }

        let all_kept = keep_rows.len() == n_rows;
        let out_len = keep_rows.len();
        let mut out_cols: Vec<(FieldName, Vec<f64>)> = Vec::with_capacity(col_specs.len());

        for (phys, canon) in col_specs {
            let col = self
                .table
                .column(&phys)
                .ok_or_else(|| DataError::UnknownReference {
                    kind: ReferenceKind::Field,
                    key: phys.clone(),
                })?;
            let vals = extract_column_as_f64_rows(col, &keep_rows, all_kept, out_len);
            out_cols.push((canon, vals));
        }

        Ok(Some(ColumnarBatch {
            dates: out_dates,
            instruments: out_instruments,
            columns: out_cols,
            received_at: Timestamp::from_micros(0),
        }))
    }

    fn has_string_column(&self, col_name: &str) -> bool {
        InMemoryTableSource::has_string_column(self, col_name)
    }

    fn string_column_names(&self) -> Vec<String> {
        InMemoryTableSource::string_column_names(self)
    }

    fn string_column_panel(
        &self,
        col_name: &str,
        dates: &[NaiveDate],
        codes: &[String],
    ) -> Result<Vec<Option<String>>, DataError> {
        InMemoryTableSource::string_column_panel(self, col_name, dates, codes)
    }

    fn validate(&self) -> Result<(), DataError> {
        if !self.table.has_column(&self.physical_date_col) {
            return Err(DataError::Contract {
                detail: format!(
                    "in-memory table missing date column {:?}",
                    self.physical_date_col
                ),
            });
        }
        Ok(())
    }
}

fn extract_column_as_f64_rows(
    col: &ColumnData,
    keep_rows: &[usize],
    all_kept: bool,
    out_len: usize,
) -> Vec<f64> {
    match col {
        ColumnData::F64 { values, valid } => {
            // ColumnData::F64 invariant: null positions already store f64::NAN
            let _ = valid;
            if all_kept {
                values.clone()
            } else {
                let mut dst = Vec::with_capacity(out_len);
                for &r in keep_rows {
                    dst.push(values[r]);
                }
                dst
            }
        }
        ColumnData::I64 { values, valid } => {
            let mut dst = Vec::with_capacity(out_len);
            match valid {
                None => {
                    for &r in keep_rows {
                        dst.push(values[r] as f64);
                    }
                }
                Some(m) => {
                    for &r in keep_rows {
                        dst.push(if m[r] == 0 {
                            f64::NAN
                        } else {
                            values[r] as f64
                        });
                    }
                }
            }
            dst
        }
        ColumnData::Bool { values, valid } => {
            let mut dst = Vec::with_capacity(out_len);
            match valid {
                None => {
                    for &r in keep_rows {
                        dst.push(if values[r] != 0 { 1.0 } else { 0.0 });
                    }
                }
                Some(m) => {
                    for &r in keep_rows {
                        dst.push(if m[r] == 0 {
                            f64::NAN
                        } else if values[r] != 0 {
                            1.0
                        } else {
                            0.0
                        });
                    }
                }
            }
            dst
        }
        ColumnData::Str(arr) => {
            let mut dst = Vec::with_capacity(out_len);
            let mut cache: AHashMap<&str, f64> = AHashMap::new();
            for &r in keep_rows {
                if arr.is_null(r) {
                    dst.push(f64::NAN);
                } else {
                    let s = arr.value(r);
                    let h = *cache
                        .entry(s)
                        .or_insert_with(|| stable_category_hash_i64(s) as f64);
                    dst.push(h);
                }
            }
            dst
        }
        ColumnData::Date32 { values, valid } => {
            let mut dst = Vec::with_capacity(out_len);
            match valid {
                None => {
                    for &r in keep_rows {
                        dst.push(f64::from(values[r]));
                    }
                }
                Some(m) => {
                    for &r in keep_rows {
                        dst.push(if m[r] == 0 {
                            f64::NAN
                        } else {
                            f64::from(values[r])
                        });
                    }
                }
            }
            dst
        }
    }
}

/// Build a `BoundCalendar` directly from sorted open `NaiveDate`s (zero temp Parquet).
pub fn build_bound_calendar_from_dates(
    source_name: &str,
    dates: &[NaiveDate],
    market: &str,
) -> Result<BoundCalendar, DataError> {
    let mut uniq_days: Vec<i32> = dates
        .iter()
        .map(|&d| naive_date_to_epoch_days(d))
        .filter(|&d| d >= 0)
        .collect();
    uniq_days.sort_unstable();
    uniq_days.dedup();
    if uniq_days.is_empty() {
        return Err(DataError::Contract {
            detail: "cannot build trading calendar from empty dates".into(),
        });
    }
    let mut days = Vec::with_capacity(uniq_days.len());
    for d in uniq_days {
        let date = Date::from_days(d as u32);
        days.push(CalendarDay {
            date,
            sessions: crate::panel::cn_equity_sessions(date)?,
            tags: Vec::new(),
        });
    }
    BoundCalendar::try_new(
        source_name.to_string(),
        Arc::new(CalendarFacts {
            kind: CalendarKind::Trading,
            version: CalendarVersion::Official,
            market: market.to_string(),
            days,
            published_at: Timestamp::from_micros(1),
        }),
    )
}

/// Load a `BoundCalendar` from an on-disk `calendar_source` (either a Tushare root
/// directory containing `_fetch_state.json` or a standalone Parquet calendar file).
pub fn load_bound_calendar_from_path(
    cal_path: &Path,
    source_name: &str,
) -> Result<BoundCalendar, DataError> {
    let resolved = super::spec::normalize_path(cal_path);
    if resolved.is_dir() && resolved.join("_fetch_state.json").is_file() {
        let src = TushareHiveSource::new(SourceId(1), resolved.to_string_lossy().as_ref())
            .with_product(TushareProduct::Calendar);
        src.bound_calendar(source_name)
    } else {
        let src = ParquetFileSource::new(SourceId(1), resolved.to_string_lossy().as_ref())
            .with_calendar_file_layout();
        src.bound_calendar(source_name)
    }
}

/// Compute a fast deterministic 16-hex-char content fingerprint of an in-memory `DataTable`
/// so `t2_weights` market caches never collide across distinct in-memory tables.
pub fn fingerprint_data_table(table: &DataTable) -> String {
    let mut hasher = Sha256Hasher::new();
    hasher.update(b"alfars.mem_table.v1:");
    hasher.update((table.num_rows() as u64).to_le_bytes());
    hasher.update((table.num_cols() as u64).to_le_bytes());
    for (name, col) in table.columns() {
        hasher.update(name.as_bytes());
        hasher.update([0u8]);
        match col {
            ColumnData::F64 { values, valid } => {
                hasher.update(b"f64");
                for &v in values {
                    let bits = if v.is_nan() {
                        0x7ff8_0000_0000_0000u64
                    } else {
                        v.to_bits()
                    };
                    hasher.update(bits.to_le_bytes());
                }
                if let Some(m) = valid {
                    hasher.update(m);
                }
            }
            ColumnData::I64 { values, valid } => {
                hasher.update(b"i64");
                for &v in values {
                    hasher.update(v.to_le_bytes());
                }
                if let Some(m) = valid {
                    hasher.update(m);
                }
            }
            ColumnData::Bool { values, valid } => {
                hasher.update(b"bool");
                hasher.update(values);
                if let Some(m) = valid {
                    hasher.update(m);
                }
            }
            ColumnData::Date32 { values, valid } => {
                hasher.update(b"d32");
                for &v in values {
                    hasher.update(v.to_le_bytes());
                }
                if let Some(m) = valid {
                    hasher.update(m);
                }
            }
            ColumnData::Str(arr) => {
                hasher.update(b"str");
                for i in 0..arr.len() {
                    if arr.is_null(i) {
                        hasher.update([0xffu8]);
                    } else {
                        let s = arr.value(i);
                        hasher.update((s.len() as u32).to_le_bytes());
                        hasher.update(s.as_bytes());
                    }
                }
            }
        }
    }
    let mut hex = hasher.finalize_hex();
    hex.truncate(16);
    hex
}

/// Assemble a complete `AssembledDataEnv` directly in memory from a `DataTable`
/// (zero temporary Parquet files, zero temporary `lab.toml`).
pub fn assemble_in_memory_env(
    table: Arc<DataTable>,
    opts: &InMemoryEnvOptions,
) -> Result<(AssembledDataEnv, InMemoryEnvMeta), DataError> {
    if opts.rename.is_some() && opts.aliases.is_some() {
        return Err(DataError::Contract {
            detail: "pass either rename= or aliases=, not both".into(),
        });
    }

    let col_names = table.column_names();
    let col_set: HashSet<&str> = col_names.iter().map(String::as_str).collect();

    // 1) Resolve physical -> canonical rename map (AF-120: partial rename preserves all
    //    unmentioned columns except physical columns colliding with an explicit target name).
    let mut rename_map: BTreeMap<String, String> = BTreeMap::new();
    if let Some(ref ren) = opts.rename {
        for (k, v) in ren {
            rename_map.insert(k.clone(), v.clone());
        }
        let mut used_targets: HashSet<String> = rename_map.values().cloned().collect();

        if !used_targets.contains("symbol")
            && let Some(sym_col) = ["ts_code", "symbol", "code"]
                .into_iter()
                .find(|&c| col_set.contains(c) && !rename_map.contains_key(c))
        {
            rename_map.insert(sym_col.to_string(), "symbol".into());
            used_targets.insert("symbol".into());
        }
        if !used_targets.contains("trade_date")
            && let Some(date_col) = ["trade_date", "date"]
                .into_iter()
                .find(|&c| col_set.contains(c) && !rename_map.contains_key(c))
        {
            rename_map.insert(date_col.to_string(), "trade_date".into());
            used_targets.insert("trade_date".into());
        }

        let custom_set: HashSet<&str> = opts
            .custom_fields
            .as_deref()
            .unwrap_or(&[])
            .iter()
            .map(String::as_str)
            .collect();

        let mut auto_cols: Vec<String> = Vec::new();
        for (c, col_data) in table.columns() {
            if rename_map.contains_key(c)
                || used_targets.contains(c.as_str())
                || matches!(c.as_str(), "trade_date" | "year" | "date")
            {
                continue;
            }
            let kind = col_data.kind();
            let is_numeric = matches!(kind, ColumnKind::F64 | ColumnKind::I64);
            let is_ingestable = is_numeric || matches!(kind, ColumnKind::Bool | ColumnKind::Str);
            if is_numeric
                || (is_ingestable
                    && (opts.allow_custom_fields
                        || custom_set.contains(c.as_str())
                        || opts.fields.is_some()))
            {
                auto_cols.push(c.clone());
            }
        }

        let selected: Vec<String> = match &opts.fields {
            Some(fs) => fs.clone(),
            None => auto_cols,
        };
        for col in selected {
            if rename_map.contains_key(&col) || used_targets.contains(col.as_str()) {
                continue;
            }
            if !col_set.contains(col.as_str()) {
                return Err(DataError::Contract {
                    detail: format!("requested field {col:?} not in table schema {col_names:?}"),
                });
            }
            used_targets.insert(col.clone());
            rename_map.insert(col.clone(), col);
        }
    } else {
        let mut alias_dict: BTreeMap<String, String> = BTreeMap::new();
        if let Some(ref al) = opts.aliases {
            for (k, v) in al {
                if !col_set.contains(k.as_str()) {
                    return Err(DataError::Contract {
                        detail: format!(
                            "alias source column {k:?} not in table schema {col_names:?}"
                        ),
                    });
                }
                alias_dict.insert(k.clone(), v.clone());
            }
        }
        if let Some((sym_col, _)) = alias_dict.iter().find(|(_, v)| v.as_str() == "symbol") {
            rename_map.insert(sym_col.clone(), "symbol".into());
        } else {
            let sym_col = ["ts_code", "symbol", "code"]
                .into_iter()
                .find(|&c| col_set.contains(c))
                .ok_or_else(|| DataError::Contract {
                    detail: format!(
                        "table schema {col_names:?} has no symbol column (expected ts_code/symbol/code or pass rename=/aliases=)"
                    ),
                })?;
            rename_map.insert(sym_col.to_string(), "symbol".into());
        }

        if let Some((date_col, _)) = alias_dict.iter().find(|(_, v)| v.as_str() == "trade_date") {
            rename_map.insert(date_col.clone(), "trade_date".into());
        } else {
            let date_col = ["trade_date", "date"]
                .into_iter()
                .find(|&c| col_set.contains(c))
                .ok_or_else(|| DataError::Contract {
                    detail: format!(
                        "1d_panel table schema {col_names:?} has no date column (expected trade_date/date or pass rename=/aliases=)"
                    ),
                })?;
            rename_map.insert(date_col.to_string(), "trade_date".into());
        }

        for (phys, canon) in &alias_dict {
            rename_map.insert(phys.clone(), canon.clone());
        }

        let custom_set: HashSet<&str> = opts
            .custom_fields
            .as_deref()
            .unwrap_or(&[])
            .iter()
            .map(String::as_str)
            .collect();

        let mut auto_cols: Vec<String> = Vec::new();
        for (c, col_data) in table.columns() {
            if rename_map.contains_key(c) || matches!(c.as_str(), "trade_date" | "year" | "date") {
                continue;
            }
            let kind = col_data.kind();
            let is_numeric = matches!(kind, ColumnKind::F64 | ColumnKind::I64);
            let is_ingestable = is_numeric || matches!(kind, ColumnKind::Bool | ColumnKind::Str);
            if is_numeric
                || (is_ingestable
                    && (opts.allow_custom_fields
                        || custom_set.contains(c.as_str())
                        || opts.fields.is_some()))
            {
                auto_cols.push(c.clone());
            }
        }

        let selected: Vec<String> = match &opts.fields {
            Some(fs) => fs.clone(),
            None => auto_cols,
        };
        for col in selected {
            if rename_map.contains_key(&col) {
                continue;
            }
            if !col_set.contains(col.as_str()) {
                return Err(DataError::Contract {
                    detail: format!("requested field {col:?} not in table schema {col_names:?}"),
                });
            }
            let target = alias_dict.get(&col).cloned().unwrap_or_else(|| col.clone());
            rename_map.insert(col, target);
        }
    }

    let physical_symbol_col = rename_map
        .iter()
        .find(|(_, v)| v.as_str() == "symbol")
        .map(|(k, _)| k.clone());
    let physical_date_col = rename_map
        .iter()
        .find(|(_, v)| v.as_str() == "trade_date")
        .map(|(k, _)| k.clone())
        .or_else(|| {
            if col_set.contains("trade_date") {
                Some("trade_date".to_string())
            } else if col_set.contains("date") {
                Some("date".to_string())
            } else {
                None
            }
        })
        .ok_or_else(|| DataError::Contract {
            detail: format!("cannot determine date column in schema {col_names:?}"),
        })?;

    // 2) Resolve unique sorted symbol list
    let sym_list: Vec<String> = if let Some(ref explicit_syms) = opts.symbols {
        let mut seen = HashSet::new();
        let mut out = Vec::with_capacity(explicit_syms.len());
        for s in explicit_syms {
            if !seen.insert(s.as_str()) {
                return Err(DataError::Contract {
                    detail: format!("duplicate instrument symbol {s:?}"),
                });
            }
            out.push(s.clone());
        }
        out
    } else if let Some(ref pre) = opts.precomputed_symbols {
        pre.clone()
    } else {
        let Some(ref phys_sym) = physical_symbol_col else {
            return Err(DataError::Contract {
                detail: "symbols= is required when rename= omits a mapping to 'symbol'".into(),
            });
        };
        let arr = table
            .column(phys_sym)
            .ok_or_else(|| DataError::Contract {
                detail: format!("symbol column {phys_sym:?} not found in table"),
            })?
            .to_str_array();
        let mut uniq: BTreeSet<String> = BTreeSet::new();
        for i in 0..arr.len() {
            if !arr.is_null(i) {
                uniq.insert(arr.value(i).to_string());
            }
        }
        uniq.into_iter().collect()
    };

    // 3) Build BoundCalendar (in-memory dates OR explicit calendar_source file/dir)
    let mut source_roots = BTreeMap::new();
    let bound_calendar: Arc<BoundCalendar> = if let Some(ref cal_path) = opts.calendar_source {
        let resolved_cal = super::spec::normalize_path(cal_path);
        source_roots.insert(
            "cal_src".to_string(),
            resolved_cal.to_string_lossy().into_owned(),
        );
        Arc::new(load_bound_calendar_from_path(cal_path, "cal_src")?)
    } else if let Some(ref cal_dates) = opts.calendar_dates {
        let filtered: Vec<NaiveDate> = match opts.cutoff {
            Some(c) => cal_dates.iter().copied().filter(|&d| d <= c).collect(),
            None => cal_dates.clone(),
        };
        Arc::new(build_bound_calendar_from_dates(
            "cal_src",
            &filtered,
            &opts.market,
        )?)
    } else {
        let (days, valid) = table
            .column(&physical_date_col)
            .ok_or_else(|| DataError::Contract {
                detail: format!("date column {physical_date_col:?} not found in table"),
            })?
            .to_date32();
        let mut uniq_dates: Vec<NaiveDate> = days
            .iter()
            .zip(valid.iter())
            .filter_map(|(&d, &m)| (m != 0).then(|| epoch_days_to_naive_date(d)).flatten())
            .collect();
        uniq_dates.sort_unstable();
        uniq_dates.dedup();
        if uniq_dates.is_empty() {
            return Err(DataError::Contract {
                detail: "cannot infer trading calendar dates; pass calendar_source=".into(),
            });
        }
        Arc::new(build_bound_calendar_from_dates(
            "cal_src",
            &uniq_dates,
            &opts.market,
        )?)
    };

    // 4) Register custom fields & derive DatasetContract via canonical DatasetRegistry
    let mut registry = DatasetRegistry::new();
    if let Some(ref custom_list) = opts.custom_fields {
        for field in custom_list {
            let trimmed = field.trim();
            if trimmed.is_empty() {
                continue;
            }
            registry.register_custom_field(
                "1d",
                trimmed,
                FieldSpec {
                    name: FieldName::new(trimmed),
                    dtype: FieldDType::Ratio,
                    unit: "1".to_string(),
                    range: None,
                },
            );
        }
    }
    if opts.allow_custom_fields {
        for target in rename_map.values() {
            registry.register_custom_field(
                "1d",
                target,
                FieldSpec {
                    name: FieldName::new(target),
                    dtype: FieldDType::Ratio,
                    unit: "1".to_string(),
                    range: None,
                },
            );
        }
    }
    let catalog = registry.catalog().clone();
    let contract = derive_dataset_contract(
        &catalog,
        "1d",
        rename_map.values().map(String::as_str),
        std::iter::empty(),
        std::iter::empty(),
    )?;

    let content_fp = fingerprint_data_table(&table);
    let src_name = format!("mem_src_{content_fp}");
    let ds_name = "pq_ds".to_string();
    let source_id = SourceId(1);

    let descriptor = DatasetDescriptor {
        name: ds_name.clone(),
        market: opts.market.clone(),
        asset_class: AssetClass::Equity,
        contract: contract.clone(),
        caliber: CaliberDecl { entries: vec![] },
        disclosure: DisclosureDecl {
            ready_by: "18:00".to_string(),
            pit_rule: PitRule::EarliestKnowable,
        },
        frequency: Frequency::D1,
        source: source_id,
        storage: StorageHandle::new(1),
    };
    let ds_handle = registry.register(descriptor)?;

    // 5) Assemble schema_map matching SourceDecl.rename
    let synthetic_src_decl = SourceDecl {
        name: src_name.clone(),
        kind: SourceKind::Parquet,
        transport: Capability::FileScan,
        params: std::collections::HashMap::new(),
        rename: rename_map.clone(),
        derive: Vec::new(),
    };
    let schema_map = assemble_schema_map(&synthetic_src_decl, &[&contract]);

    // 6) Build Feed + Archive + InMemoryTableSource
    let store = Store::with_fingerprint_enabled(true);
    let archive = Archive::new(&store);
    let mut feed = Feed::new(&registry, &Gateway::new())
        .with_archive(archive)
        .with_supply_scope(sym_list.clone());
    let mem_src = InMemoryTableSource::new(
        source_id,
        Arc::clone(&table),
        schema_map.clone(),
        physical_date_col.clone(),
        physical_symbol_col.clone(),
    )?;
    let actual_id = feed.register_source(Box::new(mem_src))?;
    if actual_id != source_id {
        return Err(DataError::Internal {
            reason: format!("in-memory source id drift: expected {source_id:?}, got {actual_id:?}"),
        });
    }
    let archive = feed.archive_arc().ok_or_else(|| DataError::Internal {
        reason: "in-memory feed missing attached archive".to_string(),
    })?;

    // 7) Routes, market_inputs, instruments, symbol_ids
    let mut routes = BTreeMap::new();
    routes.insert("1d".to_string(), ds_name.clone());

    let mut market_inputs = Vec::new();
    if rename_map.values().any(|v| v == "close") {
        if opts.market != "CN" {
            return Err(DataError::Contract {
                detail: format!(
                    "market input market must be \"CN\"; {:?} is not an alias",
                    opts.market
                ),
            });
        }
        market_inputs.push(MarketInputBinding::new(
            opts.market.clone(),
            Frequency::D1,
            ds_name.clone(),
        ));
    }

    let instruments: Vec<InstrumentSymbol> = sym_list
        .iter()
        .map(|s| InstrumentSymbol {
            symbol: s.clone(),
            asset_class: AssetClass::Equity,
        })
        .collect();
    let symbol_ids: BTreeMap<u64, String> = instruments
        .iter()
        .map(|s| (stable_instrument_id(&s.symbol).as_u64(), s.symbol.clone()))
        .collect();

    let mut source_schema_maps = BTreeMap::new();
    source_schema_maps.insert(src_name.clone(), schema_map);
    let mut source_derive = BTreeMap::new();
    source_derive.insert(src_name.clone(), Vec::new());
    let mut source_layouts = BTreeMap::new();
    source_layouts.insert(src_name.clone(), Some("1d_panel".to_string()));
    let mut dataset_sources = BTreeMap::new();
    dataset_sources.insert(ds_name.clone(), src_name.clone());

    let env = AssembledDataEnv::new_in_memory(crate::storage::config::InMemoryDataEnvInit {
        scope: opts.scope.clone(),
        registry,
        feed,
        archive,
        bound_calendar: Some(bound_calendar),
        routes,
        market_inputs,
        instruments,
        symbol_ids,
        sources: vec![(src_name, actual_id)],
        source_roots,
        source_schema_maps,
        source_derive,
        source_layouts,
        datasets: vec![(ds_name, ds_handle)],
        dataset_sources,
    });

    let meta = InMemoryEnvMeta {
        physical_date_col,
        physical_symbol_col,
        rename_map,
        symbols: sym_list,
        content_fingerprint: content_fp,
    };

    Ok((env, meta))
}

// ---------------------------------------------------------------------------
// Pure-Rust Sidecar Left Join (replaces `_left_join_sidecar_df` in lab.py)
// ---------------------------------------------------------------------------

/// Left-join a `sidecar` `DataTable` onto `base` by `on` key columns, with flexible
/// symbol/date column auto-resolution, date dtype normalization, optional `fields`
/// projection, and optional `aliases` renaming.
///
/// Returns `(joined_table, attached_col_names)`.
pub fn left_join_sidecar_table(
    base: &DataTable,
    sidecar: &DataTable,
    on: &[String],
    fields: Option<&[String]>,
    aliases: Option<&BTreeMap<String, String>>,
) -> Result<(DataTable, Vec<String>), DataError> {
    if on.is_empty() {
        return Err(DataError::Contract {
            detail: "on= must specify at least one join key column".into(),
        });
    }

    let base_names = base.column_names();
    let side_names = sidecar.column_names();
    let base_set: HashSet<&str> = base_names.iter().map(String::as_str).collect();
    let side_set: HashSet<&str> = side_names.iter().map(String::as_str).collect();

    let mut left_keys: Vec<String> = Vec::with_capacity(on.len());
    let mut right_keys: Vec<String> = Vec::with_capacity(on.len());

    for raw_k in on {
        let mut lk = raw_k.as_str();
        if !base_set.contains(lk) {
            if matches!(lk, "ts_code" | "symbol" | "code") {
                if let Some(&alt) = ["ts_code", "symbol", "code"]
                    .iter()
                    .find(|&&c| base_set.contains(c))
                {
                    lk = alt;
                }
            } else if matches!(lk, "trade_date" | "date")
                && let Some(&alt) = ["trade_date", "date"]
                    .iter()
                    .find(|&&c| base_set.contains(c))
            {
                lk = alt;
            }
        }
        let mut rk = raw_k.as_str();
        if !side_set.contains(rk) {
            if matches!(rk, "ts_code" | "symbol" | "code") {
                if let Some(&alt) = ["ts_code", "symbol", "code"]
                    .iter()
                    .find(|&&c| side_set.contains(c))
                {
                    rk = alt;
                }
            } else if matches!(rk, "trade_date" | "date")
                && let Some(&alt) = ["trade_date", "date"]
                    .iter()
                    .find(|&&c| side_set.contains(c))
            {
                rk = alt;
            }
        }
        if !base_set.contains(lk) {
            let mut sorted: Vec<&str> = base_set.iter().copied().collect();
            sorted.sort_unstable();
            return Err(DataError::Contract {
                detail: format!("join key {raw_k:?} not found in base panel columns {sorted:?}"),
            });
        }
        if !side_set.contains(rk) {
            let mut sorted: Vec<&str> = side_set.iter().copied().collect();
            sorted.sort_unstable();
            return Err(DataError::Contract {
                detail: format!("join key {raw_k:?} not found in sidecar columns {sorted:?}"),
            });
        }
        left_keys.push(lk.to_string());
        right_keys.push(rk.to_string());
    }

    // Select requested fields on sidecar
    let mut side_sub = if let Some(req_fields) = fields {
        let missing: Vec<&String> = req_fields
            .iter()
            .filter(|f| !side_set.contains(f.as_str()))
            .collect();
        if !missing.is_empty() {
            let mut sorted: Vec<&str> = side_set.iter().copied().collect();
            sorted.sort_unstable();
            return Err(DataError::Contract {
                detail: format!("requested sidecar field(s) {missing:?} not in {sorted:?}"),
            });
        }
        let mut keep: Vec<String> = Vec::new();
        for k in &right_keys {
            if !keep.contains(k) {
                keep.push(k.clone());
            }
        }
        for f in req_fields {
            if !keep.contains(f) {
                keep.push(f.clone());
            }
        }
        sidecar.select(&keep)?
    } else {
        sidecar.clone()
    };

    // Apply aliases on sidecar
    if let Some(amap) = aliases {
        let mut ren_pairs: Vec<(String, String)> = Vec::new();
        for (old, new) in amap {
            if side_sub.has_column(old) {
                ren_pairs.push((old.clone(), new.clone()));
            }
        }
        for (old, new) in &ren_pairs {
            side_sub.rename_column(old, new.clone());
        }
        for rk in &mut right_keys {
            if let Some((_, new)) = ren_pairs.iter().find(|(old, _)| old == rk) {
                *rk = new.clone();
            }
        }
    }

    let right_key_set: HashSet<&str> = right_keys.iter().map(String::as_str).collect();
    let attached_cols: Vec<String> = side_sub
        .column_names()
        .into_iter()
        .filter(|c| !right_key_set.contains(c.as_str()))
        .collect();

    // Normalize join keys on both sides
    enum NormKey {
        Date(Vec<i32>, Vec<u8>),
        Str(arrow::array::StringArray),
    }

    let mut left_norm: Vec<NormKey> = Vec::with_capacity(left_keys.len());
    let mut right_norm: Vec<NormKey> = Vec::with_capacity(right_keys.len());
    for (lk, rk) in left_keys.iter().zip(right_keys.iter()) {
        let lc = base.column(lk).ok_or_else(|| DataError::Contract {
            detail: format!("left join key column {lk:?} not found in base table"),
        })?;
        let rc = side_sub.column(rk).ok_or_else(|| DataError::Contract {
            detail: format!("right join key column {rk:?} not found in side table"),
        })?;
        let is_date_key = matches!(lk.as_str(), "trade_date" | "date")
            || lc.kind() == ColumnKind::Date32
            || rc.kind() == ColumnKind::Date32;
        if is_date_key {
            let (ld, lv) = lc.to_date32();
            let (rd, rv) = rc.to_date32();
            left_norm.push(NormKey::Date(ld, lv));
            right_norm.push(NormKey::Date(rd, rv));
        } else {
            left_norm.push(NormKey::Str(lc.to_str_array()));
            right_norm.push(NormKey::Str(rc.to_str_array()));
        }
    }

    #[derive(Hash, PartialEq, Eq)]
    enum KeyAtom {
        Date(i32),
        Str(String),
    }

    let build_row_key = |norms: &[NormKey], r: usize| -> Option<Vec<KeyAtom>> {
        let mut key = Vec::with_capacity(norms.len());
        for nk in norms {
            match nk {
                NormKey::Date(d, v) => {
                    if v[r] == 0 {
                        return None;
                    }
                    key.push(KeyAtom::Date(d[r]));
                }
                NormKey::Str(arr) => {
                    if arr.is_null(r) {
                        return None;
                    }
                    key.push(KeyAtom::Str(arr.value(r).to_string()));
                }
            }
        }
        Some(key)
    };

    // Index right table rows by normalized key
    let mut right_index: AHashMap<Vec<KeyAtom>, Vec<usize>> =
        AHashMap::with_capacity(side_sub.num_rows());
    for r in 0..side_sub.num_rows() {
        if let Some(key) = build_row_key(&right_norm, r) {
            right_index.entry(key).or_default().push(r);
        }
    }

    let mut left_take: Vec<usize> = Vec::with_capacity(base.num_rows());
    let mut right_take: Vec<Option<usize>> = Vec::with_capacity(base.num_rows());
    let mut all_1to1 = true;

    for l in 0..base.num_rows() {
        if let Some(key) = build_row_key(&left_norm, l)
            && let Some(matches) = right_index.get(&key)
        {
            if matches.len() > 1 {
                all_1to1 = false;
            }
            for &r in matches {
                left_take.push(l);
                right_take.push(Some(r));
            }
        } else {
            left_take.push(l);
            right_take.push(None);
        }
    }

    let left_key_set: HashSet<&str> = left_keys.iter().map(String::as_str).collect();
    let attached_set: HashSet<&str> = attached_cols.iter().map(String::as_str).collect();

    let mut out_cols: Vec<(String, ColumnData)> =
        Vec::with_capacity(base.num_cols() + attached_cols.len());
    for (name, col) in base.columns() {
        if attached_set.contains(name.as_str()) && !left_key_set.contains(name.as_str()) {
            continue;
        }
        let out_col = if all_1to1 {
            col.clone()
        } else {
            col.take(&left_take)
        };
        out_cols.push((name.clone(), out_col));
    }

    for col_name in &attached_cols {
        if left_key_set.contains(col_name.as_str()) {
            continue;
        }
        let rc = side_sub
            .column(col_name)
            .ok_or_else(|| DataError::Contract {
                detail: format!("attached column {col_name:?} not found in side table"),
            })?;
        out_cols.push((col_name.clone(), rc.take_opt(&right_take)));
    }

    let joined = DataTable::try_new(out_cols)?;
    Ok((joined, attached_cols))
}
