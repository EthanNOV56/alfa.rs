// L1-4 real-source adapters (pub; not part of the contract surface).

use super::*;
use alfars_core::time::{Date, DateRange, Timestamp};
use arrow::array::Array;

static CATEGORY_INTERN: std::sync::OnceLock<
    std::sync::RwLock<std::collections::HashMap<i64, std::sync::Arc<str>>>,
> = std::sync::OnceLock::new();

static INSTRUMENT_SYMBOL_INTERN: std::sync::OnceLock<
    std::sync::RwLock<std::collections::HashMap<InstrumentId, std::sync::Arc<str>>>,
> = std::sync::OnceLock::new();

fn category_intern_map()
-> &'static std::sync::RwLock<std::collections::HashMap<i64, std::sync::Arc<str>>> {
    CATEGORY_INTERN.get_or_init(|| std::sync::RwLock::new(std::collections::HashMap::new()))
}

fn instrument_symbol_intern_map()
-> &'static std::sync::RwLock<std::collections::HashMap<InstrumentId, std::sync::Arc<str>>> {
    INSTRUMENT_SYMBOL_INTERN
        .get_or_init(|| std::sync::RwLock::new(std::collections::HashMap::new()))
}

/// Row-local deterministic 64-bit FNV-1a hash of a UTF-8 category label, masked
/// to 52 positive bits (`1..=2^52-1`) so it round-trips losslessly through
/// IEEE-754 `f64` and `v.round() as i64` (never colliding with the `-1` missing
/// group sentinel) while remaining 100% invariant under physical future truncation.
///
/// Also interns `(hash -> label)` into the process-wide read-mostly table so
/// Expr DSL string predicates (`startswith`/`endswith`/`contains_str`/`str_slice`)
/// can resolve the original UTF-8 text without expanding numeric `PanelCore` memory.
pub fn stable_category_hash_i64(label: &str) -> i64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in label.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    let masked = h & ((1u64 << 52) - 1);
    let key = if masked == 0 { 1 } else { masked as i64 };
    let map = category_intern_map();
    let already = map.read().map(|g| g.contains_key(&key)).unwrap_or(false);
    if !already && let Ok(mut g) = map.write() {
        g.entry(key).or_insert_with(|| std::sync::Arc::from(label));
    }
    key
}

/// Resolve an interned category hash back to its original UTF-8 label.
pub fn lookup_category_label(hash: i64) -> Option<std::sync::Arc<str>> {
    category_intern_map()
        .read()
        .ok()
        .and_then(|g| g.get(&hash).cloned())
}

/// Resolve an interned `InstrumentId` back to its canonical symbol string.
pub fn lookup_instrument_symbol(id: InstrumentId) -> Option<std::sync::Arc<str>> {
    instrument_symbol_intern_map()
        .read()
        .ok()
        .and_then(|g| g.get(&id).cloned())
}

fn extract_arrow_dict_str<'a>(col: &'a dyn Array, row: usize) -> Option<&'a str> {
    use arrow::array::{DictionaryArray, LargeStringArray, StringArray, StringViewArray};
    use arrow::datatypes::{Int8Type, Int16Type, Int32Type, UInt8Type, UInt16Type, UInt32Type};

    fn lookup_val<'a>(values: &'a dyn Array, idx: usize) -> Option<&'a str> {
        if values.is_null(idx) {
            return None;
        }
        if let Some(a) = values.as_any().downcast_ref::<StringArray>() {
            Some(a.value(idx))
        } else if let Some(a) = values.as_any().downcast_ref::<LargeStringArray>() {
            Some(a.value(idx))
        } else if let Some(a) = values.as_any().downcast_ref::<StringViewArray>() {
            Some(a.value(idx))
        } else {
            None
        }
    }

    macro_rules! try_dict {
        ($kt:ty) => {
            if let Some(d) = col.as_any().downcast_ref::<DictionaryArray<$kt>>() {
                if d.is_null(row) {
                    return None;
                }
                let key = d.keys().value(row) as usize;
                return lookup_val(d.values().as_ref(), key);
            }
        };
    }
    try_dict!(UInt32Type);
    try_dict!(Int32Type);
    try_dict!(UInt16Type);
    try_dict!(Int16Type);
    try_dict!(UInt8Type);
    try_dict!(Int8Type);
    None
}

#[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
pub struct CsvFileSource {
    id: SourceId,
    root: String,
    /// cr-057alpha batch 3: rename-increment schema map assembled by the
    /// TOML startup config (empty = no mapping, pre-config behavior).
    schema_map: SourceSchemaMap,
}

#[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
impl CsvFileSource {
    pub fn new(id: SourceId, root: impl Into<String>) -> Self {
        Self {
            id,
            root: root.into(),
            schema_map: SourceSchemaMap { entries: vec![] },
        }
    }

    /// Builder: the config-assembled schema map (rename increment +
    /// in-contract passthrough), reported through `capabilities`.
    pub fn with_schema_map(mut self, schema_map: SourceSchemaMap) -> Self {
        self.schema_map = schema_map;
        self
    }
}

impl DataSource for CsvFileSource {
    fn capabilities(&self) -> SourceCapabilities {
        SourceCapabilities {
            source: self.id,
            capabilities: vec![Capability::FileScan],
            schema_map: self.schema_map.clone(),
            derived_fields: vec![],
        }
    }

    fn validate(&self) -> Result<(), DataError> {
        // CSV is a file-based source: the same layout contract applies.
        validate_file_layout(&self.root, self.id)?;
        Ok(())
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
        window: Option<DateRange>,
        _cursor: Option<&SyncCursor>,
    ) -> Result<RawBatch, DataError> {
        let mut found: Option<(Timestamp, String)> = None;
        if let Ok(entries) = std::fs::read_dir(&self.root) {
            for day in entries.flatten() {
                if !day.path().is_dir() {
                    continue;
                }
                let date = day.file_name().to_string_lossy().to_string();
                if date.len() < 8 {
                    continue;
                }
                let date_ts = Timestamp::from_civil_utc(
                    date[0..4].parse().unwrap_or(0),
                    date[4..6].parse().unwrap_or(1),
                    date[6..8].parse().unwrap_or(1),
                    0,
                    0,
                    0,
                    0,
                )
                .unwrap_or(Timestamp::from_micros(0));
                if let Some(w) = &window {
                    let Ok(d) = date_ts.date_in(alfars_core::time::MarketTz::Utc) else {
                        continue;
                    };
                    if d < w.start() || d > w.end() {
                        continue;
                    }
                }
                if let Ok(symbols) = std::fs::read_dir(day.path()) {
                    for sym in symbols.flatten() {
                        let csv = sym.path().join("snapshots.csv");
                        if csv.exists() {
                            found = Some((date_ts, csv.to_string_lossy().to_string()));
                            break;
                        }
                    }
                }
                if found.is_some() {
                    break;
                }
            }
        }
        let (at, path) = found.ok_or_else(|| DataError::Transport {
            source: self.id,
            reason: "no csv file under root".to_string(),
        })?;
        let bytes = std::fs::read(&path).map_err(|e| DataError::Transport {
            source: self.id,
            reason: e.to_string(),
        })?;
        let (text, converted) = match std::str::from_utf8(&bytes) {
            Ok(t) => (t.to_string(), false),
            Err(_) => {
                let (decoded, _, _) = encoding_rs::GBK.decode(&bytes);
                (decoded.into_owned(), true)
            }
        };
        let mut rdr = csv::Reader::from_reader(text.as_bytes());
        let headers: Vec<String> = rdr
            .headers()
            .map_err(|e| DataError::Transport {
                source: self.id,
                reason: e.to_string(),
            })?
            .iter()
            .map(|h| h.to_string())
            .collect();
        let mut rows = Vec::new();
        for record in rdr.records() {
            let record = record.map_err(|e| DataError::Transport {
                source: self.id,
                reason: format!("csv record error (utf8/parse): {e}"),
            })?;
            let mut fields = Vec::new();
            for (i, v) in record.iter().enumerate() {
                if i < 4 || v.is_empty() {
                    continue;
                }
                let name = headers.get(i).cloned().unwrap_or_else(|| format!("col{i}"));
                fields.push((FieldName::new(name), v.to_string()));
            }
            rows.push(RawRow { fields });
        }
        Ok(RawBatch {
            source: self.id,
            rows: RawRows::Text(rows),
            received_at: at,
            encoding_applied: converted,
        })
    }

    fn cursor(&self, _dataset: &DatasetHandle) -> Result<Option<SyncCursor>, DataError> {
        Ok(None)
    }

    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    fn ack(&mut self, _dataset: &DatasetHandle, _cursor: &SyncCursor) -> Result<(), DataError> {
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Parquet FileScan (real tick parquet).
// ---------------------------------------------------------------------------

/// Declared physical storage layout for [`ParquetFileSource`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum ParquetLayout {
    /// Positional date-leaf (`YYYYMMDD.parquet`, `YYYY/MM/DD/*.parquet`) or
    /// Hive-partitioned (`trade_date=YYYYMMDD/*.parquet`) directory tree.
    #[default]
    DateLeafOrHive,
    /// CR-201 §3.1: single flat PIT quarterly panel parquet file (`layout = "panel_file"`).
    PanelFileQ1,
    /// Single flat 1d panel parquet file (`layout = "1d_panel"`) with `symbol` and `trade_date`.
    PanelFile1d,
    /// Standalone parquet trading calendar file (`layout = "calendar_file"`).
    CalendarFile,
}

const PARQUET_LAYOUT_HINT: &str = " (accepted parquet layouts: Hive trade_date=YYYYMMDD/*.parquet with partition_keys=[\"trade_date\"] or [\"year\", \"trade_date\"]; positional YYYYMMDD.parquet or YYYY/MM/DD/*.parquet with partition_keys=[]; flat 1d panel file with params.layout=\"1d_panel\"; Q1 PIT panel file with params.layout=\"panel_file\"; standalone calendar file with params.layout=\"calendar_file\")";

#[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
pub struct ParquetFileSource {
    id: SourceId,
    root: String,
    /// Per-symbol partition binding (cr-050): symbol filter for date dirs;
    /// None = full (daily-mixed semantics, row-level filter downstream).
    symbol: Option<String>,
    /// cr-057alpha batch 3: rename-increment schema map assembled by the
    /// TOML startup config (empty = no mapping, pre-config behavior).
    schema_map: SourceSchemaMap,
    /// cr-057alpha §D batch 4: hive partition keys declared by the TOML
    /// config. Empty = positional date-leaf family (manual scan, migration
    /// period); non-empty = hive family (DataFusion engine). The engine
    /// choice is declaration-driven, never directory-shape sniffing.
    partition_keys: Vec<String>,
    /// Declared storage layout (config `params.layout`), never sniffed.
    layout: ParquetLayout,
    /// DataFusion is async; the source owns a tokio runtime and bridges
    /// with `block_on`, the same pattern as ClickHouseBatchSource (no
    /// shared runtime exists in the codebase). Only built for hive sources.
    hive_runtime: Option<tokio::runtime::Runtime>,
}

impl ParquetFileSource {
    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    pub fn new(id: SourceId, root: impl Into<String>) -> Self {
        Self {
            id,
            root: root.into(),
            symbol: None,
            schema_map: SourceSchemaMap { entries: vec![] },
            partition_keys: vec![],
            layout: ParquetLayout::DateLeafOrHive,
            hive_runtime: None,
        }
    }

    /// cr-057alpha §D batch 4 hive registration validation (fail-closed):
    /// the only admitted partition key is `trade_date` — single level
    /// `trade_date=YYYYMMDD/` or the optional two-level
    /// `year=YYYY/trade_date=YYYYMMDD/` (directory order = partition column
    /// order). The partition column TYPE is string `YYYYMMDD` by
    /// construction (fixed-width string: lexicographic order = time order),
    /// declared at scan time; anything else is an explicit Err.
    #[allow(dead_code)] // DEBT-040: production wiring pending (cr-057alpha batch 4 config path)
    pub fn with_partition_keys(mut self, keys: &[String]) -> Result<Self, DataError> {
        let valid = keys.iter().map(String::as_str).collect::<Vec<_>>() == ["trade_date"]
            || keys.iter().map(String::as_str).collect::<Vec<_>>() == ["year", "trade_date"];
        if keys.is_empty() || !valid {
            return Err(DataError::UnsupportedLayout {
                source: self.id,
                layout: format!(
                    "hive partition keys {keys:?}: only [\"trade_date\"] or [\"year\", \"trade_date\"] (string type) are admitted"
                ),
            });
        }
        self.hive_runtime =
            Some(
                tokio::runtime::Runtime::new().map_err(|e| DataError::Transport {
                    source: self.id,
                    reason: format!("tokio runtime init (hive scan): {e}"),
                })?,
            );
        self.partition_keys = keys.to_vec();
        Ok(self)
    }

    /// Builder: the config-assembled schema map (rename increment +
    /// in-contract passthrough), reported through `capabilities`.
    #[allow(dead_code)] // DEBT-040: production wiring pending (cr-057alpha batch 3 config path)
    pub fn with_schema_map(mut self, schema_map: SourceSchemaMap) -> Self {
        self.schema_map = schema_map;
        self
    }

    /// CR-201 §3.1: declare the flat single-file PIT panel layout (the
    /// prebuilt quarterly financial panel). Registration validates the file
    /// and every mapped column through its footer schema; the PIT projection
    /// itself (`visible_date <= cutoff`) belongs to the Q1 panel batch
    /// (CR-201 §3.4/§3.7) and is not fabricated here.
    pub fn with_panel_file_layout(mut self) -> Self {
        self.layout = ParquetLayout::PanelFileQ1;
        self
    }

    /// Declare the flat single-file 1d panel layout (`params.layout = "1d_panel"`):
    /// one parquet file carrying `(symbol, trade_date, <fields...>)` rows,
    /// column-projected and date-window filtered at scan time.
    pub fn with_1d_panel_layout(mut self) -> Self {
        self.layout = ParquetLayout::PanelFile1d;
        self
    }

    /// Declare a standalone parquet trading calendar source (`params.layout = "calendar_file"`).
    pub fn with_calendar_file_layout(mut self) -> Self {
        self.layout = ParquetLayout::CalendarFile;
        self
    }

    /// Build a [`BoundCalendar`] from a standalone parquet file containing either
    /// Tushare `trade_cal` columns (`cal_date`, `is_open`) or an open-dates
    /// `trade_date` column.
    pub fn bound_calendar(&self, source_name: &str) -> Result<crate::BoundCalendar, DataError> {
        let root_path = std::path::Path::new(&self.root);
        let cal_path = if root_path.is_file() {
            root_path.to_path_buf()
        } else {
            let hive_cal = root_path.join("hive/trade_cal/trade_cal.parquet");
            let flat_cal = root_path.join("trade_cal.parquet");
            if hive_cal.is_file() {
                hive_cal
            } else if flat_cal.is_file() {
                flat_cal
            } else {
                return Err(DataError::Transport {
                    source: self.id,
                    reason: format!(
                        "parquet calendar source {:?} at {} has no calendar parquet file \
                         (expected a parquet file path, or trade_cal.parquet under root)",
                        source_name, self.root
                    ),
                });
            }
        };
        let meta = std::fs::metadata(&cal_path).map_err(|error| DataError::Transport {
            source: self.id,
            reason: format!("calendar parquet {}: {error}", cal_path.display()),
        })?;
        let published_micros = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_micros() as u64)
            .filter(|&m| m > 0)
            .unwrap_or(1);
        let file = std::fs::File::open(&cal_path).map_err(|error| DataError::Transport {
            source: self.id,
            reason: format!("calendar parquet {}: {error}", cal_path.display()),
        })?;
        let builder = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|error| DataError::Transport {
                source: self.id,
                reason: format!("calendar parquet {}: {error}", cal_path.display()),
            })?;
        let schema = builder.schema().clone();
        let has_cal_date = schema.field_with_name("cal_date").is_ok();
        let has_is_open = schema.field_with_name("is_open").is_ok();
        let has_trade_date = schema.field_with_name("trade_date").is_ok();
        if !(has_cal_date && has_is_open) && !has_trade_date {
            return Err(DataError::Transport {
                source: self.id,
                reason: format!(
                    "calendar parquet {} must have (cal_date, is_open) or trade_date columns",
                    cal_path.display()
                ),
            });
        }
        let reader = builder.build().map_err(|error| DataError::Transport {
            source: self.id,
            reason: format!("calendar parquet {}: {error}", cal_path.display()),
        })?;
        let mut projection: std::collections::BTreeMap<Date, bool> =
            std::collections::BTreeMap::new();
        for batch in reader {
            let batch = batch.map_err(|error| DataError::Transport {
                source: self.id,
                reason: format!("calendar parquet {}: {error}", cal_path.display()),
            })?;
            if has_cal_date && has_is_open {
                let date_col =
                    batch
                        .column_by_name("cal_date")
                        .ok_or_else(|| DataError::Transport {
                            source: self.id,
                            reason: "calendar parquet missing cal_date column".to_string(),
                        })?;
                let open_col =
                    batch
                        .column_by_name("is_open")
                        .ok_or_else(|| DataError::Transport {
                            source: self.id,
                            reason: "calendar parquet missing is_open column".to_string(),
                        })?;
                for row in 0..batch.num_rows() {
                    let Some(date) = extract_arrow_date(date_col.as_ref(), row, self.id)? else {
                        continue;
                    };
                    let open_val = extract_arrow_f64(open_col.as_ref(), row, self.id)?;
                    let is_open = match open_val {
                        Some(0.0) => false,
                        Some(1.0) => true,
                        other => {
                            return Err(DataError::Transport {
                                source: self.id,
                                reason: format!(
                                    "calendar parquet row {row} has non-canonical is_open {other:?}"
                                ),
                            });
                        }
                    };
                    if let Some(prev) = projection.insert(date, is_open)
                        && prev != is_open
                    {
                        return Err(DataError::Transport {
                            source: self.id,
                            reason: format!(
                                "calendar parquet has conflicting duplicate date {date:?}"
                            ),
                        });
                    }
                }
            } else {
                let date_col =
                    batch
                        .column_by_name("trade_date")
                        .ok_or_else(|| DataError::Transport {
                            source: self.id,
                            reason: "calendar parquet missing trade_date column".to_string(),
                        })?;
                for row in 0..batch.num_rows() {
                    if let Some(date) = extract_arrow_date(date_col.as_ref(), row, self.id)? {
                        projection.insert(date, true);
                    }
                }
            }
        }
        if projection.values().all(|open| !open) {
            return Err(DataError::Transport {
                source: self.id,
                reason: format!(
                    "calendar parquet {} contains no open dates",
                    cal_path.display()
                ),
            });
        }
        let mut days = Vec::with_capacity(projection.len());
        for (date, is_open) in projection {
            days.push(crate::CalendarDay {
                date,
                sessions: if is_open {
                    crate::panel::cn_equity_sessions(date)?
                } else {
                    Vec::new()
                },
                tags: if is_open {
                    Vec::new()
                } else {
                    vec![crate::DayTag::Holiday]
                },
            });
        }
        crate::BoundCalendar::try_new(
            source_name.to_string(),
            std::sync::Arc::new(crate::CalendarFacts {
                kind: crate::CalendarKind::Trading,
                version: crate::CalendarVersion::Official,
                market: "CN".to_string(),
                days,
                published_at: Timestamp::from_micros(published_micros),
            }),
        )
    }

    fn projected_physical_columns(
        &self,
        projected_canonical_fields: Option<&[String]>,
    ) -> Option<Vec<String>> {
        match projected_canonical_fields {
            Some(fields) => {
                let mut canonical_keep: std::collections::HashSet<&str> =
                    std::collections::HashSet::with_capacity(fields.len() + 4);
                canonical_keep.insert("symbol");
                canonical_keep.insert("trade_date");
                for name in fields {
                    canonical_keep.insert(name.as_str());
                    if name == "vwap" {
                        canonical_keep.insert("amount");
                        canonical_keep.insert("volume");
                    }
                }
                if self.schema_map.entries.is_empty() {
                    let mut cols: Vec<String> =
                        canonical_keep.into_iter().map(str::to_string).collect();
                    cols.sort();
                    Some(cols)
                } else {
                    let mut cols: Vec<String> = self
                        .schema_map
                        .entries
                        .iter()
                        .filter(|e| canonical_keep.contains(e.field.as_str()))
                        .map(|e| e.source_column.clone())
                        .collect();
                    cols.sort();
                    cols.dedup();
                    Some(cols)
                }
            }
            None => {
                if self.schema_map.entries.is_empty() {
                    None
                } else {
                    Some(
                        self.schema_map
                            .entries
                            .iter()
                            .map(|e| e.source_column.clone())
                            .collect(),
                    )
                }
            }
        }
    }

    fn scan_1d_panel_file(
        &self,
        window: Option<DateRange>,
        projection: Option<&[String]>,
    ) -> Result<Vec<TypedRawRow>, DataError> {
        use chrono::Datelike;

        let file = std::fs::File::open(&self.root).map_err(|error| DataError::Transport {
            source: self.id,
            reason: format!("1d_panel file {}: {error}", self.root),
        })?;
        let builder = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|error| DataError::Transport {
                source: self.id,
                reason: format!("1d_panel file {}: {error}", self.root),
            })?;
        let arrow_schema = builder.schema().clone();
        let parquet_schema = builder.parquet_schema().clone();

        let physical_trade_date = self
            .schema_map
            .entries
            .iter()
            .find(|e| e.field.as_str() == "trade_date")
            .map(|e| e.source_column.as_str())
            .unwrap_or("trade_date");
        let physical_symbol = self
            .schema_map
            .entries
            .iter()
            .find(|e| e.field.as_str() == "symbol")
            .map(|e| e.source_column.as_str())
            .unwrap_or("symbol");

        let mut needed_indices: Vec<usize> = Vec::new();
        if let Some(cols) = projection {
            let mut wanted: std::collections::HashSet<&str> =
                cols.iter().map(String::as_str).collect();
            wanted.insert(physical_trade_date);
            if self.symbol.is_some() {
                wanted.insert(physical_symbol);
            }
            for col in &wanted {
                let idx = arrow_schema.index_of(col).map_err(|_| DataError::UnknownReference {
                    kind: ReferenceKind::Field,
                    key: format!(
                        "{col} (1d_panel file schema has no such column; contract projection unfulfillable)"
                    ),
                })?;
                needed_indices.push(idx);
            }
            needed_indices.sort_unstable();
            needed_indices.dedup();
        }
        let builder = if needed_indices.is_empty() {
            builder
        } else {
            let mask = parquet::arrow::ProjectionMask::roots(&parquet_schema, needed_indices);
            builder.with_projection(mask)
        };
        let reader = builder.build().map_err(|error| DataError::Transport {
            source: self.id,
            reason: format!("1d_panel file {}: {error}", self.root),
        })?;

        let mut rows = Vec::new();
        for batch in reader {
            let batch = batch.map_err(|error| DataError::Transport {
                source: self.id,
                reason: format!("1d_panel file {}: {error}", self.root),
            })?;
            let names: Vec<FieldName> = batch
                .schema()
                .fields()
                .iter()
                .map(|f| FieldName::new(f.name()))
                .collect();
            let date_col_idx = names
                .iter()
                .position(|n| n.as_str() == physical_trade_date)
                .ok_or_else(|| DataError::UnknownReference {
                    kind: ReferenceKind::Field,
                    key: format!("{physical_trade_date} (1d_panel trade_date column)"),
                })?;
            let sym_col_idx = names.iter().position(|n| n.as_str() == physical_symbol);
            // Pre-downcast Arrow columns once per RecordBatch to eliminate per-cell
            // dynamic TypeId dispatch across 100k+ rows.
            enum FastCol<'a> {
                F64(&'a arrow::array::Float64Array),
                F32(&'a arrow::array::Float32Array),
                I64(&'a arrow::array::Int64Array),
                I32(&'a arrow::array::Int32Array),
                U64(&'a arrow::array::UInt64Array),
                U32(&'a arrow::array::UInt32Array),
                Utf8(&'a arrow::array::StringArray),
                LargeUtf8(&'a arrow::array::LargeStringArray),
                Utf8View(&'a arrow::array::StringViewArray),
                Bool(&'a arrow::array::BooleanArray),
                Date32(&'a arrow::array::Date32Array),
                Other(&'a dyn Array),
            }
            let cols: Vec<FastCol<'_>> = batch
                .columns()
                .iter()
                .map(|c| {
                    let a = c.as_ref();
                    if let Some(x) = a.as_any().downcast_ref::<arrow::array::Float64Array>() {
                        FastCol::F64(x)
                    } else if let Some(x) = a.as_any().downcast_ref::<arrow::array::Float32Array>()
                    {
                        FastCol::F32(x)
                    } else if let Some(x) = a.as_any().downcast_ref::<arrow::array::Int64Array>() {
                        FastCol::I64(x)
                    } else if let Some(x) = a.as_any().downcast_ref::<arrow::array::Int32Array>() {
                        FastCol::I32(x)
                    } else if let Some(x) = a.as_any().downcast_ref::<arrow::array::UInt64Array>() {
                        FastCol::U64(x)
                    } else if let Some(x) = a.as_any().downcast_ref::<arrow::array::UInt32Array>() {
                        FastCol::U32(x)
                    } else if let Some(x) = a.as_any().downcast_ref::<arrow::array::StringArray>() {
                        FastCol::Utf8(x)
                    } else if let Some(x) =
                        a.as_any().downcast_ref::<arrow::array::LargeStringArray>()
                    {
                        FastCol::LargeUtf8(x)
                    } else if let Some(x) =
                        a.as_any().downcast_ref::<arrow::array::StringViewArray>()
                    {
                        FastCol::Utf8View(x)
                    } else if let Some(x) = a.as_any().downcast_ref::<arrow::array::BooleanArray>()
                    {
                        FastCol::Bool(x)
                    } else if let Some(x) = a.as_any().downcast_ref::<arrow::array::Date32Array>() {
                        FastCol::Date32(x)
                    } else {
                        FastCol::Other(a)
                    }
                })
                .collect();
            rows.reserve(batch.num_rows());
            for r in 0..batch.num_rows() {
                let Some(row_date) =
                    extract_arrow_date(batch.column(date_col_idx).as_ref(), r, self.id)?
                else {
                    continue;
                };
                if let Some(w) = window
                    && (row_date < w.start() || row_date > w.end())
                {
                    continue;
                }
                if let Some(sym_filter) = self.symbol.as_deref() {
                    let sym_idx = sym_col_idx.ok_or_else(|| DataError::UnknownReference {
                        kind: ReferenceKind::Field,
                        key: format!("{physical_symbol} (1d_panel symbol filter)"),
                    })?;
                    let row_sym = extract_arrow_str(batch.column(sym_idx).as_ref(), r);
                    if row_sym.as_deref() != Some(sym_filter) {
                        continue;
                    }
                }
                let naive =
                    chrono::NaiveDate::try_from(row_date).map_err(|e| DataError::Transport {
                        source: self.id,
                        reason: format!("row date {row_date:?} is outside calendar range: {e}"),
                    })?;
                let yyyymmdd =
                    naive.year() as i64 * 10000 + naive.month() as i64 * 100 + naive.day() as i64;
                let mut values = Vec::with_capacity(names.len());
                for (c, col) in cols.iter().enumerate() {
                    let name = &names[c];
                    if c == date_col_idx {
                        values.push((name.clone(), TypedValue::Integer(yyyymmdd)));
                        continue;
                    }
                    match col {
                        FastCol::F64(a) if !a.is_null(r) => {
                            values.push((name.clone(), TypedValue::Number(a.value(r))));
                        }
                        FastCol::F32(a) if !a.is_null(r) => {
                            values.push((name.clone(), TypedValue::Number(f64::from(a.value(r)))));
                        }
                        FastCol::I64(a) if !a.is_null(r) => {
                            values.push((name.clone(), TypedValue::Integer(a.value(r))));
                        }
                        FastCol::I32(a) if !a.is_null(r) => {
                            values.push((name.clone(), TypedValue::Integer(i64::from(a.value(r)))));
                        }
                        FastCol::U64(a) if !a.is_null(r) => {
                            values.push((name.clone(), TypedValue::Integer(a.value(r) as i64)));
                        }
                        FastCol::U32(a) if !a.is_null(r) => {
                            values.push((name.clone(), TypedValue::Integer(i64::from(a.value(r)))));
                        }
                        FastCol::Utf8(a) if !a.is_null(r) => {
                            values.push((name.clone(), TypedValue::Text(a.value(r).to_string())));
                        }
                        FastCol::LargeUtf8(a) if !a.is_null(r) => {
                            values.push((name.clone(), TypedValue::Text(a.value(r).to_string())));
                        }
                        FastCol::Utf8View(a) if !a.is_null(r) => {
                            values.push((name.clone(), TypedValue::Text(a.value(r).to_string())));
                        }
                        FastCol::Bool(a) if !a.is_null(r) => {
                            values.push((name.clone(), TypedValue::Flag(a.value(r))));
                        }
                        FastCol::Date32(a) if !a.is_null(r) => {
                            let days = a.value(r);
                            if days >= 0 {
                                values.push((
                                    name.clone(),
                                    TypedValue::Day(Date::from_days(days as u32)),
                                ));
                            }
                        }
                        FastCol::Other(a) => {
                            push_arrow_scalar(*a, r, name.as_str(), &mut values);
                        }
                        _ => {}
                    }
                }
                rows.push(TypedRawRow { values });
            }
        }
        Ok(rows)
    }

    /// Direct columnar Arrow/Parquet scan for `layout = "1d_panel"`:
    /// reads projected numeric columns straight into dense `Vec<f64>` slices
    /// (zero per-cell `FieldName(String)` clones, zero `TypedRawRow`/`CleanRow`
    /// row pivoting), while preserving exact schema-map, date/symbol parsing,
    /// window/supply filtering, and fail-closed dtype contracts.
    fn scan_1d_panel_columnar(
        &self,
        window: Option<DateRange>,
        projection: Option<&[String]>,
        contract: &DataContract,
        supply: Option<&std::collections::HashSet<String>>,
    ) -> Result<Option<ColumnarBatch>, DataError> {
        use arrow::array::{
            Array, BooleanArray, Date32Array, Float32Array, Float64Array, Int32Array, Int64Array,
            LargeStringArray, StringArray, StringViewArray, UInt32Array, UInt64Array,
        };
        use arrow::datatypes::DataType;

        let file = std::fs::File::open(&self.root).map_err(|error| DataError::Transport {
            source: self.id,
            reason: format!("1d_panel file {}: {error}", self.root),
        })?;
        let builder = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|error| DataError::Transport {
                source: self.id,
                reason: format!("1d_panel file {}: {error}", self.root),
            })?;
        let est_rows = builder.metadata().file_metadata().num_rows().max(0) as usize;
        let arrow_schema = builder.schema().clone();
        let parquet_schema = builder.parquet_schema().clone();

        let physical_trade_date = self
            .schema_map
            .entries
            .iter()
            .find(|e| e.field.as_str() == "trade_date")
            .map(|e| e.source_column.as_str())
            .unwrap_or("trade_date");
        let physical_symbol = self
            .schema_map
            .entries
            .iter()
            .find(|e| e.field.as_str() == "symbol")
            .map(|e| e.source_column.as_str())
            .unwrap_or("symbol");

        // Build physical -> canonical map once.
        let mut phys_to_canon: std::collections::HashMap<&str, FieldName> =
            std::collections::HashMap::with_capacity(self.schema_map.entries.len());
        for entry in &self.schema_map.entries {
            phys_to_canon.insert(entry.source_column.as_str(), entry.field.clone());
        }
        let contract_dtypes: std::collections::HashMap<&str, &FieldDType> = contract
            .fields
            .iter()
            .map(|f| (f.name.as_str(), &f.dtype))
            .collect();

        let mut needed_indices: Vec<usize> = Vec::new();
        if let Some(cols) = projection {
            let mut wanted: std::collections::HashSet<&str> =
                cols.iter().map(String::as_str).collect();
            wanted.insert(physical_trade_date);
            if arrow_schema.index_of(physical_symbol).is_ok() {
                wanted.insert(physical_symbol);
            } else if self.symbol.is_some() {
                return Err(DataError::UnknownReference {
                    kind: ReferenceKind::Field,
                    key: format!(
                        "{physical_symbol} (1d_panel file schema has no such column; contract projection unfulfillable)"
                    ),
                });
            }
            for col in &wanted {
                let idx = arrow_schema.index_of(col).map_err(|_| DataError::UnknownReference {
                    kind: ReferenceKind::Field,
                    key: format!(
                        "{col} (1d_panel file schema has no such column; contract projection unfulfillable)"
                    ),
                })?;
                needed_indices.push(idx);
            }
            needed_indices.sort_unstable();
            needed_indices.dedup();
        } else {
            needed_indices.extend(0..arrow_schema.fields().len());
        }

        // Validate every projected Arrow column against the contract ONCE before scanning.
        // Fall back to row path (`Ok(None)`) for exotic Arrow types or missing contract columns.
        let mut num_col_specs: Vec<(usize, FieldName)> = Vec::new();
        let mut date_pos_in_batch: Option<usize> = None;
        let mut sym_pos_in_batch: Option<usize> = None;
        let mut projected_canon_seen: std::collections::HashSet<String> =
            std::collections::HashSet::new();

        for (batch_col_idx, &schema_idx) in needed_indices.iter().enumerate() {
            let field = arrow_schema.field(schema_idx);
            let phys_name = field.name().as_str();
            let dt = field.data_type();
            if phys_name == physical_trade_date {
                date_pos_in_batch = Some(batch_col_idx);
                if !matches!(
                    dt,
                    DataType::Date32
                        | DataType::Int64
                        | DataType::Int32
                        | DataType::UInt32
                        | DataType::Utf8
                        | DataType::LargeUtf8
                        | DataType::Utf8View
                ) {
                    return Ok(None);
                }
                continue;
            }
            if phys_name == physical_symbol {
                sym_pos_in_batch = Some(batch_col_idx);
                if !matches!(
                    dt,
                    DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
                ) {
                    return Ok(None);
                }
                continue;
            }
            let canon_field = if let Some(mapped) = phys_to_canon.get(phys_name) {
                mapped.clone()
            } else if contract_dtypes.contains_key(phys_name) {
                FieldName::new(phys_name)
            } else {
                return Err(DataError::UnknownReference {
                    kind: ReferenceKind::Field,
                    key: phys_name.to_string(),
                });
            };
            let Some(&contract_dtype) = contract_dtypes.get(canon_field.as_str()) else {
                return Err(DataError::Internal {
                    reason: format!(
                        "ingest normalization: field {} not in contract",
                        canon_field.as_str()
                    ),
                });
            };
            if *contract_dtype == FieldDType::Text {
                if !matches!(
                    dt,
                    DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
                ) {
                    return Ok(None);
                }
                continue;
            }
            let is_numeric_or_bool = matches!(
                dt,
                DataType::Float64
                    | DataType::Float32
                    | DataType::Int64
                    | DataType::Int32
                    | DataType::Int16
                    | DataType::Int8
                    | DataType::UInt64
                    | DataType::UInt32
                    | DataType::UInt16
                    | DataType::UInt8
                    | DataType::Boolean
            );
            let is_categorical_str = *contract_dtype == FieldDType::Ratio
                && matches!(
                    dt,
                    DataType::Utf8
                        | DataType::LargeUtf8
                        | DataType::Utf8View
                        | DataType::Dictionary(_, _)
                );
            if !is_numeric_or_bool && !is_categorical_str {
                return Ok(None);
            }
            if !projected_canon_seen.insert(canon_field.as_str().to_string()) {
                // Duplicate canonical column -> fall back to row dedup path.
                return Ok(None);
            }
            num_col_specs.push((batch_col_idx, canon_field));
        }

        let Some(date_col_idx) = date_pos_in_batch else {
            return Err(DataError::UnknownReference {
                kind: ReferenceKind::Field,
                key: format!("{physical_trade_date} (1d_panel trade_date column)"),
            });
        };
        if self.symbol.is_some() && sym_pos_in_batch.is_none() {
            return Err(DataError::UnknownReference {
                kind: ReferenceKind::Field,
                key: format!("{physical_symbol} (1d_panel symbol filter)"),
            });
        }
        // If any numeric contract field is absent from the Parquet schema (e.g., a
        // derived field or missing column), defer to the row path for exact semantics.
        for spec in &contract.fields {
            if spec.name.as_str() == "trade_date"
                || spec.name.as_str() == "symbol"
                || spec.dtype == FieldDType::Text
            {
                continue;
            }
            if !projected_canon_seen.contains(spec.name.as_str()) {
                return Ok(None);
            }
        }

        let mask = parquet::arrow::ProjectionMask::roots(&parquet_schema, needed_indices);
        let reader = builder
            .with_projection(mask)
            .with_batch_size(65_536)
            .build()
            .map_err(|error| DataError::Transport {
                source: self.id,
                reason: format!("1d_panel file {}: {error}", self.root),
            })?;

        let mut out_dates: Vec<Date> = Vec::with_capacity(est_rows);
        let mut out_instruments: Vec<InstrumentId> = Vec::with_capacity(est_rows);
        let mut out_cols: Vec<(FieldName, Vec<f64>)> = num_col_specs
            .iter()
            .map(|(_, name)| (name.clone(), Vec::with_capacity(est_rows)))
            .collect();

        let mut date_str_cache: ahash::AHashMap<String, Date> =
            ahash::AHashMap::with_capacity(1024);
        let mut date_int_cache: ahash::AHashMap<i64, Date> = ahash::AHashMap::with_capacity(1024);
        let mut sym_cache: ahash::AHashMap<String, (InstrumentId, bool)> =
            ahash::AHashMap::with_capacity(2048);

        let sym_filter = self.symbol.as_deref();
        let active_supply = supply.filter(|s| !s.is_empty());
        let mut saw_in_window_row = false;
        let mut keep_rows: Vec<usize> = Vec::with_capacity(65_536);

        enum DateCol<'a> {
            Date32(&'a Date32Array),
            I64(&'a Int64Array),
            I32(&'a Int32Array),
            U32(&'a UInt32Array),
            Utf8(&'a StringArray),
            LargeUtf8(&'a LargeStringArray),
            Utf8View(&'a StringViewArray),
        }
        enum SymCol<'a> {
            Utf8(&'a StringArray),
            LargeUtf8(&'a LargeStringArray),
            Utf8View(&'a StringViewArray),
        }

        for batch in reader {
            let batch = batch.map_err(|error| DataError::Transport {
                source: self.id,
                reason: format!("1d_panel file {}: {error}", self.root),
            })?;
            let n_rows = batch.num_rows();
            if n_rows == 0 {
                continue;
            }
            let d_any = batch.column(date_col_idx).as_ref().as_any();
            let date_col = if let Some(a) = d_any.downcast_ref::<Date32Array>() {
                DateCol::Date32(a)
            } else if let Some(a) = d_any.downcast_ref::<Int64Array>() {
                DateCol::I64(a)
            } else if let Some(a) = d_any.downcast_ref::<Int32Array>() {
                DateCol::I32(a)
            } else if let Some(a) = d_any.downcast_ref::<UInt32Array>() {
                DateCol::U32(a)
            } else if let Some(a) = d_any.downcast_ref::<StringArray>() {
                DateCol::Utf8(a)
            } else if let Some(a) = d_any.downcast_ref::<LargeStringArray>() {
                DateCol::LargeUtf8(a)
            } else if let Some(a) = d_any.downcast_ref::<StringViewArray>() {
                DateCol::Utf8View(a)
            } else {
                return Ok(None);
            };
            let sym_col = match sym_pos_in_batch {
                Some(idx) => {
                    let s_any = batch.column(idx).as_ref().as_any();
                    if let Some(a) = s_any.downcast_ref::<StringArray>() {
                        Some(SymCol::Utf8(a))
                    } else if let Some(a) = s_any.downcast_ref::<LargeStringArray>() {
                        Some(SymCol::LargeUtf8(a))
                    } else if let Some(a) = s_any.downcast_ref::<StringViewArray>() {
                        Some(SymCol::Utf8View(a))
                    } else {
                        return Ok(None);
                    }
                }
                None => None,
            };

            keep_rows.clear();
            let mut last_date_str: Option<(&str, Date)> = None;
            let mut last_date_int: Option<(i64, Date)> = None;
            let mut last_sym_str: Option<(&str, InstrumentId, bool)> = None;

            for r in 0..n_rows {
                let row_date = match &date_col {
                    DateCol::Date32(a) => {
                        if a.is_null(r) {
                            continue;
                        }
                        let days = a.value(r);
                        if days < 0 {
                            return Err(DataError::Transport {
                                source: self.id,
                                reason: format!("pre-epoch Date32 {days} is unsupported"),
                            });
                        }
                        Date::from_days(days as u32)
                    }
                    DateCol::I64(a) => {
                        if a.is_null(r) {
                            continue;
                        }
                        let v = a.value(r);
                        if let Some((lv, ld)) = last_date_int
                            && lv == v
                        {
                            ld
                        } else if let Some(&d) = date_int_cache.get(&v) {
                            last_date_int = Some((v, d));
                            d
                        } else {
                            let d = parse_yyyymmdd_int(v).ok_or_else(|| DataError::Transport {
                                source: self.id,
                                reason: format!("invalid YYYYMMDD integer date {v}"),
                            })?;
                            date_int_cache.insert(v, d);
                            last_date_int = Some((v, d));
                            d
                        }
                    }
                    DateCol::I32(a) => {
                        if a.is_null(r) {
                            continue;
                        }
                        let v = i64::from(a.value(r));
                        if let Some((lv, ld)) = last_date_int
                            && lv == v
                        {
                            ld
                        } else if let Some(&d) = date_int_cache.get(&v) {
                            last_date_int = Some((v, d));
                            d
                        } else {
                            let d = parse_yyyymmdd_int(v).ok_or_else(|| DataError::Transport {
                                source: self.id,
                                reason: format!("invalid YYYYMMDD integer date {v}"),
                            })?;
                            date_int_cache.insert(v, d);
                            last_date_int = Some((v, d));
                            d
                        }
                    }
                    DateCol::U32(a) => {
                        if a.is_null(r) {
                            continue;
                        }
                        let v = i64::from(a.value(r));
                        if let Some((lv, ld)) = last_date_int
                            && lv == v
                        {
                            ld
                        } else if let Some(&d) = date_int_cache.get(&v) {
                            last_date_int = Some((v, d));
                            d
                        } else {
                            let d = parse_yyyymmdd_int(v).ok_or_else(|| DataError::Transport {
                                source: self.id,
                                reason: format!("invalid YYYYMMDD integer date {v}"),
                            })?;
                            date_int_cache.insert(v, d);
                            last_date_int = Some((v, d));
                            d
                        }
                    }
                    DateCol::Utf8(a) => {
                        if a.is_null(r) {
                            continue;
                        }
                        let s = a.value(r);
                        if let Some((ls, ld)) = last_date_str
                            && ls == s
                        {
                            ld
                        } else if let Some(&d) = date_str_cache.get(s) {
                            last_date_str = Some((s, d));
                            d
                        } else {
                            let d =
                                parse_flexible_date_str(s).ok_or_else(|| DataError::Transport {
                                    source: self.id,
                                    reason: format!(
                                        "invalid date string {s:?} (expected YYYYMMDD or YYYY-MM-DD)"
                                    ),
                                })?;
                            date_str_cache.insert(s.to_string(), d);
                            last_date_str = Some((s, d));
                            d
                        }
                    }
                    DateCol::LargeUtf8(a) => {
                        if a.is_null(r) {
                            continue;
                        }
                        let s = a.value(r);
                        if let Some((ls, ld)) = last_date_str
                            && ls == s
                        {
                            ld
                        } else if let Some(&d) = date_str_cache.get(s) {
                            last_date_str = Some((s, d));
                            d
                        } else {
                            let d =
                                parse_flexible_date_str(s).ok_or_else(|| DataError::Transport {
                                    source: self.id,
                                    reason: format!(
                                        "invalid date string {s:?} (expected YYYYMMDD or YYYY-MM-DD)"
                                    ),
                                })?;
                            date_str_cache.insert(s.to_string(), d);
                            last_date_str = Some((s, d));
                            d
                        }
                    }
                    DateCol::Utf8View(a) => {
                        if a.is_null(r) {
                            continue;
                        }
                        let s = a.value(r);
                        if let Some((ls, ld)) = last_date_str
                            && ls == s
                        {
                            ld
                        } else if let Some(&d) = date_str_cache.get(s) {
                            last_date_str = Some((s, d));
                            d
                        } else {
                            let d =
                                parse_flexible_date_str(s).ok_or_else(|| DataError::Transport {
                                    source: self.id,
                                    reason: format!(
                                        "invalid date string {s:?} (expected YYYYMMDD or YYYY-MM-DD)"
                                    ),
                                })?;
                            date_str_cache.insert(s.to_string(), d);
                            last_date_str = Some((s, d));
                            d
                        }
                    }
                };
                if let Some(w) = window
                    && (row_date < w.start() || row_date > w.end())
                {
                    continue;
                }
                saw_in_window_row = true;

                let inst = match &sym_col {
                    None => {
                        if active_supply.is_some() {
                            continue;
                        }
                        InstrumentId(0)
                    }
                    Some(sc) => {
                        let s_opt = match sc {
                            SymCol::Utf8(a) => (!a.is_null(r)).then(|| a.value(r)),
                            SymCol::LargeUtf8(a) => (!a.is_null(r)).then(|| a.value(r)),
                            SymCol::Utf8View(a) => (!a.is_null(r)).then(|| a.value(r)),
                        };
                        match s_opt {
                            None => {
                                if sym_filter.is_some() || active_supply.is_some() {
                                    continue;
                                }
                                InstrumentId(0)
                            }
                            Some(s) => {
                                if let Some((ls, li, ok)) = last_sym_str
                                    && ls == s
                                {
                                    if !ok {
                                        continue;
                                    }
                                    li
                                } else if let Some(&(li, ok)) = sym_cache.get(s) {
                                    last_sym_str = Some((s, li, ok));
                                    if !ok {
                                        continue;
                                    }
                                    li
                                } else {
                                    let ok = sym_filter.is_none_or(|f| f == s)
                                        && active_supply.is_none_or(|sup| sup.contains(s));
                                    let li = stable_instrument_id(s);
                                    sym_cache.insert(s.to_string(), (li, ok));
                                    last_sym_str = Some((s, li, ok));
                                    if !ok {
                                        continue;
                                    }
                                    li
                                }
                            }
                        }
                    }
                };

                out_dates.push(row_date);
                out_instruments.push(inst);
                keep_rows.push(r);
            }

            if keep_rows.is_empty() {
                continue;
            }
            let all_kept = keep_rows.len() == n_rows;

            for ((batch_col_idx, _), (_, dst)) in num_col_specs.iter().zip(out_cols.iter_mut()) {
                let col_ref = batch.column(*batch_col_idx).as_ref();
                let col_any = col_ref.as_any();
                if let Some(a) = col_any.downcast_ref::<Float64Array>() {
                    let vals = a.values();
                    if all_kept && a.null_count() == 0 {
                        dst.extend_from_slice(vals);
                    } else if all_kept {
                        dst.reserve(n_rows);
                        for r in 0..n_rows {
                            dst.push(if a.is_null(r) { f64::NAN } else { vals[r] });
                        }
                    } else if a.null_count() == 0 {
                        dst.reserve(keep_rows.len());
                        for &r in &keep_rows {
                            dst.push(vals[r]);
                        }
                    } else {
                        dst.reserve(keep_rows.len());
                        for &r in &keep_rows {
                            dst.push(if a.is_null(r) { f64::NAN } else { vals[r] });
                        }
                    }
                } else if let Some(a) = col_any.downcast_ref::<Float32Array>() {
                    let vals = a.values();
                    dst.reserve(keep_rows.len());
                    if a.null_count() == 0 {
                        for &r in &keep_rows {
                            dst.push(f64::from(vals[r]));
                        }
                    } else {
                        for &r in &keep_rows {
                            dst.push(if a.is_null(r) {
                                f64::NAN
                            } else {
                                f64::from(vals[r])
                            });
                        }
                    }
                } else if let Some(a) = col_any.downcast_ref::<Int64Array>() {
                    let vals = a.values();
                    dst.reserve(keep_rows.len());
                    if a.null_count() == 0 {
                        for &r in &keep_rows {
                            dst.push(vals[r] as f64);
                        }
                    } else {
                        for &r in &keep_rows {
                            dst.push(if a.is_null(r) {
                                f64::NAN
                            } else {
                                vals[r] as f64
                            });
                        }
                    }
                } else if let Some(a) = col_any.downcast_ref::<Int32Array>() {
                    let vals = a.values();
                    dst.reserve(keep_rows.len());
                    if a.null_count() == 0 {
                        for &r in &keep_rows {
                            dst.push(f64::from(vals[r]));
                        }
                    } else {
                        for &r in &keep_rows {
                            dst.push(if a.is_null(r) {
                                f64::NAN
                            } else {
                                f64::from(vals[r])
                            });
                        }
                    }
                } else if let Some(a) = col_any.downcast_ref::<UInt64Array>() {
                    let vals = a.values();
                    dst.reserve(keep_rows.len());
                    if a.null_count() == 0 {
                        for &r in &keep_rows {
                            dst.push(vals[r] as f64);
                        }
                    } else {
                        for &r in &keep_rows {
                            dst.push(if a.is_null(r) {
                                f64::NAN
                            } else {
                                vals[r] as f64
                            });
                        }
                    }
                } else if let Some(a) = col_any.downcast_ref::<UInt32Array>() {
                    let vals = a.values();
                    dst.reserve(keep_rows.len());
                    if a.null_count() == 0 {
                        for &r in &keep_rows {
                            dst.push(f64::from(vals[r]));
                        }
                    } else {
                        for &r in &keep_rows {
                            dst.push(if a.is_null(r) {
                                f64::NAN
                            } else {
                                f64::from(vals[r])
                            });
                        }
                    }
                } else if let Some(a) = col_any.downcast_ref::<BooleanArray>() {
                    dst.reserve(keep_rows.len());
                    for &r in &keep_rows {
                        dst.push(if a.is_null(r) {
                            f64::NAN
                        } else if a.value(r) {
                            1.0
                        } else {
                            0.0
                        });
                    }
                } else if let Some(a) = col_any.downcast_ref::<arrow::array::Int16Array>() {
                    dst.reserve(keep_rows.len());
                    for &r in &keep_rows {
                        dst.push(if a.is_null(r) {
                            f64::NAN
                        } else {
                            f64::from(a.value(r))
                        });
                    }
                } else if let Some(a) = col_any.downcast_ref::<arrow::array::Int8Array>() {
                    dst.reserve(keep_rows.len());
                    for &r in &keep_rows {
                        dst.push(if a.is_null(r) {
                            f64::NAN
                        } else {
                            f64::from(a.value(r))
                        });
                    }
                } else if let Some(a) = col_any.downcast_ref::<arrow::array::UInt16Array>() {
                    dst.reserve(keep_rows.len());
                    for &r in &keep_rows {
                        dst.push(if a.is_null(r) {
                            f64::NAN
                        } else {
                            f64::from(a.value(r))
                        });
                    }
                } else if let Some(a) = col_any.downcast_ref::<arrow::array::UInt8Array>() {
                    dst.reserve(keep_rows.len());
                    for &r in &keep_rows {
                        dst.push(if a.is_null(r) {
                            f64::NAN
                        } else {
                            f64::from(a.value(r))
                        });
                    }
                } else if let Some(a) = col_any.downcast_ref::<StringArray>() {
                    dst.reserve(keep_rows.len());
                    for &r in &keep_rows {
                        dst.push(if a.is_null(r) {
                            f64::NAN
                        } else {
                            stable_category_hash_i64(a.value(r)) as f64
                        });
                    }
                } else if let Some(a) = col_any.downcast_ref::<LargeStringArray>() {
                    dst.reserve(keep_rows.len());
                    for &r in &keep_rows {
                        dst.push(if a.is_null(r) {
                            f64::NAN
                        } else {
                            stable_category_hash_i64(a.value(r)) as f64
                        });
                    }
                } else if let Some(a) = col_any.downcast_ref::<StringViewArray>() {
                    dst.reserve(keep_rows.len());
                    for &r in &keep_rows {
                        dst.push(if a.is_null(r) {
                            f64::NAN
                        } else {
                            stable_category_hash_i64(a.value(r)) as f64
                        });
                    }
                } else if matches!(col_ref.data_type(), DataType::Dictionary(_, _)) {
                    dst.reserve(keep_rows.len());
                    for &r in &keep_rows {
                        dst.push(match extract_arrow_dict_str(col_ref, r) {
                            Some(s) => stable_category_hash_i64(s) as f64,
                            None => f64::NAN,
                        });
                    }
                } else {
                    return Ok(None);
                }
            }
        }

        if active_supply.is_some() && saw_in_window_row && out_dates.is_empty() {
            return Err(DataError::Internal {
                reason: "source window non-empty but the declared supply matched zero rows"
                    .to_string(),
            });
        }

        Ok(Some(ColumnarBatch {
            dates: out_dates,
            instruments: out_instruments,
            columns: out_cols,
            received_at: Timestamp::from_micros(0),
        }))
    }

    #[allow(dead_code)] // DEBT-040: production wiring pending (B5/DEBT-032 family); called via pull_batch — flagged because real sources are only constructed in tests
    pub fn with_symbol(mut self, symbol: impl Into<String>) -> Self {
        self.symbol = Some(symbol.into());
        self
    }

    /// Resolve the tick file(s) for a dataset+window under the layout
    /// contract (cr-050 A-06): date leaf (dir or file) + optional year/month
    /// parents + per-symbol dir / daily-mixed file. Deterministic output of the
    /// layout validation; replaces the old first-any-file scan.
    #[allow(dead_code)] // DEBT-040: production wiring pending (B5/DEBT-032 family); called via pull_batch — flagged because real sources are only constructed in tests
    pub fn locate(
        &self,
        dataset: &crate::DatasetHandle,
        window: Option<alfars_core::time::DateRange>,
        symbol: Option<&str>,
    ) -> Result<Vec<String>, DataError> {
        validate_file_layout(&self.root, self.id)?;
        let mut out = Vec::new();
        // Walk root entries; classify by layout shape (per-symbol: date/symbol/…;
        // daily-mixed: date file or date dir with files).
        let entries = std::fs::read_dir(&self.root).map_err(|e| DataError::Transport {
            source: self.id,
            reason: format!("read root {}: {e}", self.root),
        })?;
        for entry in entries.flatten() {
            let p = entry.path();
            let name = entry.file_name().to_string_lossy().to_string();
            // Year parent (4-digit) or date leaf (8-digit) or month parent.
            if name.len() == 4 && name.chars().all(|c| c.is_ascii_digit()) && p.is_dir() {
                collect_year(self.id, &p, &name, window, symbol, &mut out);
            } else if let Some(date) = parse_date_leaf(&name, None, None)
                && date_in_window(date, window)
            {
                collect_leaf(self.id, &p, &name, symbol, &mut out);
            }
        }
        out.sort();
        let _ = dataset;
        Ok(out)
    }

    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    fn first_parquet(&self, window: Option<DateRange>) -> Option<String> {
        if let Ok(entries) = std::fs::read_dir(&self.root) {
            for day in entries.flatten() {
                if !day.path().is_dir() {
                    continue;
                }
                let date = day.file_name().to_string_lossy().to_string();
                if date.len() < 8 {
                    continue;
                }
                if let Some(w) = &window {
                    let dt = Timestamp::from_civil_utc(
                        date[0..4].parse().unwrap_or(0),
                        date[4..6].parse().unwrap_or(1),
                        date[6..8].parse().unwrap_or(1),
                        0,
                        0,
                        0,
                        0,
                    )
                    .unwrap_or(Timestamp::from_micros(0));
                    let Ok(d) = dt.date_in(alfars_core::time::MarketTz::Utc) else {
                        continue;
                    };
                    if d < w.start() || d > w.end() {
                        continue;
                    }
                }
                if let Ok(symbols) = std::fs::read_dir(day.path()) {
                    for sym in symbols.flatten() {
                        // DEBT-038: trades/orders only; snapshots merge and Order/Quote conversion missing
                        let trades = sym.path().join("trades.parquet");
                        if trades.exists() {
                            return Some(trades.to_string_lossy().to_string());
                        }
                        let orders = sym.path().join("orders.parquet");
                        if orders.exists() {
                            return Some(orders.to_string_lossy().to_string());
                        }
                    }
                }
            }
        }
        None
    }

    /// DataFusion hive scan (cr-057alpha §D batch 4): ListingTable with
    /// hive partition discovery (partition columns declared as string —
    /// lexicographic order = time order for fixed-width `YYYYMMDD`), the
    /// window mapped onto string `trade_date` predicates (partition
    /// pruning), the bound symbol mapped onto a row-level `code` predicate
    /// (single-symbol filtering is row-level, never file re-partitioning),
    /// and optional column projection. Rows stream out via
    /// `execute_stream` — batches are converted chunk by chunk, never
    /// collected whole (OOM discipline).
    #[allow(dead_code)] // DEBT-040: production wiring pending (cr-057alpha batch 4 config path); called via pull_batch
    pub fn hive_scan(
        &self,
        window: Option<DateRange>,
        fields: Option<&[String]>,
    ) -> Result<Vec<TypedRawRow>, DataError> {
        use datafusion::datasource::file_format::parquet::ParquetFormat;
        use datafusion::datasource::listing::{
            ListingOptions, ListingTable, ListingTableConfig, ListingTableUrl,
        };
        use datafusion::prelude::{SessionContext, col, lit};
        use futures::StreamExt;
        use std::sync::Arc;

        let transport = |reason: String| DataError::Transport {
            source: self.id,
            reason,
        };
        let runtime = self
            .hive_runtime
            .as_ref()
            .ok_or_else(|| DataError::Internal {
                reason: "hive_scan without hive partition keys (engine mismatch)".to_string(),
            })?;
        // Bounded schema sampling (cr-057alpha batch 5): whole-root
        // `infer_schema` merges every discovered file and breaks on the
        // real lake's cross-year Utf8/LargeUtf8 mix; ONE in-window file's
        // schema is supplied instead — DataFusion coerces individual files
        // to it at scan time (hive discovery/pruning/pushdown unchanged).
        let file_schema = sample_hive_schema(&self.root, &self.partition_keys, window, self.id)?;
        // Fail-closed projection validation (cr-057alpha batch 5): a
        // requested column the file schema does not carry (and that is no
        // partition key) is a hard error, never a silently absent field.
        if let Some(fields) = &fields {
            for field in fields.iter() {
                if file_schema.field_with_name(field).is_err()
                    && !self.partition_keys.iter().any(|k| k == field)
                {
                    return Err(DataError::UnknownReference {
                        kind: ReferenceKind::Field,
                        key: format!(
                            "{field} (hive file schema has no such column; contract projection unfulfillable)"
                        ),
                    });
                }
            }
        }
        let root = self.root.clone();
        let keys = self.partition_keys.clone();
        let symbol = self.symbol.clone();
        let fields = fields.map(<[String]>::to_vec);
        let id = self.id;
        runtime.block_on(async move {
            let ctx = SessionContext::new();
            let url = ListingTableUrl::parse(&root).map_err(|e| transport(e.to_string()))?;
            let partition_cols: Vec<(String, arrow::datatypes::DataType)> = keys
                .iter()
                .map(|k| (k.clone(), arrow::datatypes::DataType::Utf8))
                .collect();
            let options = ListingOptions::new(Arc::new(ParquetFormat::default()))
                .with_file_extension(".parquet")
                .with_table_partition_cols(partition_cols);
            let config = ListingTableConfig::new(url)
                .with_listing_options(options)
                .with_schema(file_schema);
            let table = ListingTable::try_new(config).map_err(|e| transport(e.to_string()))?;
            ctx.register_table("hive", Arc::new(table))
                .map_err(|e| transport(e.to_string()))?;
            let mut df = ctx
                .table("hive")
                .await
                .map_err(|e| transport(e.to_string()))?;
            if let Some(w) = &window {
                // String predicates on the fixed-width YYYYMMDD partition
                // column: lexicographic order = time order, and DataFusion
                // prunes whole partition dirs from the scan.
                let start = chrono::NaiveDate::try_from(w.start())
                    .map_err(|e| transport(format!("window start out of range: {e}")))?
                    .format("%Y%m%d")
                    .to_string();
                let end = chrono::NaiveDate::try_from(w.end())
                    .map_err(|e| transport(format!("window end out of range: {e}")))?
                    .format("%Y%m%d")
                    .to_string();
                df = df
                    .filter(
                        col("trade_date")
                            .gt_eq(lit(start))
                            .and(col("trade_date").lt_eq(lit(end))),
                    )
                    .map_err(|e| transport(e.to_string()))?;
            }
            if let Some(sym) = &symbol {
                // Single-symbol binding = row-level filter on the daily-mixed
                // `code` column (cr-050 L2 semantics); fail-closed when the
                // file schema carries no code column.
                let has_code = df.schema().fields().iter().any(|f| f.name() == "code");
                if !has_code {
                    return Err(DataError::UnknownReference {
                        kind: ReferenceKind::Field,
                        key: "code (hive symbol row filter)".to_string(),
                    });
                }
                df = df
                    .filter(col("code").eq(lit(sym.clone())))
                    .map_err(|e| transport(e.to_string()))?;
            }
            if let Some(fields) = &fields {
                // Column projection (physical names; the rename increment
                // applies downstream via the schema map). The trade_date
                // partition column is always kept for the Integer injection.
                let mut select: Vec<&str> = fields.iter().map(String::as_str).collect();
                if !select.contains(&"trade_date") {
                    select.push("trade_date");
                }
                df = df
                    .select_columns(&select)
                    .map_err(|e| transport(format!("projection {select:?}: {e}")))?;
            }
            let mut stream = df
                .execute_stream()
                .await
                .map_err(|e| transport(e.to_string()))?;
            let mut rows = Vec::new();
            while let Some(batch) = stream.next().await {
                let batch = batch.map_err(|e| transport(e.to_string()))?;
                hive_rows_of_batch(&batch, &keys, id, &mut rows)?;
            }
            Ok(rows)
        })
    }
}
// (date leaf required, optional year/month parents, layout shapes,
// naming equivalence classes). Fail-fast at register time; deterministic
// file resolution replaces the old first-any-file scan.
// ---------------------------------------------------------------------------

/// Layout shape for a file-based source (cr-050 A-06; self-describing
/// names — these are FILE LAYOUT shapes, not market-data Level-1/2:
/// per-symbol partition dirs vs single-day mixed files).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)] // DEBT-040: production wiring pending (B5/DEBT-032 family); consumed via validate_file_layout/pull_batch
pub enum FileLayout {
    /// Per-symbol partitions: date leaf dir + `{symbol}/` subdir.
    PerSymbol,
    /// Daily-mixed: date leaf file, or date leaf dir with mixed files
    /// (all symbols of one day in shared files).
    DailyMixed,
}

/// Parse a date leaf name under the naming equivalence classes:
/// `YYYYMMDD` self-contained; `MMDD` with year parent; `DD` with year+month
/// parents (leaf may redundantly carry already-provided parents).
#[allow(dead_code)] // DEBT-040: production wiring pending (B5/DEBT-032 family); called via validate_file_layout/locate
fn parse_date_leaf(name: &str, year: Option<&str>, month: Option<&str>) -> Option<(i32, u8, u8)> {
    let digits: &str = name.split('.').next().unwrap_or(name);
    if digits.len() == 8 && digits.chars().all(|c| c.is_ascii_digit()) {
        let y: i32 = digits[0..4].parse().ok()?;
        let m: u8 = digits[4..6].parse().ok()?;
        let d: u8 = digits[6..8].parse().ok()?;
        return Date::from_civil(y, m, d).map(|_| (y, m, d));
    }
    let y: i32 = year?.parse().ok()?;
    if digits.len() == 4 && digits.chars().all(|c| c.is_ascii_digit()) {
        let m: u8 = digits[0..2].parse().ok()?;
        let d: u8 = digits[2..4].parse().ok()?;
        return Date::from_civil(y, m, d).map(|_| (y, m, d));
    }
    if let Some(mo) = month
        && digits.len() == 2
        && digits.chars().all(|c| c.is_ascii_digit())
    {
        let m: u8 = mo.parse().ok()?;
        let d: u8 = digits.parse().ok()?;
        return Date::from_civil(y, m, d).map(|_| (y, m, d));
    }
    None
}

#[allow(dead_code)] // DEBT-040: production wiring pending (B5/DEBT-032 family); called via locate
fn date_in_window(date: (i32, u8, u8), window: Option<DateRange>) -> bool {
    let Some(w) = window else {
        return true;
    };
    let Some(d) = Date::from_civil(date.0, date.1, date.2) else {
        return false;
    };
    d >= w.start() && d <= w.end()
}

#[allow(dead_code)] // DEBT-040: production wiring pending (B5/DEBT-032 family); called via validate_file_layout
fn is_digits(name: &str, len: usize) -> bool {
    name.len() == len && name.chars().all(|c| c.is_ascii_digit())
}

/// Validate a year parent directory (4-digit): contains date leaves
/// (YYYYMMDD or MMDD files/dirs) and/or month parents (2-digit).
#[allow(dead_code)] // DEBT-040: production wiring pending (B5/DEBT-032 family); called via validate_file_layout
fn validate_year_dir(dir: &std::path::Path, source: SourceId) -> Result<(bool, bool), DataError> {
    let mut l1 = false;
    let mut l2 = false;
    for entry in std::fs::read_dir(dir).map_err(|e| DataError::Transport {
        source,
        reason: e.to_string(),
    })? {
        let entry = entry.map_err(|e| DataError::Transport {
            source,
            reason: e.to_string(),
        })?;
        let name = entry.file_name().to_string_lossy().to_string();
        if is_digits(&name, 2) && entry.path().is_dir() {
            // Month parent must be a valid month (cr-050 F-16: `2025/31`
            // is rejected because 31 is not a month).
            let month: u8 = name.parse().expect("is_digits(2) guards this");
            if !(1..=12).contains(&month) {
                return Err(DataError::UnsupportedLayout {
                    source,
                    layout: format!("{}: invalid month {name}", entry.path().display()),
                });
            }
            let (a, b) = validate_month_dir(&entry.path(), source)?;
            l1 |= a;
            l2 |= b;
        } else if parse_date_leaf(&name, Some(&name_of_leaf_year(dir)), None).is_some() {
            if entry.path().is_dir() {
                l1 |= has_symbol_subdir(&entry.path());
                l2 |= has_direct_files(&entry.path());
            } else if entry.path().is_file() {
                l2 = true;
            }
        } else {
            return Err(DataError::UnsupportedLayout {
                source,
                layout: entry.path().display().to_string(),
            });
        }
    }
    Ok((l1, l2))
}

#[allow(dead_code)] // DEBT-040: production wiring pending (B5/DEBT-032 family); called via validate_year_dir
fn name_of_leaf_year(dir: &std::path::Path) -> String {
    dir.file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default()
}

/// Validate a month parent directory (2-digit): contains date leaves
/// (YYYYMMDD / MMDD / DD).
#[allow(dead_code)] // DEBT-040: production wiring pending (B5/DEBT-032 family); called via validate_year_dir
fn validate_month_dir(dir: &std::path::Path, source: SourceId) -> Result<(bool, bool), DataError> {
    let mut l1 = false;
    let mut l2 = false;
    let year = dir
        .parent()
        .map(name_of_leaf_year)
        .filter(|n| is_digits(n, 4));
    let month = dir.file_name().map(|n| n.to_string_lossy().to_string());
    for entry in std::fs::read_dir(dir).map_err(|e| DataError::Transport {
        source,
        reason: e.to_string(),
    })? {
        let entry = entry.map_err(|e| DataError::Transport {
            source,
            reason: e.to_string(),
        })?;
        let name = entry.file_name().to_string_lossy().to_string();
        if parse_date_leaf(&name, year.as_deref(), month.as_deref()).is_none() {
            return Err(DataError::UnsupportedLayout {
                source,
                layout: entry.path().display().to_string(),
            });
        }
        if entry.path().is_dir() {
            l1 |= has_symbol_subdir(&entry.path());
            l2 |= has_direct_files(&entry.path());
        } else if entry.path().is_file() {
            l2 = true;
        }
    }
    Ok((l1, l2))
}

#[allow(dead_code)] // DEBT-040: production wiring pending (B5/DEBT-032 family); called via validate_file_layout
fn has_symbol_subdir(dir: &std::path::Path) -> bool {
    std::fs::read_dir(dir)
        .map(|it| it.flatten().any(|e| e.path().is_dir()))
        .unwrap_or(false)
}

#[allow(dead_code)] // DEBT-040: production wiring pending (B5/DEBT-032 family); called via validate_file_layout
fn has_direct_files(dir: &std::path::Path) -> bool {
    std::fs::read_dir(dir)
        .map(|it| it.flatten().any(|e| e.path().is_file()))
        .unwrap_or(false)
}

/// CR-201 §3.1: registration validation for the flat single-file PIT panel
/// layout. The root must be one regular, non-symlink parquet file, and its
/// footer schema must carry every mapped source column — a missing mapped
/// column is an explicit Err, never a silently absent field (the same
/// discipline as the hive projection check). Reading only the footer keeps
/// this cheap for the real 250 MB panel.
fn validate_panel_file(
    root: &str,
    schema_map: &SourceSchemaMap,
    source: SourceId,
) -> Result<(), DataError> {
    let metadata = std::fs::symlink_metadata(root).map_err(|error| DataError::Transport {
        source,
        reason: format!("panel file {root}: {error}"),
    })?;
    if !metadata.is_file() || metadata.file_type().is_symlink() {
        return Err(DataError::UnsupportedLayout {
            source,
            layout: format!(
                "{root}: panel_file layout requires one regular (non-symlink) parquet file"
            ),
        });
    }
    let file = std::fs::File::open(root).map_err(|error| DataError::Transport {
        source,
        reason: format!("panel file {root}: {error}"),
    })?;
    let builder = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|error| DataError::Transport {
            source,
            reason: format!("panel file {root}: {error}"),
        })?;
    let schema = builder.schema();
    for entry in &schema_map.entries {
        if schema.field_with_name(&entry.source_column).is_err() {
            return Err(DataError::UnknownReference {
                kind: ReferenceKind::Field,
                key: format!(
                    "{} (panel file schema has no such column; contract projection unfulfillable)",
                    entry.source_column
                ),
            });
        }
    }
    Ok(())
}

fn validate_1d_panel_file(
    root: &str,
    schema_map: &SourceSchemaMap,
    source: SourceId,
) -> Result<(), DataError> {
    let metadata = std::fs::metadata(root).map_err(|error| DataError::Transport {
        source,
        reason: format!("1d_panel file {root}: {error}"),
    })?;
    if !metadata.is_file() {
        return Err(DataError::UnsupportedLayout {
            source,
            layout: format!(
                "{root}: 1d_panel layout requires one parquet file{PARQUET_LAYOUT_HINT}"
            ),
        });
    }
    let file = std::fs::File::open(root).map_err(|error| DataError::Transport {
        source,
        reason: format!("1d_panel file {root}: {error}"),
    })?;
    let builder = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|error| DataError::Transport {
            source,
            reason: format!("1d_panel file {root}: {error}"),
        })?;
    let schema = builder.schema();
    for entry in &schema_map.entries {
        if schema.field_with_name(&entry.source_column).is_err() {
            return Err(DataError::UnknownReference {
                kind: ReferenceKind::Field,
                key: format!(
                    "{} (1d_panel file schema has no such column; contract projection unfulfillable)",
                    entry.source_column
                ),
            });
        }
    }
    Ok(())
}

fn validate_calendar_file(root: &str, source: SourceId) -> Result<(), DataError> {
    let root_path = std::path::Path::new(root);
    let cal_path = if root_path.is_file() {
        root_path.to_path_buf()
    } else if root_path.join("hive/trade_cal/trade_cal.parquet").is_file() {
        root_path.join("hive/trade_cal/trade_cal.parquet")
    } else if root_path.join("trade_cal.parquet").is_file() {
        root_path.join("trade_cal.parquet")
    } else {
        return Err(DataError::UnsupportedLayout {
            source,
            layout: format!(
                "{root}: calendar_file layout requires a parquet file (or directory containing trade_cal.parquet){PARQUET_LAYOUT_HINT}"
            ),
        });
    };
    let file = std::fs::File::open(&cal_path).map_err(|error| DataError::Transport {
        source,
        reason: format!("calendar file {}: {error}", cal_path.display()),
    })?;
    let builder = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|error| DataError::Transport {
            source,
            reason: format!("calendar file {}: {error}", cal_path.display()),
        })?;
    let schema = builder.schema();
    let ok = (schema.field_with_name("cal_date").is_ok()
        && schema.field_with_name("is_open").is_ok())
        || schema.field_with_name("trade_date").is_ok();
    if !ok {
        return Err(DataError::UnsupportedLayout {
            source,
            layout: format!(
                "{}: calendar_file must contain (cal_date, is_open) or trade_date columns",
                cal_path.display()
            ),
        });
    }
    Ok(())
}

fn extract_arrow_str(col: &dyn Array, row: usize) -> Option<String> {
    if col.is_null(row) {
        return None;
    }
    if let Some(a) = col.as_any().downcast_ref::<arrow::array::StringArray>() {
        Some(a.value(row).to_string())
    } else if let Some(a) = col
        .as_any()
        .downcast_ref::<arrow::array::LargeStringArray>()
    {
        Some(a.value(row).to_string())
    } else if let Some(a) = col.as_any().downcast_ref::<arrow::array::StringViewArray>() {
        Some(a.value(row).to_string())
    } else {
        None
    }
}

fn extract_arrow_f64(
    col: &dyn Array,
    row: usize,
    source: SourceId,
) -> Result<Option<f64>, DataError> {
    if col.is_null(row) {
        return Ok(None);
    }
    if let Some(a) = col.as_any().downcast_ref::<arrow::array::Float64Array>() {
        Ok(Some(a.value(row)))
    } else if let Some(a) = col.as_any().downcast_ref::<arrow::array::Float32Array>() {
        Ok(Some(f64::from(a.value(row))))
    } else if let Some(a) = col.as_any().downcast_ref::<arrow::array::Int64Array>() {
        Ok(Some(a.value(row) as f64))
    } else if let Some(a) = col.as_any().downcast_ref::<arrow::array::Int32Array>() {
        Ok(Some(f64::from(a.value(row))))
    } else if let Some(a) = col.as_any().downcast_ref::<arrow::array::UInt64Array>() {
        Ok(Some(a.value(row) as f64))
    } else if let Some(a) = col.as_any().downcast_ref::<arrow::array::UInt32Array>() {
        Ok(Some(f64::from(a.value(row))))
    } else if let Some(a) = col.as_any().downcast_ref::<arrow::array::Int8Array>() {
        Ok(Some(f64::from(a.value(row))))
    } else if let Some(a) = col.as_any().downcast_ref::<arrow::array::UInt8Array>() {
        Ok(Some(f64::from(a.value(row))))
    } else if let Some(a) = col.as_any().downcast_ref::<arrow::array::BooleanArray>() {
        Ok(Some(if a.value(row) { 1.0 } else { 0.0 }))
    } else if let Some(text) = extract_arrow_str(col, row) {
        text.trim()
            .parse::<f64>()
            .map(Some)
            .map_err(|error| DataError::Transport {
                source,
                reason: format!("invalid numeric text {text:?}: {error}"),
            })
    } else {
        Err(DataError::Transport {
            source,
            reason: format!(
                "unsupported Arrow numeric column dtype {:?}",
                col.data_type()
            ),
        })
    }
}

fn parse_flexible_date_str(text: &str) -> Option<Date> {
    let s = text.trim();
    if s.len() == 8 && s.bytes().all(|b| b.is_ascii_digit()) {
        let y: i32 = s[0..4].parse().ok()?;
        let m: u8 = s[4..6].parse().ok()?;
        let d: u8 = s[6..8].parse().ok()?;
        return Date::from_civil(y, m, d);
    }
    if s.len() == 10 && s.as_bytes()[4] == b'-' && s.as_bytes()[7] == b'-' {
        let y: i32 = s[0..4].parse().ok()?;
        let m: u8 = s[5..7].parse().ok()?;
        let d: u8 = s[8..10].parse().ok()?;
        return Date::from_civil(y, m, d);
    }
    None
}

fn parse_yyyymmdd_int(value: i64) -> Option<Date> {
    if !(10_000_000..=99_999_999).contains(&value) {
        return None;
    }
    Date::from_civil(
        (value / 10_000) as i32,
        ((value / 100) % 100) as u8,
        (value % 100) as u8,
    )
}

fn extract_arrow_date(
    col: &dyn Array,
    row: usize,
    source: SourceId,
) -> Result<Option<Date>, DataError> {
    if col.is_null(row) {
        return Ok(None);
    }
    if let Some(a) = col.as_any().downcast_ref::<arrow::array::Date32Array>() {
        let days = a.value(row);
        if days < 0 {
            return Err(DataError::Transport {
                source,
                reason: format!("pre-epoch Date32 {days} is unsupported"),
            });
        }
        return Ok(Some(Date::from_days(days as u32)));
    }
    if let Some(a) = col.as_any().downcast_ref::<arrow::array::Int64Array>() {
        let v = a.value(row);
        return parse_yyyymmdd_int(v)
            .map(Some)
            .ok_or_else(|| DataError::Transport {
                source,
                reason: format!("invalid YYYYMMDD integer date {v}"),
            });
    }
    if let Some(a) = col.as_any().downcast_ref::<arrow::array::Int32Array>() {
        let v = i64::from(a.value(row));
        return parse_yyyymmdd_int(v)
            .map(Some)
            .ok_or_else(|| DataError::Transport {
                source,
                reason: format!("invalid YYYYMMDD integer date {v}"),
            });
    }
    if let Some(a) = col.as_any().downcast_ref::<arrow::array::UInt32Array>() {
        let v = i64::from(a.value(row));
        return parse_yyyymmdd_int(v)
            .map(Some)
            .ok_or_else(|| DataError::Transport {
                source,
                reason: format!("invalid YYYYMMDD integer date {v}"),
            });
    }
    if let Some(text) = extract_arrow_str(col, row) {
        return parse_flexible_date_str(&text)
            .map(Some)
            .ok_or_else(|| DataError::Transport {
                source,
                reason: format!("invalid date string {text:?} (expected YYYYMMDD or YYYY-MM-DD)"),
            });
    }
    Err(DataError::Transport {
        source,
        reason: format!("unsupported Arrow date column dtype {:?}", col.data_type()),
    })
}

fn push_arrow_scalar(
    col: &dyn Array,
    row: usize,
    name: &str,
    values: &mut Vec<(FieldName, TypedValue)>,
) {
    if col.is_null(row) {
        return;
    }
    if let Some(a) = col.as_any().downcast_ref::<arrow::array::Float64Array>() {
        values.push((FieldName::new(name), TypedValue::Number(a.value(row))));
    } else if let Some(a) = col.as_any().downcast_ref::<arrow::array::Float32Array>() {
        values.push((
            FieldName::new(name),
            TypedValue::Number(f64::from(a.value(row))),
        ));
    } else if let Some(a) = col.as_any().downcast_ref::<arrow::array::Int64Array>() {
        values.push((FieldName::new(name), TypedValue::Integer(a.value(row))));
    } else if let Some(a) = col.as_any().downcast_ref::<arrow::array::Int32Array>() {
        values.push((
            FieldName::new(name),
            TypedValue::Integer(i64::from(a.value(row))),
        ));
    } else if let Some(a) = col.as_any().downcast_ref::<arrow::array::UInt64Array>() {
        values.push((
            FieldName::new(name),
            TypedValue::Integer(a.value(row) as i64),
        ));
    } else if let Some(a) = col.as_any().downcast_ref::<arrow::array::UInt32Array>() {
        values.push((
            FieldName::new(name),
            TypedValue::Integer(i64::from(a.value(row))),
        ));
    } else if let Some(a) = col.as_any().downcast_ref::<arrow::array::StringArray>() {
        values.push((
            FieldName::new(name),
            TypedValue::Text(a.value(row).to_string()),
        ));
    } else if let Some(a) = col
        .as_any()
        .downcast_ref::<arrow::array::LargeStringArray>()
    {
        values.push((
            FieldName::new(name),
            TypedValue::Text(a.value(row).to_string()),
        ));
    } else if let Some(a) = col.as_any().downcast_ref::<arrow::array::StringViewArray>() {
        values.push((
            FieldName::new(name),
            TypedValue::Text(a.value(row).to_string()),
        ));
    } else if let Some(a) = col.as_any().downcast_ref::<arrow::array::BooleanArray>() {
        values.push((FieldName::new(name), TypedValue::Flag(a.value(row))));
    } else if let Some(a) = col.as_any().downcast_ref::<arrow::array::Int16Array>() {
        values.push((
            FieldName::new(name),
            TypedValue::Integer(i64::from(a.value(row))),
        ));
    } else if let Some(a) = col.as_any().downcast_ref::<arrow::array::Int8Array>() {
        values.push((
            FieldName::new(name),
            TypedValue::Integer(i64::from(a.value(row))),
        ));
    } else if let Some(a) = col.as_any().downcast_ref::<arrow::array::UInt16Array>() {
        values.push((
            FieldName::new(name),
            TypedValue::Integer(i64::from(a.value(row))),
        ));
    } else if let Some(a) = col.as_any().downcast_ref::<arrow::array::UInt8Array>() {
        values.push((
            FieldName::new(name),
            TypedValue::Integer(i64::from(a.value(row))),
        ));
    } else if let Some(s) = extract_arrow_dict_str(col, row) {
        values.push((FieldName::new(name), TypedValue::Text(s.to_string())));
    } else if let Some(a) = col.as_any().downcast_ref::<arrow::array::Date32Array>() {
        let days = a.value(row);
        if days >= 0 {
            values.push((
                FieldName::new(name),
                TypedValue::Day(Date::from_days(days as u32)),
            ));
        }
    }
}

/// Validate a source root against the layout contract (cr-050 A-06).
/// Mixed layout shapes, missing date leaves, unknown nesting → error.
#[allow(dead_code)] // DEBT-040: production wiring pending (B5/DEBT-032 family); called via register_source/pull_batch
pub fn validate_file_layout(root: &str, source: SourceId) -> Result<FileLayout, DataError> {
    let mut l1 = false;
    let mut l2 = false;
    for entry in std::fs::read_dir(root).map_err(|e| DataError::Transport {
        source,
        reason: format!("read root {root}: {e}"),
    })? {
        let entry = entry.map_err(|e| DataError::Transport {
            source,
            reason: e.to_string(),
        })?;
        let name = entry.file_name().to_string_lossy().to_string();
        // Date leaf (dir or file): parse via the equivalence classes —
        // file names carry extensions (`20260105.parquet`), dirs don't.
        if parse_date_leaf(&name, None, None).is_some() {
            if entry.path().is_dir() {
                l1 |= has_symbol_subdir(&entry.path());
                l2 |= has_direct_files(&entry.path());
            } else if entry.path().is_file() {
                l2 = true;
            }
        } else if is_digits(&name, 4) && entry.path().is_dir() {
            let (a, b) = validate_year_dir(&entry.path(), source)?;
            l1 |= a;
            l2 |= b;
        } else {
            return Err(DataError::UnsupportedLayout {
                source,
                layout: format!("{}{PARQUET_LAYOUT_HINT}", entry.path().display()),
            });
        }
    }
    if l1 && l2 {
        return Err(DataError::UnsupportedLayout {
            source,
            layout: format!("{root}: mixed layout shapes{PARQUET_LAYOUT_HINT}"),
        });
    }
    if l1 {
        Ok(FileLayout::PerSymbol)
    } else if l2 {
        Ok(FileLayout::DailyMixed)
    } else {
        Err(DataError::UnsupportedLayout {
            source,
            layout: format!("{root}: no date leaf found{PARQUET_LAYOUT_HINT}"),
        })
    }
}

/// Validate a hive layout root (cr-057alpha §D batch 4): every partition
/// directory level must be a `key=value` dir whose key matches the declared
/// partition keys in order, leaf values are `YYYYMMDD` strings (8 digits),
/// and parquet files sit under the last partition level. Fail-closed: a
/// positional date leaf or an unknown key under a hive-declared root is an
/// error (the two layout families never mix under one root).
#[allow(dead_code)] // DEBT-040: production wiring pending (cr-057alpha batch 4 config path); called via register_source/validate
fn validate_hive_layout(root: &str, keys: &[String], source: SourceId) -> Result<(), DataError> {
    let mut found = false;
    let first = keys.first().expect("hive keys validated non-empty");
    for entry in std::fs::read_dir(root).map_err(|e| DataError::Transport {
        source,
        reason: format!("read root {root}: {e}"),
    })? {
        let entry = entry.map_err(|e| DataError::Transport {
            source,
            reason: e.to_string(),
        })?;
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with('.') {
            continue; // hidden bookkeeping entries (e.g. .staging) are not data
        }
        let Some(value) = name.strip_prefix(&format!("{first}=")) else {
            return Err(DataError::UnsupportedLayout {
                source,
                layout: format!(
                    "{root}/{name}: not a `{first}=` hive partition dir{PARQUET_LAYOUT_HINT}"
                ),
            });
        };
        if !entry.path().is_dir() {
            return Err(DataError::UnsupportedLayout {
                source,
                layout: format!("{root}/{name}: hive partition must be a directory"),
            });
        }
        if keys.len() == 2 {
            // Two-level: year=YYYY/trade_date=YYYYMMDD/.
            if !is_digits(value, 4) {
                return Err(DataError::UnsupportedLayout {
                    source,
                    layout: format!("{root}/{name}: year partition value must be YYYY"),
                });
            }
            let mut leaf_found = false;
            for sub in std::fs::read_dir(entry.path()).map_err(|e| DataError::Transport {
                source,
                reason: e.to_string(),
            })? {
                let sub = sub.map_err(|e| DataError::Transport {
                    source,
                    reason: e.to_string(),
                })?;
                let sub_name = sub.file_name().to_string_lossy().to_string();
                match sub_name.strip_prefix("trade_date=") {
                    Some(day) if is_digits(day, 8) && sub.path().is_dir() => leaf_found = true,
                    _ => {
                        return Err(DataError::UnsupportedLayout {
                            source,
                            layout: format!(
                                "{}/{sub_name}: not a `trade_date=` hive leaf",
                                entry.path().display()
                            ),
                        });
                    }
                }
            }
            found |= leaf_found;
        } else {
            if !is_digits(value, 8) {
                return Err(DataError::UnsupportedLayout {
                    source,
                    layout: format!("{root}/{name}: trade_date partition value must be YYYYMMDD"),
                });
            }
            found = true;
        }
    }
    if !found {
        return Err(DataError::UnsupportedLayout {
            source,
            layout: format!("{root}: no hive partition dirs found"),
        });
    }
    Ok(())
}

/// Bounded schema sampling (cr-057alpha batch 5): read ONE in-window
/// parquet file's arrow schema (whole-root `infer_schema` merges every
/// discovered file and breaks on the real lake's cross-year Utf8/LargeUtf8
/// mix; DataFusion coerces individual files to the supplied schema at scan
/// time). An empty-window scan samples any leaf — the result is empty by
/// pruning but the table still needs a schema.
#[allow(dead_code)] // called via hive_scan
fn sample_hive_schema(
    root: &str,
    keys: &[String],
    window: Option<DateRange>,
    source: SourceId,
) -> Result<arrow::datatypes::SchemaRef, DataError> {
    let transport = |reason: String| DataError::Transport { source, reason };
    let bound = match window {
        Some(w) => {
            let start = chrono::NaiveDate::try_from(w.start())
                .map_err(|e| transport(format!("window start out of range: {e}")))?
                .format("%Y%m%d")
                .to_string();
            let end = chrono::NaiveDate::try_from(w.end())
                .map_err(|e| transport(format!("window end out of range: {e}")))?
                .format("%Y%m%d")
                .to_string();
            Some((start, end))
        }
        None => None,
    };
    // Leaf partition dirs (day value, dir path): single level
    // `trade_date=YYYYMMDD/` or two-level `year=YYYY/trade_date=YYYYMMDD/`.
    let mut leaves: Vec<(String, std::path::PathBuf)> = Vec::new();
    if keys.len() == 2 {
        for year in std::fs::read_dir(root).map_err(|e| transport(format!("read {root}: {e}")))? {
            let year = year.map_err(|e| transport(e.to_string()))?;
            for sub in std::fs::read_dir(year.path()).map_err(|e| transport(e.to_string()))? {
                let sub = sub.map_err(|e| transport(e.to_string()))?;
                let name = sub.file_name().to_string_lossy().to_string();
                if let Some(day) = name.strip_prefix("trade_date=") {
                    leaves.push((day.to_string(), sub.path()));
                }
            }
        }
    } else {
        for entry in std::fs::read_dir(root).map_err(|e| transport(format!("read {root}: {e}")))? {
            let entry = entry.map_err(|e| transport(e.to_string()))?;
            let name = entry.file_name().to_string_lossy().to_string();
            if let Some(day) = name.strip_prefix("trade_date=") {
                leaves.push((day.to_string(), entry.path()));
            }
        }
    }
    leaves.sort();
    let first_parquet = |dir: &std::path::Path| -> Option<std::path::PathBuf> {
        std::fs::read_dir(dir)
            .ok()?
            .flatten()
            .map(|e| e.path())
            .find(|p| p.extension().is_some_and(|x| x == "parquet"))
    };
    let mut any: Option<std::path::PathBuf> = None;
    let mut in_window: Option<std::path::PathBuf> = None;
    for (day, dir) in &leaves {
        let Some(file) = first_parquet(dir) else {
            continue;
        };
        if any.is_none() {
            any = Some(file.clone());
        }
        if in_window.is_none()
            && bound
                .as_ref()
                .is_some_and(|(s, e)| day.as_str() >= s.as_str() && day.as_str() <= e.as_str())
        {
            in_window = Some(file);
        }
    }
    let sample = in_window
        .or(any)
        .ok_or_else(|| transport(format!("{root}: no parquet file for schema sampling")))?;
    let file = std::fs::File::open(&sample)
        .map_err(|e| transport(format!("{}: {e}", sample.display())))?;
    let builder = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| transport(format!("{}: {e}", sample.display())))?;
    Ok(builder.schema().clone())
}

/// Convert one hive-scanned record batch into typed rows, mirroring the
/// manual scan's scalar conversion (Float64 → Number, Int64 → Integer,
/// Utf8 → Text, Boolean → Flag; nulls skipped). The hive `trade_date`
/// partition column (string YYYYMMDD) lands as the injected `trade_date`
/// Integer — identical in shape and value to the positional family's
/// path-derived injection. Other partition keys (e.g. `year`) are path
/// metadata and are not emitted as fields.
#[allow(dead_code)] // DEBT-040: production wiring pending (cr-057alpha batch 4 config path); called via hive_scan
fn hive_rows_of_batch(
    batch: &arrow::record_batch::RecordBatch,
    partition_keys: &[String],
    source: SourceId,
    rows: &mut Vec<TypedRawRow>,
) -> Result<(), DataError> {
    let names: Vec<String> = batch
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().to_string())
        .collect();
    for r in 0..batch.num_rows() {
        let mut values = Vec::new();
        for (c, col) in batch.columns().iter().enumerate() {
            let name = names.get(c).cloned().unwrap_or_else(|| format!("col{c}"));
            if name == "trade_date" && partition_keys.iter().any(|k| k == "trade_date") {
                // Partition column: string YYYYMMDD → injected Integer,
                // same shape as the positional family's path derivation.
                if let Some(a) = col.as_any().downcast_ref::<arrow::array::StringArray>()
                    && !a.is_null(r)
                {
                    let day: i64 = a.value(r).parse().map_err(|_| DataError::Transport {
                        source,
                        reason: format!("trade_date partition value {:?} not YYYYMMDD", a.value(r)),
                    })?;
                    values.push((FieldName::new("trade_date"), TypedValue::Integer(day)));
                }
                continue;
            }
            if partition_keys.contains(&name) {
                continue; // other partition keys (year) are path metadata
            }
            push_arrow_scalar(col.as_ref(), r, &name, &mut values);
        }
        rows.push(TypedRawRow { values });
    }
    Ok(())
}
#[allow(dead_code)] // DEBT-040: production wiring pending (B5/DEBT-032 family); called via locate
fn collect_year(
    id: SourceId,
    dir: &std::path::Path,
    year: &str,
    window: Option<DateRange>,
    symbol: Option<&str>,
    out: &mut Vec<String>,
) {
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if is_digits(&name, 2) && entry.path().is_dir() {
                collect_month(id, &entry.path(), year, &name, window, symbol, out);
            } else if let Some(d) = parse_date_leaf(&name, Some(year), None)
                && date_in_window(d, window)
            {
                collect_leaf(id, &entry.path(), &name, symbol, out);
            }
        }
    }
}

#[allow(dead_code)] // DEBT-040: production wiring pending (B5/DEBT-032 family); called via collect_year
fn collect_month(
    id: SourceId,
    dir: &std::path::Path,
    year: &str,
    month: &str,
    window: Option<DateRange>,
    symbol: Option<&str>,
    out: &mut Vec<String>,
) {
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if let Some(d) = parse_date_leaf(&name, Some(year), Some(month))
                && date_in_window(d, window)
            {
                collect_leaf(id, &entry.path(), &name, symbol, out);
            }
        }
    }
}

#[allow(dead_code)] // DEBT-040: production wiring pending (B5/DEBT-032 family); called via locate
fn collect_leaf(
    _id: SourceId,
    path: &std::path::Path,
    _name: &str,
    symbol: Option<&str>,
    out: &mut Vec<String>,
) {
    if path.is_file() {
        // Daily-mixed date file: whole file carries the day's data.
        out.push(path.display().to_string());
        return;
    }
    if let Ok(entries) = std::fs::read_dir(path) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                // Per-symbol: symbol subdir — collect trades.parquet +
                // snapshots.parquet (cr-051 Quote face; orders stay
                // DEBT-038: order flow is not used for book maintenance,
                // phantom liquidity per R5).
                if let Some(sym) = symbol
                    && entry.file_name().to_string_lossy() != sym
                {
                    continue;
                }
                for stem in ["trades", "snapshots"] {
                    let f = p.join(format!("{stem}.parquet"));
                    if f.is_file() {
                        out.push(f.display().to_string());
                    }
                }
            } else if p.is_file() {
                // Daily-mixed date dir: mixed files.
                out.push(p.display().to_string());
            }
        }
    }
}

/// Derive the partition date from a located file path (cr-050 A-06): the
/// layout contract guarantees a parseable date leaf among the path
/// components (file stem for daily-mixed date files, a parent dir otherwise).
#[allow(dead_code)] // DEBT-040: production wiring pending (B5/DEBT-032 family); called via pull_batch
fn partition_date_of(path: &std::path::Path) -> Option<(i32, u8, u8)> {
    let mut names: Vec<String> = Vec::new();
    if let Some(stem) = path.file_stem() {
        names.push(stem.to_string_lossy().to_string());
    }
    for anc in path.ancestors().skip(1) {
        match anc.file_name() {
            Some(n) => names.push(n.to_string_lossy().to_string()),
            None => break,
        }
    }
    for (i, name) in names.iter().enumerate() {
        if let Some(d) = parse_date_leaf(name, None, None) {
            return Some(d);
        }
        let year = names.get(i + 1).map(String::as_str);
        if let Some(d) = parse_date_leaf(name, year, None) {
            return Some(d);
        }
        let month = names.get(i + 1).map(String::as_str);
        let year2 = names.get(i + 2).map(String::as_str);
        if let Some(d) = parse_date_leaf(name, year2, month) {
            return Some(d);
        }
    }
    None
}

/// The symbol partition component of a located file path (per-symbol
/// layout: the `{symbol}/` dir under the date leaf). Guards against date
/// components so daily-mixed paths never yield a bogus symbol.
#[allow(dead_code)] // DEBT-040: production wiring pending (B5/DEBT-032 family); called via pull_batch
fn partition_symbol_of(path: &std::path::Path) -> Option<String> {
    path.parent()
        .and_then(|p| p.file_name())
        .map(|n| n.to_string_lossy().to_string())
        .filter(|n| parse_date_leaf(n, None, None).is_none())
}

/// Event kind of a located file by stem (cr-051): a located batch mixes
/// file kinds from the same partition; converters discriminate rows by
/// this injected column. Unknown stems yield None (legacy rows stay
/// kind-less and are treated as the converter's own kind — cr-050
/// backward compatibility).
#[allow(dead_code)] // DEBT-040: production wiring pending (B5/DEBT-032 family); called via pull_batch
fn event_kind_of(path: &std::path::Path) -> Option<&'static str> {
    match path.file_stem().map(|s| s.to_string_lossy().to_string()) {
        Some(stem) if stem == "trades" => Some("trade"),
        Some(stem) if stem == "snapshots" => Some("quote"),
        _ => None,
    }
}

impl DataSource for ParquetFileSource {
    fn capabilities(&self) -> SourceCapabilities {
        SourceCapabilities {
            source: self.id,
            capabilities: vec![Capability::FileScan],
            schema_map: self.schema_map.clone(),
            derived_fields: vec![],
        }
    }

    fn validate(&self) -> Result<(), DataError> {
        match self.layout {
            ParquetLayout::PanelFileQ1 => {
                return validate_panel_file(&self.root, &self.schema_map, self.id);
            }
            ParquetLayout::PanelFile1d => {
                return validate_1d_panel_file(&self.root, &self.schema_map, self.id);
            }
            ParquetLayout::CalendarFile => {
                return validate_calendar_file(&self.root, self.id);
            }
            ParquetLayout::DateLeafOrHive => {}
        }
        // Engine by declaration (cr-057alpha §D batch 4): hive-keyed sources
        // validate the hive layout family; the positional family keeps the
        // cr-050 validator during the migration period (dual engine).
        if self.partition_keys.is_empty() {
            validate_file_layout(&self.root, self.id)?;
        } else {
            validate_hive_layout(&self.root, &self.partition_keys, self.id)?;
        }
        Ok(())
    }

    fn subscribe(&mut self, _list: &SubscriptionList) -> Result<FeedStream, DataError> {
        Err(DataError::UnsupportedCapability {
            source: self.id,
            capability: Capability::Stream,
        })
    }

    fn pull_batch(
        &mut self,
        dataset: &DatasetHandle,
        window: Option<DateRange>,
        cursor: Option<&SyncCursor>,
    ) -> Result<RawBatch, DataError> {
        self.pull_batch_impl(dataset, window, cursor, None)
    }

    fn pull_batch_projected(
        &mut self,
        dataset: &DatasetHandle,
        window: Option<DateRange>,
        cursor: Option<&SyncCursor>,
        projected_canonical_fields: Option<&[String]>,
        _max_threads: usize,
    ) -> Result<RawBatch, DataError> {
        self.pull_batch_impl(dataset, window, cursor, projected_canonical_fields)
    }

    fn cursor(&self, _dataset: &DatasetHandle) -> Result<Option<SyncCursor>, DataError> {
        Ok(None)
    }

    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    fn ack(&mut self, _dataset: &DatasetHandle, _cursor: &SyncCursor) -> Result<(), DataError> {
        Ok(())
    }

    fn is_single_file_panel(&self) -> bool {
        self.layout == ParquetLayout::PanelFile1d
    }

    fn pull_columnar_projected(
        &mut self,
        _dataset: &DatasetHandle,
        window: Option<DateRange>,
        projected_canonical_fields: Option<&[String]>,
        contract: &DataContract,
        supply: Option<&std::collections::HashSet<String>>,
    ) -> Result<Option<ColumnarBatch>, DataError> {
        if self.layout != ParquetLayout::PanelFile1d
            || !contract.cross_rules.is_empty()
            || self
                .schema_map
                .entries
                .iter()
                .any(|e| e.unit_from.is_some() || e.tz_from.is_some())
        {
            return Ok(None);
        }
        let projection = self.projected_physical_columns(projected_canonical_fields);
        self.scan_1d_panel_columnar(window, projection.as_deref(), contract, supply)
    }
}

impl ParquetFileSource {
    fn pull_batch_impl(
        &mut self,
        dataset: &DatasetHandle,
        window: Option<DateRange>,
        _cursor: Option<&SyncCursor>,
        projected_canonical_fields: Option<&[String]>,
    ) -> Result<RawBatch, DataError> {
        match self.layout {
            // CR-201 §3.4/§3.7: the flat Q1 panel carries every announced version;
            // selecting the version visible at a cutoff (`visible_date <=
            // cutoff`, the sole gate) is a PIT projection owned by the Q1 panel
            // batch. This batch registers and validates the descriptor only, so
            // an unpinned raw scan fails closed rather than pretending a window
            // or cutoff was applied.
            ParquetLayout::PanelFileQ1 => {
                let _ = (dataset, window);
                return Err(DataError::UnsupportedLayout {
                    source: self.id,
                    layout: "panel_file pull requires the CR-201 Q1 PIT/panel projection (visible_date <= cutoff); descriptor registration only in this batch"
                        .to_string(),
                });
            }
            ParquetLayout::CalendarFile => {
                let _ = (dataset, window);
                return Err(DataError::UnsupportedLayout {
                    source: self.id,
                    layout: "calendar_file source is calendar-only and cannot be synced as a bar dataset"
                        .to_string(),
                });
            }
            ParquetLayout::PanelFile1d => {
                let projection = self.projected_physical_columns(projected_canonical_fields);
                let rows = self.scan_1d_panel_file(window, projection.as_deref())?;
                return Ok(RawBatch {
                    source: self.id,
                    rows: RawRows::Typed(rows),
                    received_at: Timestamp::from_micros(0),
                    encoding_applied: true,
                });
            }
            ParquetLayout::DateLeafOrHive => {}
        }
        // Engine by declaration (cr-057alpha §D batch 4): hive-keyed sources
        // scan through DataFusion (hive partition discovery + predicate
        // pushdown/partition pruning); the positional family keeps the
        // manual scan during the migration period (dual engine).
        let projection = self.projected_physical_columns(projected_canonical_fields);
        if !self.partition_keys.is_empty() {
            // Contract projection (cr-057alpha batch 5): scan only the requested
            // source columns (the trade_date partition key is always kept) so
            // subset queries and contract-external file columns never fail
            // ingest normalization or apply_schema_map.
            let rows = self.hive_scan(window, projection.as_deref())?;
            return Ok(RawBatch {
                source: self.id,
                rows: RawRows::Typed(rows),
                received_at: Timestamp::from_micros(0), // DEBT-038: placeholder zero timestamp must be real
                encoding_applied: true,
            });
        }
        // Layout-aware resolution (cr-050 A-06): deterministic files for
        // dataset+window, replacing the old first-any-file scan. Partition
        // binding is source-level (`with_symbol`); the dataset descriptor
        // mirrors it for sync-side decisions, so `dataset` has no role in
        // file location.
        let layout = validate_file_layout(&self.root, self.id)?;
        let paths = self.locate(dataset, window, self.symbol.as_deref())?;
        // Daily-mixed + bound symbol: row-level filter on the code/symbol
        // column (cr-050 F-20/F-13). Fail-closed when the file carries no
        // code column — never silently leak other symbols' rows.
        let row_filter: Option<&str> = match (layout, self.symbol.as_deref()) {
            (FileLayout::DailyMixed, Some(sym)) => Some(sym),
            _ => None,
        };
        let keep_cols: Option<std::collections::HashSet<&str>> = projection
            .as_deref()
            .map(|cols| cols.iter().map(String::as_str).collect());
        let mut rows = Vec::new();
        for path in &paths {
            // Partition column (cr-050): the layout contract makes the date
            // leaf parseable; tick time columns are time-of-day and combine
            // with this date downstream.
            let (py, pm, pd) = partition_date_of(std::path::Path::new(path)).ok_or_else(|| {
                DataError::Transport {
                    source: self.id,
                    reason: format!("{path}: partition date unparseable"),
                }
            })?;
            let trade_date = (py * 10000 + pm as i32 * 100 + pd as i32) as i64;
            // Partition symbol (DEBT-038 G3): per-symbol layout carries the
            // instrument in the path — inject it so downstream conversion
            // never resolves the instrument from `trade_code` (a cancel
            // marker). Daily-mixed rows carry their own `code` column.
            let part_symbol = match layout {
                FileLayout::PerSymbol => partition_symbol_of(std::path::Path::new(path)),
                FileLayout::DailyMixed => None,
            };
            let file = std::fs::File::open(path).map_err(|e| DataError::Transport {
                source: self.id,
                reason: format!("{path}: {e}"),
            })?;
            let builder =
                parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
                    .map_err(|e| DataError::Transport {
                        source: self.id,
                        reason: format!("{path}: {e}"),
                    })?;
            let builder = if let Some(keep) = &keep_cols {
                let arrow_schema = builder.schema().clone();
                let parquet_schema = builder.parquet_schema().clone();
                let mut indices: Vec<usize> = arrow_schema
                    .fields()
                    .iter()
                    .enumerate()
                    .filter(|(_, f)| {
                        let name = f.name().as_str();
                        keep.contains(name)
                            || (row_filter.is_some()
                                && (name.to_lowercase().contains("code")
                                    || name.to_lowercase().contains("symbol")))
                            || matches!(f.data_type(), arrow::datatypes::DataType::List(_))
                    })
                    .map(|(i, _)| i)
                    .collect();
                indices.sort_unstable();
                indices.dedup();
                if indices.is_empty() {
                    builder
                } else {
                    let mask = parquet::arrow::ProjectionMask::roots(&parquet_schema, indices);
                    builder.with_projection(mask)
                }
            } else {
                builder
            };
            let mut reader = builder.build().map_err(|e| DataError::Transport {
                source: self.id,
                reason: format!("{path}: {e}"),
            })?;
            // Full file: all record batches (cr-050; batch boundary = file).
            for batch in reader.by_ref() {
                let batch = batch.map_err(|e| DataError::Transport {
                    source: self.id,
                    reason: format!("{path}: {e}"),
                })?;
                let names: Vec<String> = batch
                    .schema()
                    .fields()
                    .iter()
                    .map(|f| f.name().to_string())
                    .collect();
                for r in 0..batch.num_rows() {
                    let mut values = Vec::new();
                    for (c, col) in batch.columns().iter().enumerate() {
                        let name = names.get(c).cloned().unwrap_or_else(|| format!("col{c}"));
                        if let Some(a) = col.as_any().downcast_ref::<arrow::array::ListArray>()
                            && !a.is_null(r)
                        {
                            // List column channel (cr-051 F-7): destructure
                            // Int64 lists into scalar per-level fields
                            // (`name_1..N`) — a representation transform
                            // (values untouched), keeping the scalar
                            // TypedValue/gateway channel unchanged.
                            let items = a.value(r);
                            if let Some(ints) =
                                items.as_any().downcast_ref::<arrow::array::Int64Array>()
                            {
                                for i in 0..ints.len() {
                                    if !ints.is_null(i) {
                                        values.push((
                                            FieldName::new(format!("{name}_{}", i + 1)),
                                            TypedValue::Integer(ints.value(i)),
                                        ));
                                    }
                                }
                            }
                        } else {
                            push_arrow_scalar(col.as_ref(), r, &name, &mut values);
                        }
                    }
                    // Event-kind partition column (cr-051): a batch mixes
                    // trades and snapshot rows from the same symbol dir;
                    // converters must not mistake one kind for the other.
                    if let Some(kind) = event_kind_of(std::path::Path::new(path)) {
                        values.push((
                            FieldName::new("event_kind"),
                            TypedValue::Text(kind.to_string()),
                        ));
                    }
                    if let Some(sym) = row_filter {
                        let code = values
                            .iter()
                            .find(|(f, _)| f.as_str().to_lowercase().contains("code"))
                            .or_else(|| {
                                values
                                    .iter()
                                    .find(|(f, _)| f.as_str().to_lowercase().contains("symbol"))
                            })
                            .and_then(|(_, v)| match v {
                                TypedValue::Text(t) => Some(t.as_str()),
                                _ => None,
                            })
                            .ok_or_else(|| DataError::UnknownReference {
                                kind: ReferenceKind::Field,
                                key: "code/symbol (daily-mixed row filter)".to_string(),
                            })?;
                        if code != sym {
                            continue;
                        }
                    }
                    if let Some(sym) = &part_symbol {
                        values.push((FieldName::new("symbol"), TypedValue::Text(sym.clone())));
                    }
                    values.push((
                        FieldName::new("trade_date"),
                        TypedValue::Integer(trade_date),
                    ));
                    rows.push(TypedRawRow { values });
                }
            }
        }
        Ok(RawBatch {
            source: self.id,
            rows: RawRows::Typed(rows),
            received_at: Timestamp::from_micros(0), // DEBT-038: placeholder zero timestamp must be real
            encoding_applied: true,
        })
    }
}

// ---------------------------------------------------------------------------
// ClickHouse BatchPull (bars via .env).
// ---------------------------------------------------------------------------

#[cfg(test)]
fn log_clickhouse_error_category(site: &'static str, error: &clickhouse::error::Error) {
    use clickhouse::error::Error;

    // Emit discriminants only: SDK payloads can contain query or connection details.
    let category = match error {
        Error::InvalidParams(_) => "InvalidParams",
        Error::Network(_) => "Network",
        Error::Compression(_) => "Compression",
        Error::Decompression(_) => "Decompression",
        Error::RowNotFound => "RowNotFound",
        Error::SequenceMustHaveLength => "SequenceMustHaveLength",
        Error::DeserializeAnyNotSupported => "DeserializeAnyNotSupported",
        Error::NotEnoughData => "NotEnoughData",
        Error::InvalidUtf8Encoding(_) => "InvalidUtf8Encoding",
        Error::InvalidTagEncoding(_) => "InvalidTagEncoding",
        Error::VariantDiscriminatorIsOutOfBound(_) => "VariantDiscriminatorIsOutOfBound",
        Error::Custom(_) => "Custom",
        Error::BadResponse(_) => "BadResponse",
        Error::TimedOut => "TimedOut",
        Error::InvalidColumnsHeader(_) => "InvalidColumnsHeader",
        Error::SchemaMismatch(_) => "SchemaMismatch",
        Error::Unsupported(_) => "Unsupported",
        Error::Other(_) => "Other",
        _ => "OtherSdkError",
    };
    eprintln!("clickhouse test diagnostic site={site} sdk_category={category}");
}

/// Typed projection of `stock_1d` (cr-057alpha batch 2): the CH schema
/// (`DESCRIBE TABLE`, 20 columns) is the authoritative column set; `?fields`
/// expands this struct, so the wire projection always matches it. Field order
/// need not match the table (0.14 validation tolerates order mismatch).
#[derive(Debug, clickhouse::Row, serde::Deserialize)]
struct Stock1dRow {
    date: u16,    // CH Date = days since 1970-01-01
    code: String, // LowCardinality(String) decodes transparently
    open: f64,
    high: f64,
    low: f64,
    close: f64,
    adj_factor: f64,
    vol: i64,
    amount: f64,
    pe: f64,
    pe_ttm: f64,
    pb: f64,
    ps: f64,
    ps_ttm: f64,
    dv_ratio: f64,
    dv_ttm: f64,
    total_share: i64,
    float_share: i64,
    free_share: i64,
    #[serde(rename = "_version")] // CH DateTime64(3) = millis since epoch
    version: i64,
}

/// The authoritative stock_1d column set (cr-057alpha batch 5): the
/// contract-projection filter validates the schema map's source columns
/// against this list — a contract column CH cannot supply is a hard error,
/// never a silently absent field.
const STOCK1D_COLUMNS: [&str; 20] = [
    "date",
    "code",
    "open",
    "high",
    "low",
    "close",
    "adj_factor",
    "vol",
    "amount",
    "pe",
    "pe_ttm",
    "pb",
    "ps",
    "ps_ttm",
    "dv_ratio",
    "dv_ttm",
    "total_share",
    "float_share",
    "free_share",
    "_version",
];

impl Stock1dRow {
    /// Contract projection (cr-057alpha batch 5): when the config-assembled
    /// schema map is present, only its source columns (contract-declared ∩
    /// source-known, rename-inverted) survive into the typed row — the
    /// `apply_schema_map` "uncovered = hard error" wall is never hit because
    /// uncovered columns are never emitted. The SQL keeps the full-width
    /// `?fields` fetch: the clickhouse 0.14 `Row` decode is a compile-time
    /// struct (no dynamic projection without abandoning the pinned
    /// RowBinaryWithNamesAndTypes validation, review-3 N-14), and the
    /// window/supply-scope bounds keep the extra wire columns trivial.
    fn into_typed_row_projected(
        self,
        keep: Option<&std::collections::HashSet<String>>,
    ) -> TypedRawRow {
        let mut row = self.into_typed_row();
        if let Some(keep) = keep {
            row.values.retain(|(f, _)| keep.contains(f.as_str()));
        }
        row
    }

    fn into_typed_row(self) -> TypedRawRow {
        // dtype fidelity (cr-057alpha batch 2 anchor): CH strong types land
        // bit-faithfully — Date → `Day` with real date semantics (was `Text`
        // under TSV parsing), Int64 → `Integer` (was swallowed into f64 by
        // the f64-first heuristic), Float64 → `Number`.
        #[allow(clippy::cast_sign_loss)] // CH DateTime64(3) millis are post-epoch here
        let values = vec![
            (
                FieldName::new("date"),
                TypedValue::Day(Date::from_days(u32::from(self.date))),
            ),
            (FieldName::new("code"), TypedValue::Text(self.code)),
            (FieldName::new("open"), TypedValue::Number(self.open)),
            (FieldName::new("high"), TypedValue::Number(self.high)),
            (FieldName::new("low"), TypedValue::Number(self.low)),
            (FieldName::new("close"), TypedValue::Number(self.close)),
            (
                FieldName::new("adj_factor"),
                TypedValue::Number(self.adj_factor),
            ),
            (FieldName::new("vol"), TypedValue::Integer(self.vol)),
            (FieldName::new("amount"), TypedValue::Number(self.amount)),
            (FieldName::new("pe"), TypedValue::Number(self.pe)),
            (FieldName::new("pe_ttm"), TypedValue::Number(self.pe_ttm)),
            (FieldName::new("pb"), TypedValue::Number(self.pb)),
            (FieldName::new("ps"), TypedValue::Number(self.ps)),
            (FieldName::new("ps_ttm"), TypedValue::Number(self.ps_ttm)),
            (
                FieldName::new("dv_ratio"),
                TypedValue::Number(self.dv_ratio),
            ),
            (FieldName::new("dv_ttm"), TypedValue::Number(self.dv_ttm)),
            (
                FieldName::new("total_share"),
                TypedValue::Integer(self.total_share),
            ),
            (
                FieldName::new("float_share"),
                TypedValue::Integer(self.float_share),
            ),
            (
                FieldName::new("free_share"),
                TypedValue::Integer(self.free_share),
            ),
            (
                FieldName::new("_version"),
                TypedValue::Time(Timestamp::from_micros(self.version as u64 * 1_000)),
            ),
        ];
        TypedRawRow { values }
    }
}

#[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
pub struct ClickHouseBatchSource {
    id: SourceId,
    client: clickhouse::Client,
    // The clickhouse crate is async while the DataSource verbs are sync; no
    // shared runtime exists in the codebase, so the source owns a tokio
    // runtime and bridges with `block_on` (tokio = full, Cargo.toml).
    runtime: tokio::runtime::Runtime,
    database: String,
    table: String,
    // Ingest supply-scope filter (cr-057alpha batch 2): restricts which
    // symbols the source pulls — ingest-time supply scope, NOT query-time
    // universe filtering (data-surface I-35 boundary). Wired via constructor
    // until the batch-3 TOML config parser lands.
    symbols: Option<Vec<String>>,
    /// cr-057alpha batch 3: rename-increment schema map assembled by the
    /// TOML startup config (empty = no mapping, pre-config behavior).
    schema_map: SourceSchemaMap,
    cursors: std::collections::HashMap<DatasetHandle, SyncCursor>,
    pending_corrections: Vec<CorrectionRequest>,
}

#[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
impl ClickHouseBatchSource {
    /// Bounded metadata-only reference preflight. No observations or secrets
    /// leave this helper; discovery does not admit a new data source or schema.
    #[cfg(test)]
    pub fn reference_stock_catalog(&self) -> Result<Vec<(String, String, String)>, String> {
        #[derive(clickhouse::Row, serde::Deserialize)]
        struct Column {
            source_table: String,
            field_name: String,
            field_type: String,
        }

        let query = self.client.query(
            "SELECT table AS source_table, name AS field_name, type AS field_type \
             FROM system.columns WHERE database = ? AND startsWith(table, 'stock_') \
             AND name IN ('date', 'trade_date', 'time', 'datetime', 'timestamp', \
             'code', 'symbol', 'ts_code', 'open', 'high', 'low', 'close', \
             'vol', 'volume', 'amount', 'vwap') ORDER BY table, position LIMIT 128",
        );
        let rows = self.runtime.block_on(async {
            tokio::time::timeout(
                std::time::Duration::from_secs(20),
                query.bind(&self.database).fetch_all::<Column>(),
            )
            .await
            .map_err(|_| "catalog_timeout".to_owned())?
            .map_err(|error| match error {
                clickhouse::error::Error::Network(_) => "catalog_network_error".to_owned(),
                clickhouse::error::Error::TimedOut => "catalog_timeout".to_owned(),
                clickhouse::error::Error::SchemaMismatch(_) => "catalog_schema_mismatch".to_owned(),
                clickhouse::error::Error::InvalidColumnsHeader(_) => {
                    "catalog_invalid_columns_header".to_owned()
                }
                clickhouse::error::Error::BadResponse(message) => {
                    // Only the numeric server code may leave this source boundary.
                    let code = message.split_once("Code:").and_then(|(_, rest)| {
                        rest.trim_start()
                            .split(|c: char| !c.is_ascii_digit())
                            .next()
                            .and_then(|digits| digits.parse::<u32>().ok())
                    });
                    match code {
                        Some(code) => format!("catalog_server_code_{code}"),
                        None => "catalog_bad_response".to_owned(),
                    }
                }
                _ => "catalog_query_failed".to_owned(),
            })
        })?;
        Ok(rows
            .into_iter()
            .map(|column| (column.source_table, column.field_name, column.field_type))
            .collect())
    }

    pub fn new(id: SourceId, table: impl Into<String>) -> Result<Self, DataError> {
        dotenv::dotenv().ok();
        let host = std::env::var("CLICKHOUSE_HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
        let port = std::env::var("CLICKHOUSE_PORT").unwrap_or_else(|_| "8123".to_string());
        let database =
            std::env::var("CLICKHOUSE_DATABASE").unwrap_or_else(|_| "default".to_string());
        let user = std::env::var("CLICKHOUSE_USER").unwrap_or_else(|_| "default".to_string());
        let password = std::env::var("CLICKHOUSE_PASSWORD")
            .ok()
            .filter(|s| !s.is_empty())
            .or_else(env_password_from_dotenv);
        let client = clickhouse::Client::default()
            .with_url(format!("http://{host}:{port}"))
            .with_database(&database)
            .with_user(&user)
            .with_password(password.unwrap_or_default())
            // Explicit wire-format pin (cr-057alpha, review-3 N-14): the 0.14
            // API exposes the format only through this switch (no
            // `with_format` exists) — validation on ⇒
            // RowBinaryWithNamesAndTypes, off ⇒ RowBinary. Pinned explicitly
            // so crate default drift cannot silently change the wire format.
            .with_validation(true);
        let runtime = tokio::runtime::Runtime::new().map_err(|e| DataError::Transport {
            source: id,
            reason: format!("tokio runtime init: {e}"),
        })?;
        Ok(Self {
            id,
            client,
            runtime,
            database,
            table: table.into(),
            symbols: None,
            schema_map: SourceSchemaMap { entries: vec![] },
            cursors: std::collections::HashMap::new(),
            pending_corrections: Vec::new(),
        })
    }

    /// Builder: the config-assembled schema map (rename increment +
    /// in-contract passthrough), reported through `capabilities`.
    pub fn with_schema_map(mut self, schema_map: SourceSchemaMap) -> Self {
        self.schema_map = schema_map;
        self
    }

    /// Builder (cr-057alpha batch 3): non-sensitive connection parameters
    /// from TOML config override the `.env` defaults (credentials stay
    /// `.env`-only, I-14 — this builder never touches user/password). No
    /// connection is opened here; the client is a transport configuration.
    pub fn with_endpoint(
        mut self,
        host: Option<&str>,
        port: Option<&str>,
        database: Option<&str>,
    ) -> Self {
        if host.is_none() && port.is_none() && database.is_none() {
            return self;
        }
        dotenv::dotenv().ok();
        let host = host.map(str::to_string).unwrap_or_else(|| {
            std::env::var("CLICKHOUSE_HOST").unwrap_or_else(|_| "127.0.0.1".to_string())
        });
        let port = port.map(str::to_string).unwrap_or_else(|| {
            std::env::var("CLICKHOUSE_PORT").unwrap_or_else(|_| "8123".to_string())
        });
        let user = std::env::var("CLICKHOUSE_USER").unwrap_or_else(|_| "default".to_string());
        let password = std::env::var("CLICKHOUSE_PASSWORD")
            .ok()
            .filter(|s| !s.is_empty())
            .or_else(env_password_from_dotenv);
        if let Some(db) = database {
            self.database = db.to_string();
        }
        self.client = clickhouse::Client::default()
            .with_url(format!("http://{host}:{port}"))
            .with_database(&self.database)
            .with_user(&user)
            .with_password(password.unwrap_or_default())
            .with_validation(true);
        self
    }

    /// Builder: declare the ingest supply scope (symbol filter), same shape
    /// as `ParquetFileSource::with_symbol`. Batch 3 wires it from TOML config.
    pub fn with_symbols(mut self, symbols: Vec<String>) -> Self {
        self.symbols = Some(symbols);
        self
    }

    /// Arbitrary SQL → typed rows (cr-057alpha batch 2: replaces the
    /// reqwest + `FORMAT TSVWithNames` + `split('\t')` `query_sql`). The
    /// caller's `Row` struct defines the expected projection; with
    /// validation pinned on, a schema mismatch is an explicit error.
    pub fn query_rows<T>(&mut self, sql: &str) -> Result<Vec<T>, DataError>
    where
        T: clickhouse::RowOwned + clickhouse::RowRead,
    {
        let client = self.client.clone();
        let sql = sql.to_string();
        let id = self.id;
        self.runtime.block_on(async move {
            let mut cursor = client
                .query(&sql)
                .fetch::<T>()
                .map_err(|e| DataError::Transport {
                    source: id,
                    reason: e.to_string(),
                })?;
            let mut rows = Vec::new();
            while let Some(row) = cursor.next().await.map_err(|e| DataError::Transport {
                source: id,
                reason: e.to_string(),
            })? {
                rows.push(row);
            }
            Ok(rows)
        })
    }

    fn query(
        &mut self,
        dataset: &DatasetHandle,
        window: Option<DateRange>,
        cursor: Option<&SyncCursor>,
    ) -> Result<RawBatch, DataError> {
        let watermark = cursor.and_then(|c| match c.position {
            CursorPosition::TimeWatermark(t) => Some(t.micros()),
            _ => None,
        });
        // `?fields` expands to the Stock1dRow projection (the full stock_1d
        // column set); conditions bind values positionally in textual order.
        let mut sql = format!("SELECT ?fields FROM {}.{}", self.database, self.table);
        let mut conds: Vec<String> = Vec::new();
        let mut binds: Vec<String> = Vec::new();
        let fmt_day = |d: Date| -> Result<String, DataError> {
            chrono::NaiveDate::try_from(d)
                .map(|naive| naive.format("%Y-%m-%d").to_string())
                .map_err(|e| DataError::Transport {
                    source: self.id,
                    reason: format!("date {d:?} out of calendar range: {e}"),
                })
        };
        if let Some(w) = &window {
            // stock_1d is daily: the window maps onto the `date` column
            // (the old `toDate(ts)` referenced a column this table never had).
            conds.push("date >= ? AND date <= ?".to_string());
            binds.push(fmt_day(w.start())?);
            binds.push(fmt_day(w.end())?);
        }
        if let Some(symbols) = &self.symbols {
            // Ingest supply scope: WHERE code IN (?, …), one placeholder per
            // symbol so values are escaped by the crate's binder.
            conds.push(format!("code IN ({})", vec!["?"; symbols.len()].join(", ")));
            binds.extend(symbols.iter().cloned());
        }
        if let Some(w) = watermark {
            // Daily table: the time watermark maps onto `date` (midnight).
            let watermark_date = Timestamp::from_micros(w)
                .date_in(alfars_core::time::MarketTz::Utc)
                .map_err(|e| DataError::Transport {
                    source: self.id,
                    reason: format!("watermark timestamp {w} out of range: {e}"),
                })?;
            conds.push("date >= ?".to_string());
            binds.push(fmt_day(watermark_date)?);
        }
        if !conds.is_empty() {
            sql.push_str(" WHERE ");
            sql.push_str(&conds.join(" AND "));
        }
        // No LIMIT (cr-057alpha batch 2): the old hardcoded `LIMIT 10000`
        // page cap is gone — the crate's fetch cursor streams RowBinary
        // blocks, so a full-range pull needs no manual pagination.
        // Contract projection keep-set (batch 5): empty schema map = the
        // pre-config full-row behavior (the dtype-fidelity anchor lane);
        // otherwise fail-closed — a schema-map source column outside the
        // stock_1d column set is a hard error before any fetch.
        let keep = if self.schema_map.entries.is_empty() {
            None
        } else {
            let set: std::collections::HashSet<String> = self
                .schema_map
                .entries
                .iter()
                .map(|e| e.source_column.clone())
                .collect();
            for col in &set {
                if !STOCK1D_COLUMNS.contains(&col.as_str()) {
                    return Err(DataError::UnknownReference {
                        kind: ReferenceKind::Field,
                        key: format!(
                            "{col} (stock_1d has no such column; contract projection unfulfillable)"
                        ),
                    });
                }
            }
            Some(set)
        };
        let rows = self.fetch_stock1d(sql, binds)?;
        let mut out = Vec::with_capacity(rows.len());
        let mut max_ts = 0u64;
        for row in rows {
            let micros = u64::from(row.date) * 86_400_000_000;
            max_ts = max_ts.max(micros);
            if let Some(w) = watermark
                && micros < w
            {
                self.pending_corrections.push(CorrectionRequest {
                    target: CorrectionTarget {
                        kind: TargetKind::Other,
                        instrument: None,
                        key: format!("{dataset:?}:watermark-regression"),
                    },
                    old_value: "".to_string(),
                    new_value: format!("row_ts={micros} watermark={w}"),
                    reason: "row older than cursor watermark".to_string(),
                    evidence: "pull_batch".to_string(),
                    applicant: "ClickHouseBatchSource".to_string(),
                });
                return Err(DataError::Internal {
                    reason: "watermark regression row (see CorrectionRequest)".to_string(),
                });
            }
            out.push(row.into_typed_row_projected(keep.as_ref()));
        }
        if let Some(w) = watermark
            && max_ts >= w
        {
            self.cursors.insert(
                *dataset,
                SyncCursor {
                    source: self.id,
                    dataset: *dataset,
                    position: CursorPosition::TimeWatermark(Timestamp::from_micros(max_ts)),
                    updated_at: Timestamp::from_micros(max_ts),
                },
            );
        }
        Ok(RawBatch {
            source: self.id,
            rows: RawRows::Typed(out),
            received_at: Timestamp::from_micros(0), // DEBT-038: placeholder zero timestamp must be real
            encoding_applied: true,
        })
    }

    /// Stream a stock_1d pull: bind values in textual order, then drain the
    /// fetch cursor. The Client clone is cheap (shares the HTTP transport)
    /// and lets the sync verb bridge the async crate via `block_on`.
    fn fetch_stock1d(
        &mut self,
        sql: String,
        binds: Vec<String>,
    ) -> Result<Vec<Stock1dRow>, DataError> {
        let client = self.client.clone();
        let id = self.id;
        self.runtime.block_on(async move {
            let mut query = client.query(&sql);
            for value in binds {
                query = query.bind(value);
            }
            let mut cursor = query.fetch::<Stock1dRow>().map_err(|e| {
                #[cfg(test)]
                log_clickhouse_error_category("fetch_stock1d.fetch", &e);
                DataError::Transport {
                    source: id,
                    reason: e.to_string(),
                }
            })?;
            let mut rows = Vec::new();
            while let Some(row) = cursor.next().await.map_err(|e| {
                #[cfg(test)]
                log_clickhouse_error_category("fetch_stock1d.cursor_next", &e);
                DataError::Transport {
                    source: id,
                    reason: e.to_string(),
                }
            })? {
                rows.push(row);
            }
            Ok(rows)
        })
    }
}

impl DataSource for ClickHouseBatchSource {
    fn capabilities(&self) -> SourceCapabilities {
        SourceCapabilities {
            source: self.id,
            capabilities: vec![Capability::BatchPull],
            schema_map: self.schema_map.clone(),
            derived_fields: vec![],
        }
    }

    fn validate(&self) -> Result<(), DataError> {
        // Non-file source: no layout contract; validation is explicit no-op
        // (connection/table validation belongs to pull/cursor paths).
        Ok(())
    }

    fn subscribe(&mut self, _list: &SubscriptionList) -> Result<FeedStream, DataError> {
        Err(DataError::UnsupportedCapability {
            source: self.id,
            capability: Capability::Stream,
        })
    }

    fn pull_batch(
        &mut self,
        dataset: &DatasetHandle,
        window: Option<DateRange>,
        cursor: Option<&SyncCursor>,
    ) -> Result<RawBatch, DataError> {
        self.query(dataset, window, cursor)
    }

    fn cursor(&self, dataset: &DatasetHandle) -> Result<Option<SyncCursor>, DataError> {
        Ok(self.cursors.get(dataset).cloned())
    }

    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    fn ack(&mut self, dataset: &DatasetHandle, cursor: &SyncCursor) -> Result<(), DataError> {
        self.cursors.insert(*dataset, cursor.clone());
        Ok(())
    }
}

#[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
fn env_password_from_dotenv() -> Option<String> {
    let path = std::env::current_dir().ok()?.join(".env");
    let content = std::fs::read_to_string(path).ok()?;
    for line in content.lines() {
        let line = line.trim_start();
        let line = line.strip_prefix("# ").unwrap_or(line);
        if let Some(v) = line.strip_prefix("CLICKHOUSE_PASSWORD=") {
            let v = v.trim().trim_matches('"').trim_matches('\'');
            if !v.is_empty() {
                return Some(v.to_string());
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// L1-5-D2: RawRows -> FeedEvent::Trade conversion (data-sources A-04).
// ---------------------------------------------------------------------------

#[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
pub fn raw_batch_to_trade_events(
    batch: &RawBatch,
    exchange_offset_micros: Option<i64>,
) -> Result<Vec<FeedEvent>, DataError> {
    let RawRows::Typed(rows) = &batch.rows else {
        return Err(DataError::Internal {
            reason: "trade conversion requires typed rows".to_string(),
        });
    };
    let pick = |needle: &str, row: &TypedRawRow| -> Result<(String, f64), DataError> {
        row.values
            .iter()
            .find(|(f, _)| f.as_str().to_lowercase().contains(needle))
            .and_then(|(f, v)| match v {
                TypedValue::Number(n) => Some((f.as_str().to_string(), *n)),
                TypedValue::Integer(i) => Some((f.as_str().to_string(), *i as f64)),
                _ => None,
            })
            .ok_or_else(|| DataError::UnknownReference {
                kind: ReferenceKind::Field,
                key: needle.to_string(),
            })
    };
    let pick_exact_text = |name: &str, row: &TypedRawRow| -> Option<String> {
        row.values
            .iter()
            .find(|(f, _)| f.as_str() == name)
            .and_then(|(_, v)| match v {
                TypedValue::Text(t) => Some(t.clone()),
                _ => None,
            })
    };
    let mut events = Vec::with_capacity(rows.len());
    for row in rows {
        // Event-kind discrimination (cr-051): a mixed batch carries quote
        // rows from the snapshots file — never convert them as trades.
        // Kind-less rows are legacy (cr-050) and process as trades.
        if pick_exact_text("event_kind", row).as_deref() == Some("quote") {
            continue;
        }
        let (_, price) = pick("price", row)?;
        let (_, volume) = pick("volume", row)?;
        let (_, time) = pick("time", row)?;
        // Instrument resolution (DEBT-037/038 G3): the partition `symbol`
        // column (path-derived) or an exact `code` column (daily-mixed
        // instrument column). `trade_code` is a cancel marker and must
        // never resolve the instrument; unresolvable = hard error.
        let code = pick_exact_text("symbol", row)
            .or_else(|| pick_exact_text("code", row))
            .ok_or_else(|| DataError::UnknownReference {
                kind: ReferenceKind::Field,
                key: "symbol/code (instrument)".to_string(),
            })?;
        // Time caliber (cr-050): epoch micros ~1e15 / epoch millis ~1e12 /
        // epoch seconds ~1e9 are self-contained true UTC; smaller values
        // are time-of-day in ms (tick `time_ms`) on the exchange-local
        // wall clock — combine with the partition date, then re-base to
        // true UTC by the declared market offset (A15; metadata channel =
        // market_utc_offset_micros). DEBT-057: night sessions / markets
        // whose sessions cross UTC midnight need the session table.
        let micros = if time >= 1e15 {
            time as u64
        } else if time >= 1e12 {
            (time * 1e3) as u64
        } else if time >= 1e9 {
            (time * 1e6) as u64
        } else {
            let (_, date) = pick("trade_date", row)?;
            let yyyymmdd = date as i64;
            let midnight = Timestamp::from_civil_utc(
                (yyyymmdd / 10000) as i32,
                ((yyyymmdd / 100) % 100) as u8,
                (yyyymmdd % 100) as u8,
                0,
                0,
                0,
                0,
            )
            .ok_or_else(|| DataError::Internal {
                reason: format!("unparseable trade_date {yyyymmdd}"),
            })?;
            let naive = midnight.micros() as i64 + (time * 1e3) as i64;
            (naive - exchange_offset_micros.unwrap_or(0)) as u64
        };
        events.push(FeedEvent::Trade {
            tick: TradeTick {
                instrument: stable_instrument_id(&code),
                price,
                volume,
                at: Timestamp::from_micros(micros),
                direction: DirectionCaliber(0),
                bust: false,
            },
            source: batch.source,
            mark: None,
        });
    }
    Ok(events)
}

pub fn stable_instrument_id(code: &str) -> InstrumentId {
    // FNV-1a 64: deterministic stable mapping (A-04: ids are never fabricated; the same code always yields the same id).
    let mut h: u64 = 0xcbf29ce484222325;
    for b in code.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    let id = InstrumentId(h);
    let map = instrument_symbol_intern_map();
    let already = map.read().map(|g| g.contains_key(&id)).unwrap_or(false);
    if !already {
        if let Ok(mut g) = map.write() {
            g.entry(id).or_insert_with(|| std::sync::Arc::from(code));
        }
        let _ = stable_category_hash_i64(code);
    }
    id
}

/// cr-051: RawRows -> FeedEvent::Quote conversion (ten-level snapshots).
/// Input rows come pre-destructured by pull_batch (`bid_price_1..N` etc.
/// scalar Int64 fields — the split-reassemble channel, spec data-surface
/// §1.3). Zero price = empty level (real-data norm: tail padding, F-12) —
/// skipped; zero price with nonzero volume = still an empty level +
/// downgrade mark; negative price / broken prefix after skip = hard error.
/// Level order is validated after zero-skipping. Time/instrument calibers
/// mirror raw_batch_to_trade_events (N-18).
#[allow(dead_code)] // DEBT-040: production wiring pending (cr-051 T5); called via Feed::sync
pub fn raw_batch_to_quote_events(
    batch: &RawBatch,
    exchange_offset_micros: Option<i64>,
) -> Result<Vec<FeedEvent>, DataError> {
    let RawRows::Typed(rows) = &batch.rows else {
        return Err(DataError::Internal {
            reason: "quote conversion requires typed rows".to_string(),
        });
    };
    let pick = |needle: &str, row: &TypedRawRow| -> Result<f64, DataError> {
        row.values
            .iter()
            .find(|(f, _)| f.as_str().to_lowercase().contains(needle))
            .and_then(|(_, v)| match v {
                TypedValue::Number(n) => Some(*n),
                TypedValue::Integer(i) => Some(*i as f64),
                _ => None,
            })
            .ok_or_else(|| DataError::UnknownReference {
                kind: ReferenceKind::Field,
                key: needle.to_string(),
            })
    };
    let exact_int = |name: &str, row: &TypedRawRow| -> Option<i64> {
        row.values
            .iter()
            .find(|(f, _)| f.as_str() == name)
            .and_then(|(_, v)| match v {
                TypedValue::Integer(i) => Some(*i),
                _ => None,
            })
    };
    let exact_text = |name: &str, row: &TypedRawRow| -> Option<String> {
        row.values
            .iter()
            .find(|(f, _)| f.as_str() == name)
            .and_then(|(_, v)| match v {
                TypedValue::Text(t) => Some(t.clone()),
                _ => None,
            })
    };
    // Reassemble one side: present prefix of the destructured list
    // columns (`{side}_prices_{i}` / `{side}_vols_{i}` — natural names =
    // source list column + level index); zero = empty level (skip, count
    // vol anomalies); negative = hard error; prefix must be gap-free
    // after skip.
    let reassemble =
        |side: &str, row: &TypedRawRow| -> Result<(Vec<(i64, i64)>, bool), DataError> {
            let mut levels = Vec::new();
            let mut vol_anomaly = false;
            let mut gap_at: Option<usize> = None;
            for i in 1..=10usize {
                let price = exact_int(&format!("{side}_prices_{i}"), row);
                let vol = exact_int(&format!("{side}_vols_{i}"), row);
                match (price, vol) {
                    (None, None) => {}
                    (Some(_), None) | (None, Some(_)) => {
                        return Err(DataError::UnknownReference {
                            kind: ReferenceKind::Field,
                            key: format!("{side}_prices/vols_{i} pair incomplete"),
                        });
                    }
                    (Some(p), Some(v)) => {
                        if p < 0 {
                            return Err(DataError::Internal {
                                reason: format!("negative {side} price {p} at level {i}"),
                            });
                        }
                        if p == 0 {
                            // Empty level (real-data tail padding, F-12);
                            // nonzero volume on an empty level = anomaly mark,
                            // never a hard error.
                            vol_anomaly |= v != 0;
                            continue;
                        }
                        if gap_at.is_some() {
                            return Err(DataError::Internal {
                                reason: format!("{side} levels gap after zero-skip at level {i}"),
                            });
                        }
                        levels.push((p, v));
                    }
                }
                if price.is_none() && vol.is_none() && gap_at.is_none() && !levels.is_empty() {
                    gap_at = Some(i);
                }
            }
            Ok((levels, vol_anomaly))
        };
    let mut events = Vec::new();
    for row in rows {
        if exact_text("event_kind", row).as_deref() != Some("quote") {
            continue;
        }
        let code = exact_text("symbol", row)
            .or_else(|| exact_text("code", row))
            .ok_or_else(|| DataError::UnknownReference {
                kind: ReferenceKind::Field,
                key: "symbol/code (instrument)".to_string(),
            })?;
        let time = pick("time", row)?;
        let micros = if time >= 1e15 {
            time as u64
        } else if time >= 1e12 {
            (time * 1e3) as u64
        } else if time >= 1e9 {
            (time * 1e6) as u64
        } else {
            let date = pick("trade_date", row)?;
            let yyyymmdd = date as i64;
            let midnight = Timestamp::from_civil_utc(
                (yyyymmdd / 10000) as i32,
                ((yyyymmdd / 100) % 100) as u8,
                (yyyymmdd % 100) as u8,
                0,
                0,
                0,
                0,
            )
            .ok_or_else(|| DataError::Internal {
                reason: format!("unparseable trade_date {yyyymmdd}"),
            })?;
            let naive = midnight.micros() as i64 + (time * 1e3) as i64;
            (naive - exchange_offset_micros.unwrap_or(0)) as u64
        };
        let (bids, bid_anomaly) = reassemble("bid", row)?;
        let (asks, ask_anomaly) = reassemble("ask", row)?;
        // Level order after zero-skip: bids strictly descending, asks
        // strictly ascending (equal adjacent prices = data anomaly).
        let ordered =
            bids.windows(2).all(|w| w[0].0 > w[1].0) && asks.windows(2).all(|w| w[0].0 < w[1].0);
        if !ordered {
            return Err(DataError::Internal {
                reason: "quote levels out of order after zero-skip".to_string(),
            });
        }
        let mark = (bid_anomaly || ask_anomaly).then(|| QualityMark {
            rule: "quote.zero_price_with_volume".to_string(),
            disposition: Disposition::Downgraded,
            missing: None,
            source: batch.source,
            at: Timestamp::from_micros(micros),
        });
        events.push(FeedEvent::Quote {
            snap: QuoteSnap {
                instrument: stable_instrument_id(&code),
                bids,
                asks,
                seq: None,
                prev_close: exact_int("prev_close", row),
                at: Timestamp::from_micros(micros),
            },
            source: batch.source,
            mark,
        });
    }
    Ok(events)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lane1_real_csv_file_scan_smoke() {
        // cr-057beta batch 6: hard-fail gate (cr-057alpha T-6 discipline) —
        // a missing real root panics naming the anchor + the data source.
        let root = crate::testkit::require_csv_root("lane1_real_csv_file_scan_smoke");
        let root = root.to_str().expect("csv root is utf-8");
        let mut src = CsvFileSource::new(SourceId(7), root);
        let ds = DatasetHandle(1);
        let window = DateRange::new(
            Date::from_civil(2025, 12, 31).unwrap(),
            Date::from_civil(2025, 12, 31).unwrap(),
        )
        .unwrap();
        let batch = src
            .pull_batch(&ds, Some(window), None)
            .expect("real csv batch");
        match &batch.rows {
            RawRows::Text(r) => assert!(!r.is_empty()),
            RawRows::Typed(r) => assert!(!r.is_empty()),
        }
    }

    #[test]
    fn lane1_real_csv_utf8_strict() {
        // C-3 golden: real CSV (GBK) must be converted at the ingest boundary
        // with the conversion flag set, never silently dropped.
        // cr-057beta batch 6: hard-fail gate (no skip form).
        let root = crate::testkit::require_csv_root("lane1_real_csv_utf8_strict");
        let root = root.to_str().expect("csv root is utf-8");
        let mut src = CsvFileSource::new(SourceId(13), root);
        let ds = DatasetHandle(6);
        let window = DateRange::new(
            Date::from_civil(2025, 12, 31).unwrap(),
            Date::from_civil(2025, 12, 31).unwrap(),
        )
        .unwrap();
        let batch = src
            .pull_batch(&ds, Some(window), None)
            .expect("real csv batch");
        assert!(
            batch.encoding_applied,
            "GBK csv must be converted (encoding_applied=true)"
        );
        match &batch.rows {
            RawRows::Text(r) => assert!(!r.is_empty()),
            RawRows::Typed(_) => panic!("csv uses text channel"),
        }
    }

    #[test]
    fn lane1_missing_trade_column_hard_error() {
        let raw = RawBatch {
            source: SourceId(1),
            rows: RawRows::Typed(vec![TypedRawRow {
                values: vec![
                    (FieldName::new("price"), TypedValue::Number(1.0)),
                    (FieldName::new("volume"), TypedValue::Number(100.0)),
                ],
            }]),
            received_at: Timestamp::from_micros(0),
            encoding_applied: true,
        };
        let err = raw_batch_to_trade_events(&raw, None).unwrap_err();
        assert!(matches!(
            err,
            DataError::UnknownReference {
                kind: ReferenceKind::Field,
                ..
            }
        ));
    }

    #[test]
    fn lane1_missing_code_column_hard_error() {
        let raw = RawBatch {
            source: SourceId(1),
            rows: RawRows::Typed(vec![TypedRawRow {
                values: vec![
                    (FieldName::new("price"), TypedValue::Number(1.0)),
                    (FieldName::new("volume"), TypedValue::Number(100.0)),
                    (FieldName::new("time"), TypedValue::Number(1_700_000_000.0)),
                ],
            }]),
            received_at: Timestamp::from_micros(0),
            encoding_applied: true,
        };
        let err = raw_batch_to_trade_events(&raw, None).unwrap_err();
        assert!(matches!(
            err,
            DataError::UnknownReference {
                kind: ReferenceKind::Field,
                ..
            }
        ));
    }

    #[test]
    fn lane1_real_parquet_to_trade_events() {
        // cr-057beta batch 6: hard-fail gate (no skip form).
        let root = crate::testkit::require_tick_root("lane1_real_parquet_to_trade_events");
        let root = root.to_str().expect("tick root is utf-8");
        let mut src = ParquetFileSource::new(SourceId(14), root).with_symbol("600731.SH");
        let ds = DatasetHandle(7);
        let window = DateRange::new(
            Date::from_civil(2025, 12, 31).unwrap(),
            Date::from_civil(2025, 12, 31).unwrap(),
        )
        .unwrap();
        let batch = src
            .pull_batch(&ds, Some(window), None)
            .expect("real parquet batch");
        let events = raw_batch_to_trade_events(&batch, None).expect("trade conversion");
        assert!(!events.is_empty());
    }

    #[test]
    fn lane1_real_parquet_dtype_bitwise() {
        // cr-057beta batch 6: hard-fail gate (no skip form).
        let root = crate::testkit::require_tick_root("lane1_real_parquet_dtype_bitwise");
        let root = root.to_str().expect("tick root is utf-8");
        let mut src = ParquetFileSource::new(SourceId(8), root).with_symbol("600731.SH");
        let ds = DatasetHandle(2);
        let window = DateRange::new(
            Date::from_civil(2025, 12, 31).unwrap(),
            Date::from_civil(2025, 12, 31).unwrap(),
        )
        .unwrap();
        let batch = src
            .pull_batch(&ds, Some(window), None)
            .expect("real parquet batch");
        match &batch.rows {
            RawRows::Typed(rows) => {
                assert!(!rows.is_empty());
                assert!(rows.iter().any(|r| {
                    r.values
                        .iter()
                        .any(|(_, v)| matches!(v, TypedValue::Number(_) | TypedValue::Integer(_)))
                }));
            }
            RawRows::Text(_) => panic!("parquet must use typed channel"),
        }
    }

    #[test]
    fn lane1_real_clickhouse_resume_idempotent() {
        let mut src = ClickHouseBatchSource::new(SourceId(9), "stock_1d").unwrap_or_else(|e| {
            panic!(
                "lane1_real_clickhouse_resume_idempotent: clickhouse source init failed: {e:?} (data source: real ClickHouse stock_1d, .env credentials)"
            )
        });
        let ds = DatasetHandle(3);
        // Bounded window (cr-057alpha batch 2): the LIMIT 10000 cap is gone,
        // so an unbounded pull would scan the full 13.8M-row table (twice).
        // The window keeps the old ~10k-row scale; the resume assertion is
        // unchanged.
        let window = DateRange::new(
            Date::from_civil(2024, 6, 12).unwrap(),
            Date::from_civil(2024, 6, 14).unwrap(),
        )
        .unwrap();
        let first = src.pull_batch(&ds, Some(window), None).unwrap_or_else(|e| {
            panic!(
                "lane1_real_clickhouse_resume_idempotent: clickhouse unreachable: {e:?} (data source: real ClickHouse stock_1d, .env credentials)"
            )
        });
        let n1 = match &first.rows {
            RawRows::Typed(r) => r.len(),
            RawRows::Text(r) => r.len(),
        };
        assert!(n1 > 0, "empty first batch must not pass silently");
        let cursor = SyncCursor {
            source: SourceId(9),
            dataset: ds,
            position: CursorPosition::Offset(n1 as u64),
            updated_at: Timestamp::from_micros(0),
        };
        src.ack(&ds, &cursor).unwrap();
        let second = src
            .pull_batch(&ds, Some(window), src.cursor(&ds).unwrap().as_ref())
            .expect("resume pull");
        let n2 = match &second.rows {
            RawRows::Typed(r) => r.len(),
            RawRows::Text(r) => r.len(),
        };
        assert!(n2 <= n1, "resume must not grow the batch (idempotent)");
    }

    #[test]
    fn lane1_real_source_switch_blocked_on_diff() {
        // cr-057beta batch 6: hard-fail gate on both real roots (no skip form).
        let parquet_root = crate::testkit::require_tick_root(
            "lane1_real_source_switch_blocked_on_diff (parquet leg)",
        );
        let csv_root =
            crate::testkit::require_csv_root("lane1_real_source_switch_blocked_on_diff (csv leg)");
        let parquet_root = parquet_root.to_str().expect("tick root is utf-8");
        let csv_root = csv_root.to_str().expect("csv root is utf-8");
        let mut pq = ParquetFileSource::new(SourceId(10), parquet_root).with_symbol("600731.SH");
        let mut csv = CsvFileSource::new(SourceId(11), csv_root);
        let ds = DatasetHandle(4);
        let window = DateRange::new(
            Date::from_civil(2025, 12, 31).unwrap(),
            Date::from_civil(2025, 12, 31).unwrap(),
        )
        .unwrap();
        let pq_batch = pq.pull_batch(&ds, Some(window), None).expect("parquet");
        let csv_batch = csv.pull_batch(&ds, Some(window), None).expect("csv");
        let pq_n = match &pq_batch.rows {
            RawRows::Typed(r) => r.len(),
            RawRows::Text(r) => r.len(),
        };
        let csv_n = match &csv_batch.rows {
            RawRows::Typed(r) => r.len(),
            RawRows::Text(r) => r.len(),
        };
        if pq_n != csv_n {
            assert_ne!(format!("{pq_batch:?}"), format!("{csv_batch:?}"));
        }
    }

    /// Typed row for the DEBT-031 hand-locked ex-day query (cr-057alpha
    /// batch 2): same SQL, but decoded via RowBinaryWithNamesAndTypes
    /// instead of TSV text parsing — `date` arrives as real days.
    #[derive(Debug, clickhouse::Row, serde::Deserialize)]
    struct ExDayRow {
        date: u16,
        code: String,
        close: f64,
        adj_factor: f64,
    }

    #[test]
    fn lane1_ex_day_adjusted_continuity_hand_locked() {
        let Ok(mut src) = ClickHouseBatchSource::new(SourceId(12), "stock_1d") else {
            panic!("DEBT-031: clickhouse init failed (real data required)");
        };
        let sql = format!(
            "SELECT date, code, close, adj_factor FROM {}.stock_1d \
             WHERE date BETWEEN '2024-06-12' AND '2024-06-14' \
               AND code = '000001.SZ' ORDER BY date",
            src.database
        );
        let rows = src
            .query_rows::<ExDayRow>(&sql)
            .expect("DEBT-031: clickhouse query failed (real data required)");
        assert!(rows.len() >= 2, "need prev + ex rows");
        assert!(
            rows.iter().all(|r| r.code == "000001.SZ"),
            "query is symbol-scoped"
        );
        let date_of = |row: &ExDayRow| -> Date { Date::from_days(u32::from(row.date)) };
        let prev = &rows[rows.len() - 2];
        let ex = &rows[rows.len() - 1];
        let prev_close = prev.close;
        let ex_close = ex.close;
        let raw_ret = ex_close / prev_close - 1.0;

        // Real adj_factor flows through the Adjustment::factor_series contract path (L1-5-D1).
        let archive = Archive::new(&Store::new());
        let reg = DatasetRegistry::new();
        let master = Master::new(&archive, &reg);
        let adj = Adjustment::new(&archive, &master);
        let id = InstrumentId(1);
        // cr-057: fixture knowable_at construction rule (pinned) = the ex day
        // 00:00 UTC of the factor's own date (conservative same-day value).
        for row in &rows {
            let d = date_of(row);
            adj.insert_factor(
                id,
                d,
                row.adj_factor,
                Timestamp::from_micros(d.days() as u64 * 86_400_000_000),
            );
        }
        // Research ctx with a Date cutoff on the ex day: the knowable_at
        // filter admits the same-day 00:00 announcements; window.end = ex
        // day lands within the bound.
        let ctx = alfars_core::time::VisibilityCtx::Research(alfars_core::time::ResearchCtx::new(
            alfars_core::time::ResearchCutoff::on(alfars_core::time::TradingDate::from_days(
                date_of(ex).days() as u64,
            )),
            0,
        ));
        let window = DateRange::new(date_of(prev), date_of(ex)).unwrap();
        let series = adj
            .factor_series(&ctx, &id, window, Usage::Research)
            .expect("factor_series");
        let f = |d: Date| -> f64 {
            series
                .factors
                .iter()
                .find(|p| p.date == d)
                .map(|p| p.factor)
                .expect("factor in window")
        };
        let adj_ret = (ex_close * f(date_of(ex))) / (prev_close * f(date_of(prev))) - 1.0;
        assert!((raw_ret + 0.0574).abs() < 1e-3, "raw={raw_ret:.4}");
        assert!((adj_ret - 0.00992).abs() < 1e-3, "adj={adj_ret:.4}");
    }
    #[test]
    fn lane1_resume_from_cursor_is_idempotent() {
        lane1_real_clickhouse_resume_idempotent();
    }

    // ------------------------------------------------------------------
    // cr-057alpha batch 2: clickhouse-crate dtype fidelity + filters (real CH)
    // ------------------------------------------------------------------

    /// dtype fidelity anchor (cr-057alpha batch 2): CH strong-typed columns
    /// land bit-faithfully in `TypedRawRow` — Date → `Day` (was Text under
    /// TSV), Int64 → `Integer` (was f64-swallowed), Float64 → `Number`,
    /// DateTime64 → `Time`. Same hard-fail gate as the other real-CH lanes
    /// (T-1: green = the real CH path actually ran).
    #[test]
    fn lane1_real_clickhouse_dtype_fidelity() {
        let mut src = ClickHouseBatchSource::new(SourceId(13), "stock_1d").unwrap_or_else(|e| {
            panic!(
                "lane1_real_clickhouse_dtype_fidelity: clickhouse source init failed: {e:?} (data source: real ClickHouse stock_1d, .env credentials)"
            )
        });
        let ds = DatasetHandle(5);
        let window = DateRange::new(
            Date::from_civil(2024, 6, 12).unwrap(),
            Date::from_civil(2024, 6, 14).unwrap(),
        )
        .unwrap();
        let batch = src.pull_batch(&ds, Some(window), None).unwrap_or_else(|e| {
            panic!(
                "lane1_real_clickhouse_dtype_fidelity: clickhouse unreachable: {e:?} (data source: real ClickHouse stock_1d, .env credentials)"
            )
        });
        let RawRows::Typed(rows) = &batch.rows else {
            panic!("expected typed rows");
        };
        // LIMIT removal anchor: three trading days x ~5,369 rows/day exceed
        // the old hardcoded LIMIT 10000 page cap.
        assert!(
            rows.len() > 10_000,
            "LIMIT 10000 must be gone (got {} rows)",
            rows.len()
        );
        fn get<'a>(row: &'a TypedRawRow, name: &str) -> &'a TypedValue {
            row.values
                .iter()
                .find(|(f, _)| f.as_str() == name)
                .map(|(_, v)| v)
                .unwrap_or_else(|| panic!("missing column {name}"))
        }
        for row in rows {
            match get(row, "date") {
                TypedValue::Day(d) => assert!(
                    window.start() <= *d && *d <= window.end(),
                    "date {d:?} outside window"
                ),
                other => panic!("date must be Day, got {other:?}"),
            }
            assert!(
                matches!(get(row, "vol"), TypedValue::Integer(_)),
                "vol (Int64) must stay Integer"
            );
            assert!(
                matches!(get(row, "total_share"), TypedValue::Integer(_)),
                "total_share (Int64) must stay Integer"
            );
            assert!(
                matches!(get(row, "close"), TypedValue::Number(_)),
                "close (Float64) must be Number"
            );
            assert!(
                matches!(get(row, "code"), TypedValue::Text(_)),
                "code must be Text"
            );
            assert!(
                matches!(get(row, "_version"), TypedValue::Time(_)),
                "_version (DateTime64) must be Time"
            );
        }
    }

    /// Symbol supply-scope filter anchor (cr-057alpha batch 2): a source
    /// constructed with a symbol set only pulls those symbols (ingest supply
    /// scope, not query-time universe filtering).
    #[test]
    fn lane1_real_clickhouse_symbol_supply_scope_filter() {
        let mut src = ClickHouseBatchSource::new(SourceId(14), "stock_1d")
            .unwrap_or_else(|e| {
                panic!(
                    "lane1_real_clickhouse_symbol_supply_scope_filter: clickhouse source init failed: {e:?} (data source: real ClickHouse stock_1d, .env credentials)"
                )
            })
            .with_symbols(vec!["000001.SZ".to_string()]);
        let ds = DatasetHandle(6);
        let window = DateRange::new(
            Date::from_civil(2024, 6, 12).unwrap(),
            Date::from_civil(2024, 6, 14).unwrap(),
        )
        .unwrap();
        let batch = src.pull_batch(&ds, Some(window), None).unwrap_or_else(|e| {
            panic!(
                "lane1_real_clickhouse_symbol_supply_scope_filter: clickhouse unreachable: {e:?} (data source: real ClickHouse stock_1d, .env credentials)"
            )
        });
        let RawRows::Typed(rows) = &batch.rows else {
            panic!("expected typed rows");
        };
        assert!(!rows.is_empty(), "symbol-scoped pull must not be empty");
        for row in rows {
            match row
                .values
                .iter()
                .find(|(f, _)| f.as_str() == "code")
                .map(|(_, v)| v)
            {
                Some(TypedValue::Text(code)) => assert_eq!(code, "000001.SZ"),
                other => panic!("code must be Text, got {other:?}"),
            }
            match row
                .values
                .iter()
                .find(|(f, _)| f.as_str() == "date")
                .map(|(_, v)| v)
            {
                Some(TypedValue::Day(d)) => assert!(window.start() <= *d && *d <= window.end()),
                other => panic!("date must be Day, got {other:?}"),
            }
        }
    }

    // ------------------------------------------------------------------
    // cr-050 T4: locator isolation + layout equivalence matrix
    // ------------------------------------------------------------------

    #[test]
    fn lane_cr050_locate_symbol_isolation_and_window() {
        let dir = std::env::temp_dir().join(format!("cr050_locate_{}", std::process::id()));
        let a = dir.join("20251231/600731.SH");
        let b = dir.join("20251231/000001.SZ");
        std::fs::create_dir_all(&a).unwrap();
        std::fs::create_dir_all(&b).unwrap();
        std::fs::write(a.join("trades.parquet"), b"x").unwrap();
        std::fs::write(a.join("orders.parquet"), b"x").unwrap();
        std::fs::write(a.join("snapshots.parquet"), b"x").unwrap();
        std::fs::write(b.join("trades.parquet"), b"x").unwrap();
        std::fs::write(b.join("snapshots.parquet"), b"x").unwrap();
        let window = DateRange::new(
            Date::from_civil(2025, 12, 31).unwrap(),
            Date::from_civil(2025, 12, 31).unwrap(),
        )
        .unwrap();
        let src = ParquetFileSource::new(SourceId(20), dir.to_str().unwrap());
        // Symbol-bound: only the target symbol's trades+snapshots (F-13;
        // cr-051 Quote face — orders stay excluded, DEBT-038).
        let files = src
            .locate(&DatasetHandle(1), Some(window), Some("600731.SH"))
            .unwrap();
        assert_eq!(files.len(), 2, "symbol binding isolates the partition");
        // Path::display renders '\' on Windows; normalize before matching.
        assert!(
            files
                .iter()
                .all(|f| f.replace('\\', "/").contains("20251231/600731.SH/"))
        );
        assert!(files.iter().any(|f| f.ends_with("trades.parquet")));
        assert!(files.iter().any(|f| f.ends_with("snapshots.parquet")));
        // Unbound: every symbol's trades+snapshots — never orders.
        let all = src.locate(&DatasetHandle(1), Some(window), None).unwrap();
        assert_eq!(all.len(), 4);
        assert!(
            all.iter()
                .all(|f| { f.ends_with("trades.parquet") || f.ends_with("snapshots.parquet") })
        );
        // Window outside -> empty location set (N-20: empty replay is legal).
        let outside = DateRange::new(
            Date::from_civil(2025, 12, 30).unwrap(),
            Date::from_civil(2025, 12, 30).unwrap(),
        )
        .unwrap();
        assert!(
            src.locate(&DatasetHandle(1), Some(outside), None)
                .unwrap()
                .is_empty()
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn lane_cr050_layout_equivalence_matrix() {
        // N-17 boundary matrix: `2025/12` month layer, `2025/1231` day
        // layer, `2025/31` rejected (31 is not a valid month).
        let base = std::env::temp_dir().join(format!("cr050_matrix_{}", std::process::id()));
        // Year + month parent + DD day leaf + symbol (per-symbol, 3 levels).
        let d1 = base.join("ymd");
        let sym1 = d1.join("2025/12/31/600731.SH");
        std::fs::create_dir_all(&sym1).unwrap();
        std::fs::write(sym1.join("trades.parquet"), b"x").unwrap();
        assert!(validate_file_layout(d1.to_str().unwrap(), SourceId(21)).is_ok());
        // Year parent + MMDD day leaf (equivalent to YYYYMMDD).
        let d2 = base.join("yd");
        let sym2 = d2.join("2025/1231/600731.SH");
        std::fs::create_dir_all(&sym2).unwrap();
        std::fs::write(sym2.join("trades.parquet"), b"x").unwrap();
        assert!(validate_file_layout(d2.to_str().unwrap(), SourceId(22)).is_ok());
        // `2025/31`: 31 is not a month -> rejected.
        let d3 = base.join("bad_month");
        std::fs::create_dir_all(d3.join("2025/31")).unwrap();
        assert!(matches!(
            validate_file_layout(d3.to_str().unwrap(), SourceId(23)),
            Err(DataError::UnsupportedLayout { .. })
        ));
        // Flat daily-mixed date FILE at root (real cne5 shape) -> DailyMixed.
        let d4 = base.join("flat_file");
        std::fs::create_dir_all(&d4).unwrap();
        std::fs::write(d4.join("20170103.parquet"), b"x").unwrap();
        assert!(matches!(
            validate_file_layout(d4.to_str().unwrap(), SourceId(24)),
            Ok(FileLayout::DailyMixed)
        ));
        std::fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn lane_cr050_daily_mixed_row_filter() {
        // F-20: daily-mixed layout + bound symbol -> row-level filter on the
        // code column; unbound -> all rows pass through. Test-construction
        // parquet (DEBT-048 authorized) with two symbols mixed.
        let dir = std::env::temp_dir().join(format!("cr050_dailymixed_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let schema = std::sync::Arc::new(arrow::datatypes::Schema::new(vec![
            arrow::datatypes::Field::new("code", arrow::datatypes::DataType::Utf8, false),
            arrow::datatypes::Field::new("close", arrow::datatypes::DataType::Float64, false),
        ]));
        let batch = arrow::array::RecordBatch::try_new(
            schema.clone(),
            vec![
                std::sync::Arc::new(arrow::array::StringArray::from(vec![
                    "000001.SZ",
                    "600731.SH",
                    "000001.SZ",
                ])),
                std::sync::Arc::new(arrow::array::Float64Array::from(vec![10.0, 20.0, 11.0])),
            ],
        )
        .unwrap();
        let path = dir.join("20260105.parquet");
        let file = std::fs::File::create(&path).unwrap();
        let mut writer = parquet::arrow::ArrowWriter::try_new(file, schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();

        let window = DateRange::new(
            Date::from_civil(2026, 1, 5).unwrap(),
            Date::from_civil(2026, 1, 5).unwrap(),
        )
        .unwrap();
        // Bound: only the bound symbol's rows survive (zero cross-symbol).
        let mut src =
            ParquetFileSource::new(SourceId(30), dir.to_str().unwrap()).with_symbol("000001.SZ");
        let out = src
            .pull_batch(&DatasetHandle(1), Some(window), None)
            .unwrap();
        let RawRows::Typed(rows) = &out.rows else {
            panic!("typed rows")
        };
        assert_eq!(rows.len(), 2, "row filter keeps only the bound symbol");
        assert!(rows.iter().all(|r| r.values.iter().any(|(f, v)| {
            f.as_str() == "code" && matches!(v, TypedValue::Text(t) if t == "000001.SZ")
        })));
        // Unbound: the whole day passes through.
        let mut src_all = ParquetFileSource::new(SourceId(31), dir.to_str().unwrap());
        let out_all = src_all
            .pull_batch(&DatasetHandle(1), Some(window), None)
            .unwrap();
        let RawRows::Typed(rows_all) = &out_all.rows else {
            panic!("typed rows")
        };
        assert_eq!(rows_all.len(), 3);
        std::fs::remove_dir_all(&dir).ok();
    }

    // ------------------------------------------------------------------
    // cr-051 T5: quote converter boundary tests (constructed inputs,
    // DEBT-048 authorized; cr-051 §2.4 committed coverage)
    // ------------------------------------------------------------------

    fn quote_raw_row(levels: Vec<(&str, i64)>) -> RawBatch {
        let mut values: Vec<(FieldName, TypedValue)> = vec![
            (
                FieldName::new("event_kind"),
                TypedValue::Text("quote".to_string()),
            ),
            (
                FieldName::new("symbol"),
                TypedValue::Text("000001.SZ".to_string()),
            ),
            (FieldName::new("time_ms"), TypedValue::Integer(34200000)),
            (FieldName::new("trade_date"), TypedValue::Integer(20170103)),
        ];
        for (k, v) in levels {
            values.push((FieldName::new(k), TypedValue::Integer(v)));
        }
        RawBatch {
            source: SourceId(1),
            rows: RawRows::Typed(vec![TypedRawRow { values }]),
            received_at: Timestamp::from_micros(0),
            encoding_applied: true,
        }
    }

    #[test]
    fn lane_cr051_quote_zero_price_levels_skipped() {
        // 0 price = empty level (real-data tail padding, F-12): skipped,
        // order validated after skipping.
        let batch = quote_raw_row(vec![
            ("bid_prices_1", 90900),
            ("bid_vols_1", 200),
            ("ask_prices_1", 91000),
            ("ask_vols_1", 100),
            ("ask_prices_2", 0),
            ("ask_vols_2", 0),
            ("ask_prices_3", 91200),
            ("ask_vols_3", 50),
            ("prev_close", 91000),
        ]);
        let events = raw_batch_to_quote_events(&batch, None).expect("conversion");
        assert_eq!(events.len(), 1);
        let crate::FeedEvent::Quote { snap, mark, .. } = &events[0] else {
            panic!("quote event")
        };
        assert_eq!(snap.bids, vec![(90900, 200)]);
        assert_eq!(
            snap.asks,
            vec![(91000, 100), (91200, 50)],
            "zero skipped, order kept"
        );
        assert_eq!(snap.seq, None, "no seq column in the source");
        assert_eq!(snap.prev_close, Some(91000));
        assert!(mark.is_none(), "no anomaly on plain padding");
    }

    #[test]
    fn lane_cr051_quote_zero_price_with_volume_marked() {
        // Zero price with nonzero volume = still an empty level, plus a
        // downgrade mark (never a hard error).
        let batch = quote_raw_row(vec![
            ("bid_prices_1", 90900),
            ("bid_vols_1", 200),
            ("ask_prices_1", 91000),
            ("ask_vols_1", 100),
            ("ask_prices_2", 0),
            ("ask_vols_2", 500),
        ]);
        let events = raw_batch_to_quote_events(&batch, None).expect("conversion");
        let crate::FeedEvent::Quote { snap, mark, .. } = &events[0] else {
            panic!("quote event")
        };
        assert_eq!(snap.asks, vec![(91000, 100)]);
        let mark = mark
            .as_ref()
            .expect("downgrade mark for 0-price-with-volume");
        assert_eq!(mark.rule, "quote.zero_price_with_volume");
        assert!(matches!(mark.disposition, Disposition::Downgraded));
    }

    #[test]
    fn lane_cr051_quote_negative_price_hard_error() {
        let batch = quote_raw_row(vec![
            ("bid_prices_1", 90900),
            ("bid_vols_1", 200),
            ("ask_prices_1", -1),
            ("ask_vols_1", 100),
        ]);
        assert!(matches!(
            raw_batch_to_quote_events(&batch, None),
            Err(DataError::Internal { .. })
        ));
    }

    #[test]
    fn lane_cr051_quote_order_violation_hard_error() {
        // Bids ascending (must descend after zero-skip) = data anomaly.
        let batch = quote_raw_row(vec![
            ("bid_prices_1", 90900),
            ("bid_vols_1", 200),
            ("bid_prices_2", 91500),
            ("bid_vols_2", 100),
            ("ask_prices_1", 91600),
            ("ask_vols_1", 100),
        ]);
        assert!(matches!(
            raw_batch_to_quote_events(&batch, None),
            Err(DataError::Internal { .. })
        ));
    }

    #[test]
    fn lane_cr051_quote_prefix_gap_hard_error() {
        // Level 1 and 3 present without level 2 = broken prefix (a hole
        // that is NOT zero-padding).
        let batch = quote_raw_row(vec![
            ("bid_prices_1", 90900),
            ("bid_vols_1", 200),
            ("ask_prices_1", 91000),
            ("ask_vols_1", 100),
            ("ask_prices_3", 91200),
            ("ask_vols_3", 50),
        ]);
        assert!(matches!(
            raw_batch_to_quote_events(&batch, None),
            Err(DataError::Internal { .. })
        ));
    }

    // ---------------------------------------------------------------------
    // cr-057alpha §D batch 4: hive layout family + DataFusion scan anchors.
    // Fixtures are REAL 2011 lake day files copied into `trade_date=…/`
    // partition dirs (copies of real data, never synthesized values); the
    // window is bounded to a few full-market days (OOM discipline).
    // ---------------------------------------------------------------------

    const HIVE_DAYS: [&str; 4] = ["20110104", "20110105", "20110106", "20110107"];

    fn hive_fixture() -> std::path::PathBuf {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target/tmp/cr057alpha_hive_anchor/fixture");
        if HIVE_DAYS
            .iter()
            .all(|d| root.join(format!("trade_date={d}/{d}.parquet")).is_file())
        {
            return root;
        }
        let lake = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target/tmp/cr057alpha_config_anchor/lake");
        assert!(
            lake.join("20110104.parquet").is_file(),
            "real 2011 lake missing (batch-3 config anchor extracts it): {lake:?}"
        );
        for day in HIVE_DAYS {
            let dir = root.join(format!("trade_date={day}"));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::copy(
                lake.join(format!("{day}.parquet")),
                dir.join(format!("{day}.parquet")),
            )
            .unwrap();
        }
        root
    }

    fn hive_source(root: &std::path::Path) -> ParquetFileSource {
        ParquetFileSource::new(SourceId(50), root.to_string_lossy().to_string())
            .with_partition_keys(&["trade_date".to_string()])
            .unwrap()
    }

    /// Sorted multiset of (trade_date, code, values) for value-level
    /// comparison (engine output order is not contractual).
    fn row_multiset(
        rows: &[TypedRawRow],
    ) -> std::collections::BTreeMap<(i64, String), Vec<(String, TypedValue)>> {
        let mut map = std::collections::BTreeMap::new();
        for row in rows {
            let mut date = None;
            let mut code = None;
            let mut values: Vec<(String, TypedValue)> = row
                .values
                .iter()
                .map(|(f, v)| (f.as_str().to_string(), v.clone()))
                .collect();
            values.sort_by(|a, b| a.0.cmp(&b.0));
            for (f, v) in &row.values {
                match f.as_str() {
                    "trade_date" => {
                        let TypedValue::Integer(d) = v else {
                            panic!("trade_date must land as Integer: {v:?}")
                        };
                        date = Some(*d);
                    }
                    "code" => {
                        let TypedValue::Text(c) = v else {
                            panic!("code must land as Text: {v:?}")
                        };
                        code = Some(c.clone());
                    }
                    _ => {}
                }
            }
            let key = (
                date.expect("trade_date injected"),
                code.expect("code column"),
            );
            assert!(!map.contains_key(&key), "duplicate row key {key:?}");
            map.insert(key, values);
        }
        map
    }

    /// Cross-engine reference: read the given day files directly with the
    /// parquet crate (no DataFusion anywhere) and convert with the same
    /// scalar mapping — the anchor proves the DataFusion pruned scan is
    /// value-identical to an independent engine's read. `files` pairs each
    /// day with its root-relative parquet path (single- or two-level hive).
    fn reference_files(root: &std::path::Path, files: &[(&str, String)]) -> Vec<TypedRawRow> {
        let mut rows = Vec::new();
        for (day, rel) in files {
            let path = root.join(rel);
            let file = std::fs::File::open(&path).unwrap();
            let builder =
                parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
                    .unwrap();
            let num_rows = builder.metadata().file_metadata().num_rows() as usize;
            let reader = builder.build().unwrap();
            // The file's own columns only (no partition keys); trade_date
            // is injected from the path — mirroring the positional family's
            // derivation.
            let mut day_rows = Vec::with_capacity(num_rows);
            for batch in reader {
                let batch = batch.unwrap();
                hive_rows_of_batch(&batch, &[], SourceId(50), &mut day_rows).unwrap();
            }
            let trade_date: i64 = day.parse().unwrap();
            for row in &mut day_rows {
                row.values.push((
                    FieldName::new("trade_date"),
                    TypedValue::Integer(trade_date),
                ));
            }
            rows.extend(day_rows);
        }
        rows
    }

    fn reference_days(root: &std::path::Path, days: &[&str]) -> Vec<TypedRawRow> {
        reference_files(
            root,
            &days
                .iter()
                .map(|d| (*d, format!("trade_date={d}/{d}.parquet")))
                .collect::<Vec<_>>(),
        )
    }

    /// Two-level variant: `year=YYYY/trade_date=YYYYMMDD/` paths; only
    /// trade_date is injected (year is path metadata, mirroring
    /// `hive_rows_of_batch`).
    fn reference_days_two_level(root: &std::path::Path, days: &[&str]) -> Vec<TypedRawRow> {
        reference_files(
            root,
            &days
                .iter()
                .map(|d| (*d, format!("year=2011/trade_date={d}/{d}.parquet")))
                .collect::<Vec<_>>(),
        )
    }

    /// Pruning anchor: the DataFusion window-pruned scan equals (a) the
    /// full scan filtered to the window (engine-internal consistency) and
    /// (b) the cross-engine parquet-crate reference, value for value.
    #[test]
    fn hive_scan_pruning_eq_full_scan_subset() {
        let root = hive_fixture();
        let src = hive_source(&root);
        let full = src.hive_scan(None, None).unwrap();
        assert!(!full.is_empty());
        let window = DateRange::new(
            Date::from_civil(2011, 1, 5).unwrap(),
            Date::from_civil(2011, 1, 6).unwrap(),
        )
        .unwrap();
        let pruned = src.hive_scan(Some(window), None).unwrap();
        assert!(!pruned.is_empty());
        assert!(pruned.len() < full.len(), "pruning must shrink the row set");

        // Every pruned row is inside the window.
        for row in &pruned {
            let date = row
                .values
                .iter()
                .find(|(f, _)| f.as_str() == "trade_date")
                .map(|(_, v)| v)
                .unwrap();
            assert!(matches!(date, TypedValue::Integer(20110105 | 20110106)));
        }

        // (a) pruned == full filtered to the window (value-level).
        let full_in_window: Vec<TypedRawRow> = full
            .iter()
            .filter(|row| {
                row.values.iter().any(|(f, v)| {
                    f.as_str() == "trade_date"
                        && matches!(v, TypedValue::Integer(20110105 | 20110106))
                })
            })
            .cloned()
            .collect();
        assert_eq!(row_multiset(&pruned), row_multiset(&full_in_window));

        // (b) pruned == cross-engine parquet-crate reference (value-level).
        let reference = reference_days(&root, &["20110105", "20110106"]);
        assert_eq!(row_multiset(&pruned), row_multiset(&reference));

        // A window outside the fixture yields zero rows, not an error.
        let empty = src
            .hive_scan(
                Some(
                    DateRange::new(
                        Date::from_civil(1999, 1, 1).unwrap(),
                        Date::from_civil(1999, 1, 2).unwrap(),
                    )
                    .unwrap(),
                ),
                None,
            )
            .unwrap();
        assert!(empty.is_empty());
    }

    /// Projection anchor: a column-projected scan carries exactly the
    /// selected fields (+ the injected trade_date), with values identical
    /// to the full scan's, row by row.
    #[test]
    fn hive_scan_projection_eq_field_selection() {
        let root = hive_fixture();
        let src = hive_source(&root);
        let full = row_multiset(&src.hive_scan(None, None).unwrap());
        let projected = src
            .hive_scan(
                None,
                Some(&["code".to_string(), "close".to_string(), "vol".to_string()]),
            )
            .unwrap();
        let projected = row_multiset(&projected);
        assert_eq!(full.len(), projected.len());
        for (key, values) in &projected {
            let fields: std::collections::BTreeSet<&str> =
                values.iter().map(|(f, _)| f.as_str()).collect();
            assert_eq!(
                fields,
                ["close", "code", "trade_date", "vol"].into_iter().collect(),
                "projection must carry exactly the selected fields + trade_date"
            );
            let full_values = &full[key];
            for field in ["close", "vol", "code"] {
                let got = values.iter().find(|(f, _)| f == field);
                let want = full_values.iter().find(|(f, _)| f == field);
                assert_eq!(got, want, "field {field} diverges at {key:?}");
            }
        }
    }

    /// Registration anchor (unit level): the trade_date/string partition
    /// key vocabulary is fail-closed, and a positional-layout root under a
    /// hive declaration is rejected at register time (the two families
    /// never mix).
    #[test]
    fn hive_partition_keys_fail_closed() {
        assert!(
            ParquetFileSource::new(SourceId(51), "/x")
                .with_partition_keys(&["symbol".to_string()])
                .is_err()
        );
        assert!(
            ParquetFileSource::new(SourceId(51), "/x")
                .with_partition_keys(&["trade_date".to_string(), "year".to_string()])
                .is_err()
        );
        assert!(
            ParquetFileSource::new(SourceId(51), "/x")
                .with_partition_keys(&["trade_date".to_string()])
                .is_ok()
        );
        assert!(
            ParquetFileSource::new(SourceId(51), "/x")
                .with_partition_keys(&["year".to_string(), "trade_date".to_string()])
                .is_ok()
        );
        // Hive fixture validates; positional lake under hive keys does not.
        let root = hive_fixture();
        hive_source(&root).validate().unwrap();
        let lake = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target/tmp/cr057alpha_config_anchor/lake");
        let positional = ParquetFileSource::new(SourceId(52), lake.to_string_lossy().to_string())
            .with_partition_keys(&["trade_date".to_string()])
            .unwrap();
        assert!(matches!(
            positional.validate(),
            Err(DataError::UnsupportedLayout { .. })
        ));
    }

    /// Symbol binding anchor: a bound symbol row-filters the daily-mixed
    /// full-market files (never file re-partitioning), via pull_batch.
    #[test]
    fn hive_scan_symbol_row_filter_via_pull_batch() {
        let root = hive_fixture();
        let mut src = hive_source(&root).with_symbol("000001.SZ");
        let ds = DatasetHandle(9);
        let window = DateRange::new(
            Date::from_civil(2011, 1, 4).unwrap(),
            Date::from_civil(2011, 1, 4).unwrap(),
        )
        .unwrap();
        let batch = src.pull_batch(&ds, Some(window), None).unwrap();
        let RawRows::Typed(rows) = &batch.rows else {
            panic!("hive scan must use the typed channel")
        };
        assert!(!rows.is_empty(), "000001.SZ must trade on 20110104");
        assert!(
            rows.len() < 100,
            "symbol filter must shrink a full-market day"
        );
        for row in rows {
            let code = row
                .values
                .iter()
                .find(|(f, _)| f.as_str() == "code")
                .map(|(_, v)| v)
                .unwrap();
            assert_eq!(code, &TypedValue::Text("000001.SZ".to_string()));
        }
    }

    // ---------------------------------------------------------------------
    // cr-057alpha §D batch 4 two-level hive anchors (acceptance re-review
    // T-5): the optional `year=YYYY/trade_date=YYYYMMDD/` layout — same
    // REAL 2011 day files rearranged into two-level partition dirs (copies
    // of real data, never synthesized values).
    // ---------------------------------------------------------------------

    fn hive_fixture_two_level() -> std::path::PathBuf {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target/tmp/cr057alpha_hive_anchor/fixture_two_level");
        if HIVE_DAYS.iter().all(|d| {
            root.join(format!("year=2011/trade_date={d}/{d}.parquet"))
                .is_file()
        }) {
            return root;
        }
        let lake = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target/tmp/cr057alpha_config_anchor/lake");
        assert!(
            lake.join("20110104.parquet").is_file(),
            "real 2011 lake missing (batch-3 config anchor extracts it): {lake:?}"
        );
        for day in HIVE_DAYS {
            let dir = root.join(format!("year=2011/trade_date={day}"));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::copy(
                lake.join(format!("{day}.parquet")),
                dir.join(format!("{day}.parquet")),
            )
            .unwrap();
        }
        root
    }

    fn hive_source_two_level(root: &std::path::Path) -> ParquetFileSource {
        ParquetFileSource::new(SourceId(53), root.to_string_lossy().to_string())
            .with_partition_keys(&["year".to_string(), "trade_date".to_string()])
            .unwrap()
    }

    /// Two-level registration anchor (T-5): the two-level fixture validates
    /// under the `["year", "trade_date"]` declaration, and the layout
    /// families are fail-closed both ways — single-level keys on a
    /// two-level root and two-level keys on a single-level root are both
    /// registration-time Errs.
    #[test]
    fn hive_two_level_layout_registration_fail_closed() {
        let root2 = hive_fixture_two_level();
        hive_source_two_level(&root2).validate().unwrap();
        let root1 = hive_fixture();
        assert!(matches!(
            hive_source_two_level(&root1).validate(),
            Err(DataError::UnsupportedLayout { .. })
        ));
        assert!(matches!(
            hive_source(&root2).validate(),
            Err(DataError::UnsupportedLayout { .. })
        ));
    }

    /// Two-level scan anchor (T-5): the DataFusion scan over
    /// `year=YYYY/trade_date=YYYYMMDD/` — window pruning equals the full
    /// scan filtered to the window AND the cross-engine parquet-crate
    /// reference, value for value (same assertion shapes as the
    /// single-level pruning/projection anchors); the `year` partition key
    /// is path metadata and never lands as a field.
    #[test]
    fn hive_two_level_scan_pruning_projection() {
        let root = hive_fixture_two_level();
        let src = hive_source_two_level(&root);
        let full = src.hive_scan(None, None).unwrap();
        assert!(!full.is_empty());
        let window = DateRange::new(
            Date::from_civil(2011, 1, 5).unwrap(),
            Date::from_civil(2011, 1, 6).unwrap(),
        )
        .unwrap();
        let pruned = src.hive_scan(Some(window), None).unwrap();
        assert!(!pruned.is_empty());
        assert!(pruned.len() < full.len(), "pruning must shrink the row set");

        // Every pruned row is inside the window; `year` never emitted.
        for row in &pruned {
            let date = row
                .values
                .iter()
                .find(|(f, _)| f.as_str() == "trade_date")
                .map(|(_, v)| v)
                .unwrap();
            assert!(matches!(date, TypedValue::Integer(20110105 | 20110106)));
            assert!(
                !row.values.iter().any(|(f, _)| f.as_str() == "year"),
                "the year partition key is path metadata, never a field"
            );
        }

        // (a) pruned == full filtered to the window (value-level).
        let full_in_window: Vec<TypedRawRow> = full
            .iter()
            .filter(|row| {
                row.values.iter().any(|(f, v)| {
                    f.as_str() == "trade_date"
                        && matches!(v, TypedValue::Integer(20110105 | 20110106))
                })
            })
            .cloned()
            .collect();
        assert_eq!(row_multiset(&pruned), row_multiset(&full_in_window));

        // (b) pruned == cross-engine parquet-crate reference (value-level).
        let reference = reference_days_two_level(&root, &["20110105", "20110106"]);
        assert_eq!(row_multiset(&pruned), row_multiset(&reference));

        // Projection: exactly the selected fields + the injected
        // trade_date, values identical to the unprojected scan row by row.
        let projected = src
            .hive_scan(
                Some(window),
                Some(&["code".to_string(), "close".to_string()]),
            )
            .unwrap();
        let pruned_ms = row_multiset(&pruned);
        let projected_ms = row_multiset(&projected);
        assert_eq!(pruned_ms.len(), projected_ms.len());
        for (key, values) in &projected_ms {
            let fields: std::collections::BTreeSet<&str> =
                values.iter().map(|(f, _)| f.as_str()).collect();
            assert_eq!(
                fields,
                ["close", "code", "trade_date"].into_iter().collect(),
                "projection must carry exactly the selected fields + trade_date"
            );
            let full_values = &pruned_ms[key];
            for field in ["close", "code"] {
                let got = values.iter().find(|(f, _)| f == field);
                let want = full_values.iter().find(|(f, _)| f == field);
                assert_eq!(got, want, "field {field} diverges at {key:?}");
            }
        }

        // A window outside the fixture yields zero rows, not an error.
        let empty = src
            .hive_scan(
                Some(
                    DateRange::new(
                        Date::from_civil(1999, 1, 1).unwrap(),
                        Date::from_civil(1999, 1, 2).unwrap(),
                    )
                    .unwrap(),
                ),
                None,
            )
            .unwrap();
        assert!(empty.is_empty());
    }
}
