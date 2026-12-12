//! Parquet directory/file layout contracts, Arrow scalar extractors, Hive leaf discovery,
//! and `ParquetFileSource` configuration builders (L1).

use crate::schema::types::*;
use alfars_core::time::{Date, DateRange, Timestamp};
use arrow::array::Array;

pub(super) fn extract_arrow_dict_str(col: &dyn Array, row: usize) -> Option<&str> {
    use arrow::array::{DictionaryArray, LargeStringArray, StringArray, StringViewArray};
    use arrow::datatypes::{Int8Type, Int16Type, Int32Type, UInt8Type, UInt16Type, UInt32Type};

    fn lookup_val(values: &dyn Array, idx: usize) -> Option<&str> {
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

// ---------------------------------------------------------------------------
// Parquet FileScan (real tick parquet).
// ---------------------------------------------------------------------------

/// Declared physical storage layout for [`ParquetFileSource`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum ParquetLayout {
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

pub(super) const PARQUET_LAYOUT_HINT: &str = " (accepted parquet layouts: Hive trade_date=YYYYMMDD/*.parquet with partition_keys=[\"trade_date\"] or [\"year\", \"trade_date\"]; positional YYYYMMDD.parquet or YYYY/MM/DD/*.parquet with partition_keys=[]; flat 1d panel file with params.layout=\"1d_panel\"; Q1 PIT panel file with params.layout=\"panel_file\"; standalone calendar file with params.layout=\"calendar_file\")";

pub struct ParquetFileSource {
    pub(super) id: SourceId,
    pub(super) root: String,
    /// Per-symbol partition binding (cr-050): symbol filter for date dirs;
    /// None = full (daily-mixed semantics, row-level filter downstream).
    pub(super) symbol: Option<String>,
    /// cr-057alpha batch 3: rename-increment schema map assembled by the
    /// TOML startup config (empty = no mapping, pre-config behavior).
    pub(super) schema_map: SourceSchemaMap,
    /// cr-057alpha §D batch 4: hive partition keys declared by the TOML
    /// config. Empty = positional date-leaf family (manual scan, migration
    /// period); non-empty = hive family (native Arrow/Parquet engine). The engine
    /// choice is declaration-driven, never directory-shape sniffing.
    pub(super) partition_keys: Vec<String>,
    /// Declared storage layout (config `params.layout`), never sniffed.
    pub(super) layout: ParquetLayout,
}

impl ParquetFileSource {
    pub fn new(id: SourceId, root: impl Into<String>) -> Self {
        Self {
            id,
            root: root.into(),
            symbol: None,
            schema_map: SourceSchemaMap { entries: vec![] },
            partition_keys: vec![],
            layout: ParquetLayout::DateLeafOrHive,
        }
    }

    /// cr-057alpha §D batch 4 hive registration validation (fail-closed):
    /// the only admitted partition key is `trade_date` — single level
    /// `trade_date=YYYYMMDD/` or the optional two-level
    /// `year=YYYY/trade_date=YYYYMMDD/` (directory order = partition column
    /// order). The partition column TYPE is string `YYYYMMDD` by
    /// construction (fixed-width string: lexicographic order = time order),
    /// declared at scan time; anything else is an explicit Err.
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
        self.partition_keys = keys.to_vec();
        Ok(self)
    }

    /// Builder: the config-assembled schema map (rename increment +
    /// in-contract passthrough), reported through `capabilities`.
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
                    crate::schema::master::cn_equity_sessions(date)?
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

    pub fn with_symbol(mut self, symbol: impl Into<String>) -> Self {
        self.symbol = Some(symbol.into());
        self
    }
}

// ---------------------------------------------------------------------------

/// Layout shape for a file-based source (cr-050 A-06; self-describing
/// names — these are FILE LAYOUT shapes, not market-data Level-1/2:
/// per-symbol partition dirs vs single-day mixed files).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
pub(super) fn parse_date_leaf(
    name: &str,
    year: Option<&str>,
    month: Option<&str>,
) -> Option<(i32, u8, u8)> {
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

pub(super) fn date_in_window(date: (i32, u8, u8), window: Option<DateRange>) -> bool {
    let Some(w) = window else {
        return true;
    };
    let Some(d) = Date::from_civil(date.0, date.1, date.2) else {
        return false;
    };
    d >= w.start() && d <= w.end()
}

fn is_digits(name: &str, len: usize) -> bool {
    name.len() == len && name.chars().all(|c| c.is_ascii_digit())
}

/// Validate a year parent directory (4-digit): contains date leaves
/// (YYYYMMDD or MMDD files/dirs) and/or month parents (2-digit).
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
            let month: u8 = name.parse().map_err(|_| DataError::UnsupportedLayout {
                source,
                layout: format!("{}: invalid month {name}", entry.path().display()),
            })?;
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

fn name_of_leaf_year(dir: &std::path::Path) -> String {
    dir.file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default()
}

/// Validate a month parent directory (2-digit): contains date leaves
/// (YYYYMMDD / MMDD / DD).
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

fn has_symbol_subdir(dir: &std::path::Path) -> bool {
    std::fs::read_dir(dir)
        .map(|it| it.flatten().any(|e| e.path().is_dir()))
        .unwrap_or(false)
}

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
pub(super) fn validate_panel_file(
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

pub(super) fn validate_1d_panel_file(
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

pub(super) fn validate_calendar_file(root: &str, source: SourceId) -> Result<(), DataError> {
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

pub(super) fn extract_arrow_str(col: &dyn Array, row: usize) -> Option<String> {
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
    } else {
        col.as_any()
            .downcast_ref::<arrow::array::StringViewArray>()
            .map(|a| a.value(row).to_string())
    }
}

pub(super) fn extract_arrow_f64(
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

pub(super) fn parse_flexible_date_str(text: &str) -> Option<Date> {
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

pub(super) fn parse_yyyymmdd_int(value: i64) -> Option<Date> {
    if !(10_000_000..=99_999_999).contains(&value) {
        return None;
    }
    Date::from_civil(
        (value / 10_000) as i32,
        ((value / 100) % 100) as u8,
        (value % 100) as u8,
    )
}

pub(super) fn extract_arrow_date(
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

pub(super) fn push_arrow_scalar(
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
pub(super) fn validate_hive_layout(
    root: &str,
    keys: &[String],
    source: SourceId,
) -> Result<(), DataError> {
    let mut found = false;
    let Some(first) = keys.first() else {
        return Err(DataError::UnsupportedLayout {
            source,
            layout: format!("{root}: hive layout requires at least one partition key"),
        });
    };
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

/// Extract a UTF-8 string scalar from any Arrow string or dictionary column.
pub(super) fn arrow_str_at(col: &dyn Array, row: usize) -> Option<&str> {
    if col.is_null(row) {
        return None;
    }
    if let Some(a) = col.as_any().downcast_ref::<arrow::array::StringArray>() {
        return Some(a.value(row));
    }
    if let Some(a) = col
        .as_any()
        .downcast_ref::<arrow::array::LargeStringArray>()
    {
        return Some(a.value(row));
    }
    if let Some(a) = col.as_any().downcast_ref::<arrow::array::StringViewArray>() {
        return Some(a.value(row));
    }
    extract_arrow_dict_str(col, row)
}

/// Deterministically discover hive leaf partition directories `(YYYYMMDD, dir_path)`.
pub(super) fn discover_hive_leaves(
    root: &str,
    keys: &[String],
    source: SourceId,
) -> Result<Vec<(String, std::path::PathBuf)>, DataError> {
    let transport = |reason: String| DataError::Transport { source, reason };
    let mut leaves: Vec<(String, std::path::PathBuf)> = Vec::new();
    if keys.len() == 2 {
        for year in std::fs::read_dir(root).map_err(|e| transport(format!("read {root}: {e}")))? {
            let year = year.map_err(|e| transport(e.to_string()))?;
            if !year.path().is_dir() {
                continue;
            }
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
    Ok(leaves)
}

/// Bounded schema sampling (cr-057alpha batch 5): read ONE in-window
/// parquet file's arrow schema (or any leaf for empty-window scans).
pub(super) fn sample_hive_schema_from_leaves(
    leaves: &[(String, std::path::PathBuf)],
    bound: Option<&(String, String)>,
    root: &str,
    source: SourceId,
) -> Result<arrow::datatypes::SchemaRef, DataError> {
    let transport = |reason: String| DataError::Transport { source, reason };
    let first_parquet = |dir: &std::path::Path| -> Option<std::path::PathBuf> {
        let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
            .ok()?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "parquet"))
            .collect();
        files.sort();
        files.into_iter().next()
    };
    let mut any: Option<std::path::PathBuf> = None;
    let mut in_window: Option<std::path::PathBuf> = None;
    for (day, dir) in leaves {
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
pub(super) fn collect_year(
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

pub(super) fn collect_month(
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

pub(super) fn collect_leaf(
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
pub(super) fn partition_date_of(path: &std::path::Path) -> Option<(i32, u8, u8)> {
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
pub(super) fn partition_symbol_of(path: &std::path::Path) -> Option<String> {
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
pub(super) fn event_kind_of(path: &std::path::Path) -> Option<&'static str> {
    match path.file_stem().map(|s| s.to_string_lossy().to_string()) {
        Some(stem) if stem == "trades" => Some("trade"),
        Some(stem) if stem == "snapshots" => Some("quote"),
        _ => None,
    }
}
