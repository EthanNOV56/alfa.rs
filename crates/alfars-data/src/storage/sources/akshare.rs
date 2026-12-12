//! Pure-Rust read-only AkShare Hive data source (`SourceKind::AkShare`, L1).
//!
//! Reads the canonical `.data/akshare` Hive lake written by `fetch-akshare`
//! (`alfars-cli`) or `alfars.akshare` with zero Python dependencies:
//! - Acquires the unified shared [`FetchLock`] (`_fetch.lock`) during reads.
//! - Loads `_akshare_state.json` via `O_NOFOLLOW | O_NONBLOCK` bounded reads,
//!   rejecting `pending_run` markers and torn-read `last_observed_at` drift.
//! - Intersects `hive/trade_cal/trade_cal.parquet` open sessions with table
//!   `[min_date, max_date]` and requested `window`, failing closed on internal
//!   missing partitions.
//! - Optionally joins same-date `hive/industry_snapshot/trade_date=YYYYMMDD/YYYYMMDD.parquet`
//!   valuation columns (`pe_ttm`, `pb`, `total_mv`, `circ_mv`) strictly on matching
//!   `trade_date` (never backfilling across dates).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use alfars_core::time::{Date, DateRange, Timestamp};
use arrow::record_batch::RecordBatch;
use chrono::{NaiveDate, NaiveDateTime};
use serde::Deserialize;

use super::parquet_layout::{extract_arrow_date, extract_arrow_f64, extract_arrow_str};
use super::tushare::FetchLock;
use super::tushare::hive::{
    checked_partition_file, full_product, read_parquet, validate_date_component,
};
use crate::schema::master::cn_equity_sessions;
use crate::{
    BoundCalendar, CalendarDay, CalendarFacts, CalendarKind, CalendarVersion, Capability,
    DataError, DataSource, DatasetHandle, DayTag, FieldName, RawBatch, RawRows, ReferenceKind,
    SourceCapabilities, SourceId, SourceSchemaMap, SubscriptionList, SyncCursor, TypedRawRow,
    TypedValue,
};

const MAX_STATE_BYTES: usize = 16 * 1024 * 1024;

const DAILY_PHYSICAL_COLUMNS: [&str; 12] = [
    "ts_code",
    "trade_date",
    "open",
    "high",
    "low",
    "close",
    "prev_close",
    "volume",
    "amount",
    "adj_factor",
    "turnover_rate",
    "vwap",
];

const DAILY_NUMERIC_COLUMNS: [&str; 10] = [
    "open",
    "high",
    "low",
    "close",
    "prev_close",
    "volume",
    "amount",
    "adj_factor",
    "turnover_rate",
    "vwap",
];

const INDUSTRY_SNAPSHOT_COLUMNS: [&str; 4] = ["pe_ttm", "pb", "total_mv", "circ_mv"];

/// Product family read by [`AkShareHiveSource`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AkShareProduct {
    #[default]
    Stock,
    Etf,
    Index,
    Calendar,
}

impl AkShareProduct {
    /// Canonical Hive table directory name under `<root>/hive/`.
    pub fn table_name(self) -> &'static str {
        match self {
            Self::Stock => "stock_daily",
            Self::Etf => "etf_daily",
            Self::Index => "index_daily",
            Self::Calendar => "trade_cal",
        }
    }
}

#[derive(Debug, Deserialize)]
struct AkShareState {
    version: u32,
    #[serde(default)]
    tables: BTreeMap<String, AkShareTableState>,
}

#[derive(Debug, Deserialize)]
struct AkShareTableState {
    #[serde(default)]
    last_observed_at: Option<String>,
    #[serde(default)]
    min_date: Option<String>,
    #[serde(default)]
    max_date: Option<String>,
    #[serde(default)]
    pending_run: Option<serde_json::Value>,
}

type IndustrySnapshot = (RecordBatch, HashMap<String, usize>);

struct VerifiedTableState {
    observed_text: String,
    observed_at: Timestamp,
    min_date: Option<Date>,
    max_date: Option<Date>,
}

/// Read-only physical daily-bar and trading-calendar source over a durable
/// `.data/akshare` Hive lake.
pub struct AkShareHiveSource {
    id: SourceId,
    root: PathBuf,
    product: AkShareProduct,
    symbols: BTreeSet<String>,
    schema_map: SourceSchemaMap,
    derived_fields: Vec<FieldName>,
}

impl AkShareHiveSource {
    pub fn new(id: SourceId, root: impl Into<PathBuf>) -> Self {
        Self {
            id,
            root: root.into(),
            product: AkShareProduct::Stock,
            symbols: BTreeSet::new(),
            schema_map: SourceSchemaMap { entries: vec![] },
            derived_fields: vec![],
        }
    }

    pub fn with_product(mut self, product: AkShareProduct) -> Self {
        self.product = product;
        self
    }

    pub fn with_symbols(mut self, symbols: Vec<String>) -> Self {
        self.symbols = symbols.into_iter().collect();
        self
    }

    pub fn with_schema_map(mut self, mut schema_map: SourceSchemaMap) -> Self {
        // AkShare Hive Parquet columns are already converted once at write time
        // into canonical units (shares, CNY, decimal ratio), so no ingest
        // unit rescaling is applied.
        for entry in &mut schema_map.entries {
            entry.unit_from = None;
        }
        self.schema_map = schema_map;
        self
    }

    pub fn with_derived_fields(mut self, derived_fields: Vec<FieldName>) -> Self {
        self.derived_fields = derived_fields;
        self
    }

    fn hive_dir(&self) -> PathBuf {
        self.root.join("hive")
    }

    fn state_path(&self) -> PathBuf {
        self.root.join("_akshare_state.json")
    }

    fn source_error(&self, reason: impl Into<String>) -> DataError {
        DataError::Transport {
            source: self.id,
            reason: reason.into(),
        }
    }

    fn acquire_shared_lock(&self) -> Result<FetchLock, DataError> {
        if !self.root.is_dir() {
            return Err(self.source_error(format!(
                "AkShare lake root {} does not exist or is not a directory",
                self.root.display()
            )));
        }
        FetchLock::acquire(&self.root).map_err(|error| {
            self.source_error(format!(
                "cannot acquire shared AkShare fetch lock under {}: {error:#}",
                self.root.display()
            ))
        })
    }

    fn load_state(&self) -> Result<AkShareState, DataError> {
        let path = self.state_path();
        let bytes = crate::storage::fs_read::read_regular_nofollow_opt(&path, MAX_STATE_BYTES)
            .map_err(|error| {
                self.source_error(format!(
                    "AkShare state {} is unreadable: {error}",
                    path.display()
                ))
            })?
            .ok_or_else(|| {
                self.source_error(format!("AkShare state {} is missing", path.display()))
            })?;
        let state: AkShareState = serde_json::from_slice(&bytes).map_err(|error| {
            self.source_error(format!(
                "AkShare state {} is invalid JSON: {error}",
                path.display()
            ))
        })?;
        if state.version != 1 {
            return Err(self.source_error(format!(
                "unsupported AkShare state version {} (expected 1)",
                state.version
            )));
        }
        Ok(state)
    }

    fn verify_table_state(
        &self,
        state: &AkShareState,
        table: &str,
    ) -> Result<VerifiedTableState, DataError> {
        let entry = state.tables.get(table).ok_or_else(|| {
            self.source_error(format!("AkShare prerequisite {table} has no state entry"))
        })?;
        if entry
            .pending_run
            .as_ref()
            .is_some_and(|value| !value.is_null())
        {
            return Err(self.source_error(format!(
                "AkShare prerequisite {table} has a durable pending run; reads are blocked until it completes"
            )));
        }
        let observed_text = entry.last_observed_at.clone().ok_or_else(|| {
            self.source_error(format!(
                "AkShare prerequisite {table} has no last_observed_at"
            ))
        })?;
        let observed_at = parse_observed_at(&observed_text).map_err(|reason| {
            self.source_error(format!(
                "AkShare prerequisite {table} has invalid last_observed_at {observed_text:?}: {reason}"
            ))
        })?;
        let min_date = entry
            .min_date
            .as_deref()
            .map(|text| {
                parse_yyyymmdd(text).map_err(|reason| {
                    self.source_error(format!(
                        "AkShare prerequisite {table} has invalid min_date {text:?}: {reason}"
                    ))
                })
            })
            .transpose()?;
        let max_date = entry
            .max_date
            .as_deref()
            .map(|text| {
                parse_yyyymmdd(text).map_err(|reason| {
                    self.source_error(format!(
                        "AkShare prerequisite {table} has invalid max_date {text:?}: {reason}"
                    ))
                })
            })
            .transpose()?;
        if let (Some(lo), Some(hi)) = (min_date, max_date)
            && lo > hi
        {
            return Err(self.source_error(format!(
                "AkShare prerequisite {table} has inverted date bounds: min_date > max_date"
            )));
        }
        Ok(VerifiedTableState {
            observed_text,
            observed_at,
            min_date,
            max_date,
        })
    }

    fn validate_schema_map(&self) -> Result<(), DataError> {
        for entry in &self.schema_map.entries {
            let allow_snapshot = self.product == AkShareProduct::Stock
                && INDUSTRY_SNAPSHOT_COLUMNS.contains(&entry.source_column.as_str());
            if !DAILY_PHYSICAL_COLUMNS.contains(&entry.source_column.as_str()) && !allow_snapshot {
                return Err(DataError::UnknownReference {
                    kind: ReferenceKind::Field,
                    key: format!(
                        "{} (AkShare {:?} hive source cannot supply it)",
                        entry.source_column, self.product
                    ),
                });
            }
            let expected = match entry.source_column.as_str() {
                "ts_code" => "symbol",
                other => other,
            };
            if entry.field.as_str() != expected {
                return Err(DataError::UnsupportedLayout {
                    source: self.id,
                    layout: format!(
                        "unsupported AkShare mapping {} -> {}; expected {expected}",
                        entry.source_column,
                        entry.field.as_str()
                    ),
                });
            }
        }
        Ok(())
    }

    fn requested_columns(&self) -> HashSet<&str> {
        if self.schema_map.entries.is_empty() {
            DAILY_PHYSICAL_COLUMNS
                .into_iter()
                .filter(|col| *col != "vwap")
                .collect()
        } else {
            self.schema_map
                .entries
                .iter()
                .map(|entry| entry.source_column.as_str())
                .collect()
        }
    }

    fn projected_vendor_columns<'a>(&'a self, projected: Option<&[String]>) -> HashSet<&'a str> {
        let Some(fields) = projected else {
            return self.requested_columns();
        };
        let mut canonical_keep: HashSet<&str> = HashSet::with_capacity(fields.len() + 4);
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
            DAILY_PHYSICAL_COLUMNS
                .into_iter()
                .filter(|col| {
                    let canonical = match *col {
                        "ts_code" => "symbol",
                        other => other,
                    };
                    canonical_keep.contains(canonical)
                })
                .collect()
        } else {
            self.schema_map
                .entries
                .iter()
                .filter(|entry| canonical_keep.contains(entry.field.as_str()))
                .map(|entry| entry.source_column.as_str())
                .collect()
        }
    }

    fn prerequisites(&self) -> Vec<&'static str> {
        match self.product {
            AkShareProduct::Calendar => vec!["trade_cal"],
            other => vec!["trade_cal", other.table_name()],
        }
    }

    fn validate_products(&self) -> Result<(AkShareState, VerifiedTableState), DataError> {
        if self.product == AkShareProduct::Calendar {
            let state = self.load_state()?;
            let cal_state = self.verify_table_state(&state, "trade_cal")?;
            let cal_path = full_product(&self.hive_dir(), "trade_cal")
                .map_err(|error| self.source_error(error.to_string()))?;
            if !cal_path.is_file() {
                return Err(self.source_error(format!(
                    "AkShare trade_cal product {} is missing",
                    cal_path.display()
                )));
            }
            return Ok((state, cal_state));
        }

        self.validate_schema_map()?;
        let state = self.load_state()?;
        let _cal_state = self.verify_table_state(&state, "trade_cal")?;
        let table_state = self.verify_table_state(&state, self.product.table_name())?;

        let hive = self.hive_dir();
        let cal_path = full_product(&hive, "trade_cal")
            .map_err(|error| self.source_error(error.to_string()))?;
        if !cal_path.is_file() {
            return Err(self.source_error(format!(
                "AkShare trade_cal product {} is missing",
                cal_path.display()
            )));
        }
        let daily_dir = hive.join(self.product.table_name());
        if !daily_dir.is_dir() {
            return Err(self.source_error(format!(
                "AkShare partition tree {} is missing",
                daily_dir.display()
            )));
        }
        Ok((state, table_state))
    }

    fn observation_snapshot(
        &self,
        state: &AkShareState,
        track_industry_snapshot: bool,
    ) -> Result<Vec<(&'static str, String)>, DataError> {
        let mut snapshot = Vec::new();
        for table in self.prerequisites() {
            let verified = self.verify_table_state(state, table)?;
            snapshot.push((table, verified.observed_text));
        }
        if track_industry_snapshot && state.tables.contains_key("industry_snapshot") {
            let verified = self.verify_table_state(state, "industry_snapshot")?;
            snapshot.push(("industry_snapshot", verified.observed_text));
        }
        Ok(snapshot)
    }

    fn verify_observation_snapshot(
        &self,
        expected: &[(&'static str, String)],
        track_industry_snapshot: bool,
    ) -> Result<(), DataError> {
        let state = self.load_state()?;
        let current = self.observation_snapshot(&state, track_industry_snapshot)?;
        if current != expected {
            return Err(self.source_error(format!(
                "AkShare prerequisites changed during read; expected {expected:?}, current {current:?}"
            )));
        }
        Ok(())
    }

    fn read_trade_calendar(&self) -> Result<BTreeMap<Date, bool>, DataError> {
        let path = full_product(&self.hive_dir(), "trade_cal")
            .map_err(|error| self.source_error(error.to_string()))?;
        if !path.is_file() {
            return Err(self.source_error(format!(
                "AkShare trade_cal product {} is missing",
                path.display()
            )));
        }
        let batch = read_parquet(&path).map_err(|error| {
            self.source_error(format!(
                "cannot read AkShare trade_cal {}: {error:#}",
                path.display()
            ))
        })?;
        let date_col = batch
            .column_by_name("cal_date")
            .ok_or_else(|| self.source_error("AkShare trade_cal missing cal_date column"))?;
        let open_col = batch
            .column_by_name("is_open")
            .ok_or_else(|| self.source_error("AkShare trade_cal missing is_open column"))?;
        let mut projection = BTreeMap::new();
        for row in 0..batch.num_rows() {
            let date = extract_arrow_date(date_col.as_ref(), row, self.id)?.ok_or_else(|| {
                self.source_error(format!("AkShare trade_cal row {row} has null cal_date"))
            })?;
            let open_val = extract_arrow_f64(open_col.as_ref(), row, self.id)?;
            let is_open = match open_val {
                Some(0.0) => false,
                Some(1.0) => true,
                other => {
                    return Err(self.source_error(format!(
                        "AkShare trade_cal row {row} has non-canonical is_open {other:?}"
                    )));
                }
            };
            if let Some(previous) = projection.insert(date, is_open)
                && previous != is_open
            {
                return Err(self.source_error(format!(
                    "AkShare trade_cal has conflicting duplicate date {date:?}: {previous} vs {is_open}"
                )));
            }
        }
        if projection.values().all(|open| !open) {
            return Err(self.source_error("AkShare trade_cal contains no open dates"));
        }
        Ok(projection)
    }

    fn open_dates(
        &self,
        window: Option<DateRange>,
        min_date: Option<Date>,
        max_date: Option<Date>,
    ) -> Result<Vec<(Date, String)>, DataError> {
        let calendar = self.read_trade_calendar()?;
        let mut out = Vec::new();
        for (date, is_open) in calendar {
            if !is_open {
                continue;
            }
            if min_date.is_some_and(|lo| date < lo) || max_date.is_some_and(|hi| date > hi) {
                continue;
            }
            if window.is_some_and(|bounds| date < bounds.start() || date > bounds.end()) {
                continue;
            }
            let text = format_date_yyyymmdd(date)
                .map_err(|reason| self.source_error(format!("invalid calendar date: {reason}")))?;
            out.push((date, text));
        }
        Ok(out)
    }

    /// Build the bound trading calendar from one stable `trade_cal` observation
    /// under the shared `_fetch.lock` with torn-read re-verification.
    pub fn bound_calendar(&self, source_name: &str) -> Result<BoundCalendar, DataError> {
        let _lock = self.acquire_shared_lock()?;
        let state = self.load_state()?;
        let verified = self.verify_table_state(&state, "trade_cal")?;
        let projection = self.read_trade_calendar()?;

        let current_state = self.load_state()?;
        let current = self.verify_table_state(&current_state, "trade_cal")?;
        if current.observed_text != verified.observed_text {
            return Err(self.source_error(format!(
                "AkShare trade_cal changed during read: {:?} -> {:?}",
                verified.observed_text, current.observed_text
            )));
        }

        let mut days = Vec::with_capacity(projection.len());
        for (date, is_open) in projection {
            days.push(CalendarDay {
                date,
                sessions: if is_open {
                    cn_equity_sessions(date)?
                } else {
                    Vec::new()
                },
                tags: if is_open {
                    Vec::new()
                } else {
                    vec![DayTag::Holiday]
                },
            });
        }
        BoundCalendar::try_new(
            source_name.to_string(),
            Arc::new(CalendarFacts {
                kind: CalendarKind::Trading,
                version: CalendarVersion::Official,
                market: "CN".to_string(),
                days,
                published_at: verified.observed_at,
            }),
        )
    }

    fn load_same_date_industry_snapshot(
        &self,
        date: Date,
        date_text: &str,
    ) -> Result<Option<IndustrySnapshot>, DataError> {
        let path = checked_partition_file(
            &self.hive_dir(),
            "industry_snapshot",
            "trade_date",
            date_text,
        )
        .map_err(|error| self.source_error(error.to_string()))?;
        if !path.is_file() {
            return Ok(None);
        }
        let batch = read_parquet(&path).map_err(|error| {
            self.source_error(format!(
                "cannot read AkShare industry_snapshot {}: {error:#}",
                path.display()
            ))
        })?;
        let sym_col = batch.column_by_name("ts_code").ok_or_else(|| {
            self.source_error(format!(
                "AkShare industry_snapshot {date_text} missing ts_code column"
            ))
        })?;
        let date_col = batch.column_by_name("trade_date");
        let mut by_symbol = HashMap::with_capacity(batch.num_rows());
        for row in 0..batch.num_rows() {
            if let Some(dc) = date_col {
                let row_date = extract_arrow_date(dc.as_ref(), row, self.id)?.ok_or_else(|| {
                    self.source_error(format!(
                        "AkShare industry_snapshot {date_text} row {row} has null trade_date"
                    ))
                })?;
                if row_date != date {
                    return Err(self.source_error(format!(
                        "AkShare industry_snapshot {date_text} row {row} trade_date differs from partition"
                    )));
                }
            }
            let sym = extract_arrow_str(sym_col.as_ref(), row).ok_or_else(|| {
                self.source_error(format!(
                    "AkShare industry_snapshot {date_text} row {row} has null/non-string ts_code"
                ))
            })?;
            if !self.symbols.is_empty() && !self.symbols.contains(&sym) {
                continue;
            }
            if by_symbol.insert(sym.clone(), row).is_some() {
                return Err(self.source_error(format!(
                    "AkShare industry_snapshot {date_text} contains duplicate rows for {sym}"
                )));
            }
        }
        Ok(Some((batch, by_symbol)))
    }

    fn rows_for_date(
        &self,
        date: Date,
        date_text: &str,
        requested: &HashSet<&str>,
        join_industry_snapshot: bool,
    ) -> Result<Vec<TypedRawRow>, DataError> {
        validate_date_component("AkShare trade_date", date_text)
            .map_err(|error| self.source_error(error.to_string()))?;
        let date_ymd = date_text.parse::<i64>().map_err(|error| {
            self.source_error(format!("invalid AkShare trade_date {date_text}: {error}"))
        })?;
        let table = self.product.table_name();
        let daily_path = checked_partition_file(&self.hive_dir(), table, "trade_date", date_text)
            .map_err(|error| self.source_error(error.to_string()))?;
        if !daily_path.is_file() {
            return Err(self.source_error(format!(
                "AkShare {table} partition for open date {date_text} is missing: {}",
                daily_path.display()
            )));
        }
        let daily = read_parquet(&daily_path).map_err(|error| {
            self.source_error(format!(
                "cannot read AkShare {table} {}: {error:#}",
                daily_path.display()
            ))
        })?;

        let snapshot = if join_industry_snapshot {
            self.load_same_date_industry_snapshot(date, date_text)?
        } else {
            None
        };

        let sym_col = daily.column_by_name("ts_code").ok_or_else(|| {
            self.source_error(format!(
                "AkShare {table} {date_text} missing ts_code column"
            ))
        })?;
        let date_col = daily.column_by_name("trade_date");

        let mut seen = HashSet::with_capacity(daily.num_rows());
        let mut rows = Vec::with_capacity(daily.num_rows());
        for row in 0..daily.num_rows() {
            if let Some(dc) = date_col {
                let row_date = extract_arrow_date(dc.as_ref(), row, self.id)?.ok_or_else(|| {
                    self.source_error(format!(
                        "AkShare {table} {date_text} row {row} has null trade_date"
                    ))
                })?;
                if row_date != date {
                    return Err(self.source_error(format!(
                        "AkShare {table} {date_text} row {row} trade_date differs from partition"
                    )));
                }
            }
            let symbol = extract_arrow_str(sym_col.as_ref(), row).ok_or_else(|| {
                self.source_error(format!(
                    "AkShare {table} {date_text} row {row} has null/non-string ts_code"
                ))
            })?;
            if !self.symbols.is_empty() && !self.symbols.contains(&symbol) {
                continue;
            }
            if !seen.insert(symbol.clone()) {
                return Err(self.source_error(format!(
                    "AkShare {table} {date_text} contains duplicate rows for {symbol}"
                )));
            }

            let mut values = Vec::with_capacity(requested.len());
            if requested.contains("ts_code") {
                values.push((FieldName::new("ts_code"), TypedValue::Text(symbol.clone())));
            }
            if requested.contains("trade_date") {
                values.push((FieldName::new("trade_date"), TypedValue::Integer(date_ymd)));
            }

            for col_name in DAILY_NUMERIC_COLUMNS {
                if !requested.contains(col_name) {
                    continue;
                }
                let Some(col) = daily.column_by_name(col_name) else {
                    if matches!(col_name, "turnover_rate" | "vwap") {
                        continue;
                    }
                    return Err(self.source_error(format!(
                        "AkShare {table} {date_text} missing requested column {col_name:?}"
                    )));
                };
                push_optional_finite_number(
                    &mut values,
                    col.as_ref(),
                    row,
                    col_name,
                    self.id,
                    date_text,
                )?;
            }

            if let Some((snap_batch, by_symbol)) = &snapshot
                && let Some(&snap_row) = by_symbol.get(&symbol)
            {
                for col_name in INDUSTRY_SNAPSHOT_COLUMNS {
                    if !requested.contains(col_name) {
                        continue;
                    }
                    if let Some(col) = snap_batch.column_by_name(col_name) {
                        push_optional_finite_number(
                            &mut values,
                            col.as_ref(),
                            snap_row,
                            col_name,
                            self.id,
                            date_text,
                        )?;
                    }
                }
            }

            rows.push(TypedRawRow { values });
        }
        Ok(rows)
    }

    fn pull_batch_impl(
        &self,
        window: Option<DateRange>,
        projected_canonical_fields: Option<&[String]>,
        max_threads: usize,
    ) -> Result<RawBatch, DataError> {
        if self.product == AkShareProduct::Calendar {
            return Err(self.source_error(
                "AkShare product=\"calendar\" is calendar-only and cannot be synced as a bar dataset",
            ));
        }
        let _lock = self.acquire_shared_lock()?;
        let (state, table_state) = self.validate_products()?;
        let requested = self.projected_vendor_columns(projected_canonical_fields);
        let join_industry_snapshot = self.product == AkShareProduct::Stock
            && INDUSTRY_SNAPSHOT_COLUMNS
                .iter()
                .any(|col| requested.contains(col));
        let observation_snapshot = self.observation_snapshot(&state, join_industry_snapshot)?;
        let cal_state = self.verify_table_state(&state, "trade_cal")?;
        let mut received_at = cal_state.observed_at.max(table_state.observed_at);
        if join_industry_snapshot && state.tables.contains_key("industry_snapshot") {
            let snap_state = self.verify_table_state(&state, "industry_snapshot")?;
            received_at = received_at.max(snap_state.observed_at);
        }

        let dates = self.open_dates(window, table_state.min_date, table_state.max_date)?;
        let threads = max_threads.max(1).min(dates.len().max(1));
        let rows = if threads <= 1 || dates.len() <= 1 {
            let mut rows = Vec::new();
            for (date, date_text) in &dates {
                rows.extend(self.rows_for_date(
                    *date,
                    date_text,
                    &requested,
                    join_industry_snapshot,
                )?);
            }
            rows
        } else {
            use rayon::prelude::*;
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .map_err(|error| {
                    self.source_error(format!("failed to build AkShare read pool: {error}"))
                })?;
            let per_date: Vec<Vec<TypedRawRow>> = pool.install(|| {
                dates
                    .par_iter()
                    .map(|(date, date_text)| {
                        self.rows_for_date(*date, date_text, &requested, join_industry_snapshot)
                    })
                    .collect::<Result<Vec<_>, DataError>>()
            })?;
            let total: usize = per_date.iter().map(Vec::len).sum();
            let mut rows = Vec::with_capacity(total);
            for chunk in per_date {
                rows.extend(chunk);
            }
            rows
        };

        self.verify_observation_snapshot(&observation_snapshot, join_industry_snapshot)?;
        Ok(RawBatch {
            source: self.id,
            rows: RawRows::Typed(rows),
            received_at,
            encoding_applied: true,
        })
    }
}

impl DataSource for AkShareHiveSource {
    fn capabilities(&self) -> SourceCapabilities {
        SourceCapabilities {
            source: self.id,
            capabilities: vec![Capability::FileScan],
            schema_map: self.schema_map.clone(),
            derived_fields: self.derived_fields.clone(),
        }
    }

    fn subscribe(&mut self, _list: &SubscriptionList) -> Result<crate::FeedStream, DataError> {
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
        self.pull_batch_impl(window, None, 1)
    }

    fn pull_batch_projected(
        &mut self,
        _dataset: &DatasetHandle,
        window: Option<DateRange>,
        _cursor: Option<&SyncCursor>,
        projected_canonical_fields: Option<&[String]>,
        max_threads: usize,
    ) -> Result<RawBatch, DataError> {
        self.pull_batch_impl(window, projected_canonical_fields, max_threads.max(1))
    }

    fn cursor(&self, _dataset: &DatasetHandle) -> Result<Option<SyncCursor>, DataError> {
        Ok(None)
    }

    fn ack(&mut self, _dataset: &DatasetHandle, _cursor: &SyncCursor) -> Result<(), DataError> {
        Ok(())
    }

    fn validate(&self) -> Result<(), DataError> {
        let _lock = self.acquire_shared_lock()?;
        self.validate_products().map(|_| ())
    }
}

fn push_optional_finite_number(
    values: &mut Vec<(FieldName, TypedValue)>,
    col: &dyn arrow::array::Array,
    row: usize,
    col_name: &str,
    source: SourceId,
    date_text: &str,
) -> Result<(), DataError> {
    if let Some(value) = extract_arrow_f64(col, row, source)? {
        if value.is_infinite() {
            return Err(DataError::Transport {
                source,
                reason: format!(
                    "AkShare {date_text} row {row} column {col_name:?} is infinite ({value})"
                ),
            });
        }
        if value.is_finite() {
            values.push((FieldName::new(col_name), TypedValue::Number(value)));
        }
    }
    Ok(())
}

fn parse_observed_at(value: &str) -> Result<Timestamp, String> {
    let parsed = NaiveDateTime::parse_from_str(value, "%Y%m%dT%H%M%S%fZ")
        .map_err(|error| error.to_string())?;
    let micros = parsed.and_utc().timestamp_micros();
    if micros < 0 {
        return Err("observation precedes Unix epoch".to_string());
    }
    Ok(Timestamp::from_micros(micros as u64))
}

fn parse_yyyymmdd(value: &str) -> Result<Date, String> {
    validate_date_component("trade_date", value).map_err(|error| error.to_string())?;
    Date::from_civil(
        value[0..4]
            .parse()
            .map_err(|error| format!("year: {error}"))?,
        value[4..6]
            .parse()
            .map_err(|error| format!("month: {error}"))?,
        value[6..8]
            .parse()
            .map_err(|error| format!("day: {error}"))?,
    )
    .ok_or_else(|| "invalid civil date".to_string())
}

fn format_date_yyyymmdd(date: Date) -> Result<String, String> {
    let nd = NaiveDate::try_from(date).map_err(|error| error.to_string())?;
    Ok(nd.format("%Y%m%d").to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::sources::tushare::hive::write_parquet;
    use crate::{Master, SyncMode, assemble, parse_config};
    use alfars_core::time::{ProdCtx, VisibilityCtx};
    use arrow::array::{Float64Array, Int64Array, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};

    const OBS_1: &str = "20260401T080000000000000Z";
    const OBS_2: &str = "20260401T090000000000000Z";

    fn write_state(root: &std::path::Path, json: serde_json::Value) {
        let bytes = serde_json::to_vec_pretty(&json).unwrap();
        std::fs::write(root.join("_akshare_state.json"), bytes).unwrap();
    }

    fn write_trade_cal(root: &std::path::Path, entries: &[(&str, i64)]) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("cal_date", DataType::Utf8, false),
            Field::new("is_open", DataType::Int64, false),
        ]));
        let dates: Vec<&str> = entries.iter().map(|(d, _)| *d).collect();
        let flags: Vec<i64> = entries.iter().map(|(_, f)| *f).collect();
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(dates)),
                Arc::new(Int64Array::from(flags)),
            ],
        )
        .unwrap();
        write_parquet(&root.join("hive/trade_cal/trade_cal.parquet"), &batch).unwrap();
    }

    fn write_daily_partition(
        root: &std::path::Path,
        table: &str,
        date: &str,
        rows: &[(&str, f64, f64, f64, f64, f64, f64)],
    ) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("open", DataType::Float64, false),
            Field::new("high", DataType::Float64, false),
            Field::new("low", DataType::Float64, false),
            Field::new("close", DataType::Float64, false),
            Field::new("prev_close", DataType::Float64, false),
            Field::new("volume", DataType::Float64, false),
            Field::new("amount", DataType::Float64, false),
            Field::new("adj_factor", DataType::Float64, false),
            Field::new("turnover_rate", DataType::Float64, true),
        ]));
        let codes: Vec<&str> = rows.iter().map(|r| r.0).collect();
        let dates: Vec<&str> = vec![date; rows.len()];
        let opens: Vec<f64> = rows.iter().map(|r| r.1).collect();
        let highs: Vec<f64> = rows.iter().map(|r| r.1 + 1.0).collect();
        let lows: Vec<f64> = rows.iter().map(|r| r.1 - 0.5).collect();
        let closes: Vec<f64> = rows.iter().map(|r| r.2).collect();
        let prevs: Vec<f64> = rows.iter().map(|r| r.1).collect();
        let vols: Vec<f64> = rows.iter().map(|r| r.3).collect();
        let amts: Vec<f64> = rows.iter().map(|r| r.4).collect();
        let adjs: Vec<f64> = rows.iter().map(|r| r.5).collect();
        let turns: Vec<f64> = rows.iter().map(|r| r.6).collect();
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(codes)),
                Arc::new(StringArray::from(dates)),
                Arc::new(Float64Array::from(opens)),
                Arc::new(Float64Array::from(highs)),
                Arc::new(Float64Array::from(lows)),
                Arc::new(Float64Array::from(closes)),
                Arc::new(Float64Array::from(prevs)),
                Arc::new(Float64Array::from(vols)),
                Arc::new(Float64Array::from(amts)),
                Arc::new(Float64Array::from(adjs)),
                Arc::new(Float64Array::from(turns)),
            ],
        )
        .unwrap();
        let path = root.join(format!("hive/{table}/trade_date={date}/{date}.parquet"));
        write_parquet(&path, &batch).unwrap();
    }

    fn write_industry_snapshot(
        root: &std::path::Path,
        date: &str,
        rows: &[(&str, f64, f64, f64, f64)],
    ) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("pe_ttm", DataType::Float64, true),
            Field::new("pb", DataType::Float64, true),
            Field::new("total_mv", DataType::Float64, true),
            Field::new("circ_mv", DataType::Float64, true),
        ]));
        let codes: Vec<&str> = rows.iter().map(|r| r.0).collect();
        let dates: Vec<&str> = vec![date; rows.len()];
        let pe: Vec<f64> = rows.iter().map(|r| r.1).collect();
        let pb: Vec<f64> = rows.iter().map(|r| r.2).collect();
        let tmv: Vec<f64> = rows.iter().map(|r| r.3).collect();
        let cmv: Vec<f64> = rows.iter().map(|r| r.4).collect();
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(codes)),
                Arc::new(StringArray::from(dates)),
                Arc::new(Float64Array::from(pe)),
                Arc::new(Float64Array::from(pb)),
                Arc::new(Float64Array::from(tmv)),
                Arc::new(Float64Array::from(cmv)),
            ],
        )
        .unwrap();
        let path = root.join(format!(
            "hive/industry_snapshot/trade_date={date}/{date}.parquet"
        ));
        write_parquet(&path, &batch).unwrap();
    }

    fn build_synthetic_lake() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        write_trade_cal(
            dir.path(),
            &[
                ("20250101", 0),
                ("20250102", 1),
                ("20250103", 1),
                ("20250106", 1),
                ("20250107", 1),
            ],
        );
        // stock_daily covers [20250102, 20250106] (20250107 intentionally outside max_date)
        write_daily_partition(
            dir.path(),
            "stock_daily",
            "20250102",
            &[
                (
                    "600519.SH",
                    1500.0,
                    1520.0,
                    100_000.0,
                    151_000_000.0,
                    1.0,
                    0.012,
                ),
                (
                    "000001.SZ",
                    11.0,
                    11.2,
                    500_000.0,
                    5_550_000.0,
                    1.0,
                    f64::NAN,
                ),
            ],
        );
        write_daily_partition(
            dir.path(),
            "stock_daily",
            "20250103",
            &[
                (
                    "600519.SH",
                    1520.0,
                    1540.0,
                    120_000.0,
                    183_600_000.0,
                    1.05,
                    0.015,
                ),
                ("000001.SZ", 11.2, 11.5, 600_000.0, 6_840_000.0, 1.0, 0.02),
            ],
        );
        write_daily_partition(
            dir.path(),
            "stock_daily",
            "20250106",
            &[
                (
                    "600519.SH",
                    1540.0,
                    1560.0,
                    110_000.0,
                    170_500_000.0,
                    1.05,
                    0.011,
                ),
                ("000001.SZ", 11.5, 11.4, 550_000.0, 6_297_500.0, 1.0, 0.018),
            ],
        );
        // Same-date industry_snapshot ONLY on 20250103 (must NOT backfill 20250102 or 20250106)
        write_industry_snapshot(
            dir.path(),
            "20250103",
            &[("600519.SH", 25.5, 7.2, 1.9e12, 1.9e12)],
        );
        // etf_daily & index_daily
        write_daily_partition(
            dir.path(),
            "etf_daily",
            "20250102",
            &[("510300.SH", 4.0, 4.05, 2_000_000.0, 8_040_000.0, 1.0, 0.03)],
        );
        write_daily_partition(
            dir.path(),
            "index_daily",
            "20250102",
            &[(
                "000300.SH",
                3900.0,
                3920.0,
                10_000_000.0,
                3.91e11,
                1.0,
                f64::NAN,
            )],
        );
        write_state(
            dir.path(),
            serde_json::json!({
                "version": 1,
                "tables": {
                    "trade_cal": {
                        "last_observed_at": OBS_1,
                        "min_date": "20250101",
                        "max_date": "20250107"
                    },
                    "stock_daily": {
                        "last_observed_at": OBS_1,
                        "min_date": "20250102",
                        "max_date": "20250106"
                    },
                    "etf_daily": {
                        "last_observed_at": OBS_1,
                        "min_date": "20250102",
                        "max_date": "20250102"
                    },
                    "index_daily": {
                        "last_observed_at": OBS_1,
                        "min_date": "20250102",
                        "max_date": "20250102"
                    },
                    "industry_snapshot": {
                        "last_observed_at": OBS_1,
                        "min_date": "20250103",
                        "max_date": "20250103"
                    }
                }
            }),
        );
        dir
    }

    #[test]
    fn akshare_stock_etf_index_calendar_and_vwap_config_roundtrip() {
        let dir = build_synthetic_lake();
        let root_esc = dir.path().to_string_lossy().replace('\\', "/");
        let toml_text = format!(
            r#"
version = 1

[env]
scope = "research"

[instrument]
symbols = ["600519.SH", "000001.SZ"]

[data]
calendar_source = "ak_cal"

[data.routes]
"1d" = "stock_1d"

[[data.market_inputs]]
market = "CN"
frequency = "1d"
dataset = "stock_1d"

[[data.sources]]
name = "ak_cal"
kind = "akshare"
transport = "FileScan"
params = {{ root = "{root_esc}", product = "calendar" }}

[[data.sources]]
name = "ak_stock"
kind = "akshare"
transport = "FileScan"
params = {{ root = "{root_esc}", product = "stock" }}
rename = {{ ts_code = "symbol", trade_date = "trade_date", open = "open", high = "high", low = "low", close = "close", prev_close = "prev_close", volume = "volume", amount = "amount", adj_factor = "adj_factor", turnover_rate = "turnover_rate", pe_ttm = "pe_ttm", pb = "pb" }}
derive = ["vwap"]

[[data.datasets]]
name = "stock_1d"
source = "ak_stock"
frequency = "1d"
"#
        );

        let parsed = parse_config(&toml_text).unwrap();
        let mut env = assemble(&parsed).unwrap();
        let cal = env.bound_calendar().unwrap();
        assert_eq!(cal.lineage.source, "ak_cal");
        let full_window = DateRange::new(
            Date::from_civil(2025, 1, 1).unwrap(),
            Date::from_civil(2025, 1, 7).unwrap(),
        )
        .unwrap();
        assert_eq!(cal.semantics.trading_days_in(full_window).len(), 4);

        let source_id = env
            .sources
            .iter()
            .find(|(name, _)| name == "ak_stock")
            .map(|(_, id)| *id)
            .unwrap();
        let handle = env.registry.resolve("stock_1d").unwrap();
        let master = Master::new(&env.archive, &env.registry);
        let pool = env.pool(&master);
        let window = DateRange::new(
            Date::from_civil(2025, 1, 2).unwrap(),
            Date::from_civil(2025, 1, 7).unwrap(),
        )
        .unwrap();
        let outcome = env
            .feed
            .sync(
                &pool,
                &source_id,
                &handle,
                SyncMode::FullBaseline,
                Some(window),
            )
            .unwrap();
        assert_eq!(outcome.receipt.version.fingerprint.len(), 64);

        let maotai = crate::storage::sources::stable_instrument_id("600519.SH");
        let fields = [
            "close",
            "volume",
            "amount",
            "vwap",
            "adj_factor",
            "pe_ttm",
            "pb",
        ]
        .map(FieldName::new);
        let slice = pool
            .slice(
                &VisibilityCtx::Prod(ProdCtx),
                &handle,
                maotai,
                window,
                &fields,
            )
            .unwrap();
        assert_eq!(slice.rows.len(), 3);
        let col = |name: &str| -> &[f64] {
            slice
                .columns
                .iter()
                .find(|(f, _)| f.as_str() == name)
                .map(|(_, v)| v.as_slice())
                .unwrap()
        };
        let miss = |name: &str| -> &[Option<crate::MissingReason>] {
            slice
                .missing
                .iter()
                .find(|(f, _)| f.as_str() == name)
                .map(|(_, v)| v.as_slice())
                .unwrap()
        };
        // VWAP derived directly from canonical amount / volume (no Tushare 100x/1000x scaling)
        let vwap = col("vwap");
        assert!((vwap[0] - 1510.0).abs() < 1e-9);
        assert!((vwap[1] - 1530.0).abs() < 1e-9);
        assert!((vwap[2] - 1550.0).abs() < 1e-9);
        // Same-date industry_snapshot join: present on 20250103 (index 1), strictly absent on 20250102 & 20250106
        let pe = col("pe_ttm");
        let pe_miss = miss("pe_ttm");
        assert!(pe_miss[0].is_some());
        assert!(pe_miss[1].is_none());
        assert!((pe[1] - 25.5).abs() < 1e-9);
        assert!(pe_miss[2].is_some());
        let pb = col("pb");
        assert!((pb[1] - 7.2).abs() < 1e-9);

        // ETF & Index direct reads
        let mut etf =
            AkShareHiveSource::new(SourceId(2), dir.path()).with_product(AkShareProduct::Etf);
        let etf_batch = etf.pull_batch(&DatasetHandle(2), None, None).unwrap();
        let RawRows::Typed(etf_rows) = etf_batch.rows else {
            panic!("typed rows expected");
        };
        assert_eq!(etf_rows.len(), 1);

        let mut idx =
            AkShareHiveSource::new(SourceId(3), dir.path()).with_product(AkShareProduct::Index);
        let idx_batch = idx.pull_batch(&DatasetHandle(3), None, None).unwrap();
        let RawRows::Typed(idx_rows) = idx_batch.rows else {
            panic!("typed rows expected");
        };
        assert_eq!(idx_rows.len(), 1);
    }

    #[test]
    fn akshare_rejects_pending_run_torn_read_and_internal_gap() {
        let dir = build_synthetic_lake();

        // 1. Internal missing partition fails closed
        let missing_part = dir
            .path()
            .join("hive/stock_daily/trade_date=20250103/20250103.parquet");
        std::fs::remove_file(&missing_part).unwrap();
        let mut src = AkShareHiveSource::new(SourceId(1), dir.path());
        let err = src.pull_batch(&DatasetHandle(1), None, None).unwrap_err();
        assert!(format!("{err:?}").contains("20250103") && format!("{err:?}").contains("missing"));

        // 2. Torn-read snapshot verification catches last_observed_at drift
        let state = src.load_state().unwrap();
        let snap = src.observation_snapshot(&state, false).unwrap();
        src.verify_observation_snapshot(&snap, false).unwrap();

        write_state(
            dir.path(),
            serde_json::json!({
                "version": 1,
                "tables": {
                    "trade_cal": { "last_observed_at": OBS_1 },
                    "stock_daily": { "last_observed_at": OBS_2, "min_date": "20250102", "max_date": "20250106" }
                }
            }),
        );
        let drift = src.verify_observation_snapshot(&snap, false).unwrap_err();
        assert!(format!("{drift:?}").contains("changed during read"));

        // 3. pending_run blocks reads and calendar loading
        write_state(
            dir.path(),
            serde_json::json!({
                "version": 1,
                "tables": {
                    "trade_cal": { "last_observed_at": OBS_1, "pending_run": { "run_id": "in_flight" } },
                    "stock_daily": { "last_observed_at": OBS_1, "pending_run": { "run_id": "in_flight" } }
                }
            }),
        );
        let pending_err = src.validate().unwrap_err();
        assert!(format!("{pending_err:?}").contains("durable pending run"));
        let cal_err = src
            .bound_calendar("ak_cal")
            .err()
            .expect("pending_run must block bound_calendar");
        assert!(format!("{cal_err:?}").contains("durable pending run"));
    }

    #[test]
    fn akshare_exclusive_lock_blocks_reader() {
        let dir = build_synthetic_lake();
        let writer = FetchLock::acquire_exclusive(dir.path()).unwrap();
        let src = AkShareHiveSource::new(SourceId(1), dir.path());
        let err = src.validate().unwrap_err();
        assert!(format!("{err:?}").contains("fetch lock"));
        drop(writer);
        src.validate().unwrap();
    }
}
