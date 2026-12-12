//! Physical daily-bar source over the durable Tushare lake.
//!
//! The fetcher owns immutable wire archives and publishes vendor-shaped
//! Parquet under `hive/`. This source is deliberately read-only: it joins
//! `daily` with `adj_factor`, plus explicitly requested `daily_basic` indicator
//! fields, while preserving vendor values and units. The shared schema-map/
//! canonical pipeline owns all transforms.

use super::hive::{checked_partition_file, full_product, read_parquet, validate_date_component};
use super::state::{FetchState, get_str};
use crate::schema::master::cn_equity_sessions;
use crate::{
    BoundCalendar, CalendarDay, CalendarFacts, CalendarKind, CalendarVersion, Capability,
    DataError, DataSource, DatasetHandle, DayTag, FieldName, RawBatch, RawRows, SourceCapabilities,
    SourceId, SourceSchemaMap, SubscriptionList, SyncCursor, TypedRawRow, TypedValue,
};
use alfars_core::time::{Date, DateRange, Timestamp};
use arrow::array::{
    Array, Float32Array, Float64Array, Int32Array, Int64Array, LargeStringArray, StringArray,
    UInt32Array, UInt64Array,
};
use arrow::datatypes::DataType;
use arrow::record_batch::RecordBatch;
use chrono::NaiveDateTime;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

const PREREQUISITES: [&str; 4] = ["stock_basic", "trade_cal", "daily", "adj_factor"];
const FUND_PREREQUISITES: [&str; 4] = ["fund_basic", "trade_cal", "fund_daily", "fund_adj"];
const CALENDAR_PREREQUISITES: [&str; 1] = ["trade_cal"];
const CB_PREREQUISITES: [&str; 2] = ["trade_cal", "cb_daily"];
const INDEX_PREREQUISITES: [&str; 2] = ["trade_cal", "index_daily"];
const FUTURES_PREREQUISITES: [&str; 2] = ["trade_cal", "fut_daily"];
const OPTION_PREREQUISITES: [&str; 2] = ["trade_cal", "opt_daily"];
const MACRO_PREREQUISITES: [&str; 2] = ["trade_cal", "shibor"];

/// Product family read by [`TushareHiveSource`].
///
/// `Stock` (default) joins A-share `daily` + `adj_factor` (+ optional `daily_basic`)
/// against `stock_basic`. `Fund` joins exchange-traded fund `fund_daily` + `fund_adj`
/// against `fund_basic`. `Calendar` reads only `trade_cal` for exchange sessions
/// without validating instruments against `stock_basic`/`fund_basic`.
/// `Cb` reads convertible-bond `cb_daily` (+ optional `cb_basic`) validated against
/// `trade_cal`. `Index` reads `index_daily` validated against `trade_cal`.
/// `Futures` reads `fut_daily`, `Option` reads `opt_daily`, and `Macro` reads `shibor`
/// (all validated against `trade_cal` with `has_adj_table() == false`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TushareProduct {
    #[default]
    Stock,
    Fund,
    Calendar,
    Cb,
    Index,
    Futures,
    Option,
    Macro,
}

impl TushareProduct {
    pub fn basic_table(self) -> &'static str {
        match self {
            Self::Stock => "stock_basic",
            Self::Fund => "fund_basic",
            Self::Calendar => "trade_cal",
            Self::Cb => "cb_basic",
            Self::Index => "index_basic",
            Self::Futures => "fut_basic",
            Self::Option => "opt_basic",
            Self::Macro => "shibor",
        }
    }

    pub fn daily_table(self) -> &'static str {
        match self {
            Self::Stock => "daily",
            Self::Fund => "fund_daily",
            Self::Calendar => "trade_cal",
            Self::Cb => "cb_daily",
            Self::Index => "index_daily",
            Self::Futures => "fut_daily",
            Self::Option => "opt_daily",
            Self::Macro => "shibor",
        }
    }

    pub fn adj_table(self) -> &'static str {
        match self {
            Self::Stock => "adj_factor",
            Self::Fund => "fund_adj",
            Self::Calendar => "trade_cal",
            Self::Cb => "cb_daily",
            Self::Index => "index_daily",
            Self::Futures => "fut_daily",
            Self::Option => "opt_daily",
            Self::Macro => "shibor",
        }
    }

    /// True if this product requires a companion adjustment-factor partition tree.
    pub fn has_adj_table(self) -> bool {
        matches!(self, Self::Stock | Self::Fund)
    }

    fn base_prerequisites(self) -> &'static [&'static str] {
        match self {
            Self::Stock => &PREREQUISITES,
            Self::Fund => &FUND_PREREQUISITES,
            Self::Calendar => &CALENDAR_PREREQUISITES,
            Self::Cb => &CB_PREREQUISITES,
            Self::Index => &INDEX_PREREQUISITES,
            Self::Futures => &FUTURES_PREREQUISITES,
            Self::Option => &OPTION_PREREQUISITES,
            Self::Macro => &MACRO_PREREQUISITES,
        }
    }
}

/// Derive a convertible bond's last trading date before forced redemption (`AF-079`).
///
/// - If `explicit_last_td` is provided, returns it directly.
/// - Otherwise, for `call_reg_date >= 2022-08-01` (CSRC/exchange 3-trading-day stop-trading
///   rule), returns strictly `prev_3td(call_reg_date)` against sorted `trading_calendar`
///   (never silently falling back to `call_reg_date`).
/// - For `call_reg_date < 2022-08-01`, returns `None` when no explicit date is given.
///
/// Accepts either `YYYYMMDD` integers (e.g. `20220801`) or Arrow `Date32` epoch-day
/// integers (days since `1970-01-01`, where `2022-08-01` is `19205`), using the same
/// representation for `call_reg_date` and `trading_calendar`.
pub fn derive_call_last_trading_date(
    call_reg_date: i32,
    explicit_last_td: Option<i32>,
    trading_calendar: &[i32],
) -> Option<i32> {
    if let Some(explicit) = explicit_last_td {
        return Some(explicit);
    }
    const RULE_CUTOFF_YYYYMMDD: i32 = 20_220_801;
    // 2022-08-01 in Arrow Date32 epoch days (days since 1970-01-01).
    const RULE_CUTOFF_EPOCH_DAYS: i32 = 19_205;
    let cutoff = if call_reg_date >= 10_000_000 {
        RULE_CUTOFF_YYYYMMDD
    } else {
        RULE_CUTOFF_EPOCH_DAYS
    };
    if call_reg_date < cutoff {
        return None;
    }
    let pos = trading_calendar.partition_point(|&d| d < call_reg_date);
    if pos < 3 {
        return None;
    }
    let candidate = trading_calendar[pos - 3];
    (candidate < call_reg_date).then_some(candidate)
}
const PHYSICAL_COLUMNS: [&str; 10] = [
    "ts_code",
    "trade_date",
    "open",
    "high",
    "low",
    "close",
    "pre_close",
    "vol",
    "amount",
    "adj_factor",
];
const DAILY_BASIC_COLUMNS: [&str; 15] = [
    "turnover_rate",
    "turnover_rate_f",
    "volume_ratio",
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
    "total_mv",
    "circ_mv",
];

/// The CN equity product covers the Shanghai and Shenzhen exchanges only.
/// BSE (`.BJ`) rows are dropped before the daily/adj_factor/daily_basic
/// pairing: the vendor's `daily_basic` coverage for BSE is partial, so the
/// strict `stock_daily` sync would otherwise fail closed on securities this
/// product does not trade. This is an exchange exclusion, not a lenient
/// join — a missing partner for any SH/SZ symbol still fails, and unknown
/// exchanges are not exempt.
fn is_bse_symbol(symbol: &str) -> bool {
    symbol.ends_with(".BJ")
}

/// Read-only physical view of daily bars and optional daily indicators.
///
/// `root` is the fetcher's configured `save_dir`, not its `hive/` child.
/// The source requires an explicit instrument supply scope so a full sync
/// cannot accidentally materialize the whole A-share history in memory.
pub struct TushareHiveSource {
    id: SourceId,
    root: PathBuf,
    product: TushareProduct,
    symbols: BTreeSet<String>,
    schema_map: SourceSchemaMap,
    derived_fields: Vec<FieldName>,
    factor_history: bool,
    code_change_catalog: Option<std::sync::Arc<crate::CodeChangeCatalog>>,
    security_code_history: Option<
        std::sync::Arc<
            crate::storage::sources::tushare::security_code_history::SecurityCodeHistory,
        >,
    >,
    security_code_history_as_of: Option<Timestamp>,
}

/// Lightweight per-date sample emitted only for symbols participating in a
/// configured `CodeChangeCatalog`, used after date assembly to enforce the
/// CR-203 `adj_factor` cross-code scale continuity guard.
struct AdjTransitionSample {
    symbol: String,
    close: Option<f64>,
    pre_close: Option<f64>,
    adj_factor: Option<f64>,
    adj_was_fallback: bool,
}

/// Immutable observation guard for a bounded corpus read.  Each partition is
/// still decoded by `TushareHiveSource`; the guard merely keeps the source
/// observation and accepted date order fixed across calls so a writer can
/// drain one trading day at a time.
pub struct TushareBoundedRead {
    dates: Vec<String>,
    observation_snapshot: Vec<(&'static str, String)>,
    received_at: Timestamp,
}

impl TushareBoundedRead {
    pub fn received_at(&self) -> Timestamp {
        self.received_at
    }
    pub fn len(&self) -> usize {
        self.dates.len()
    }

    pub fn is_empty(&self) -> bool {
        self.dates.is_empty()
    }

    pub fn date(&self, ordinal: usize) -> Option<&str> {
        self.dates.get(ordinal).map(String::as_str)
    }
}

impl TushareHiveSource {
    pub fn new(id: SourceId, root: impl Into<PathBuf>) -> Self {
        Self {
            id,
            root: root.into(),
            product: TushareProduct::Stock,
            symbols: BTreeSet::new(),
            schema_map: SourceSchemaMap { entries: vec![] },
            derived_fields: vec![],
            factor_history: false,
            code_change_catalog: None,
            security_code_history: None,
            security_code_history_as_of: None,
        }
    }

    pub fn with_product(mut self, product: TushareProduct) -> Self {
        self.product = product;
        self
    }

    pub fn with_code_change_catalog(
        mut self,
        catalog: Option<std::sync::Arc<crate::CodeChangeCatalog>>,
    ) -> Self {
        self.code_change_catalog = catalog;
        self
    }

    pub fn with_symbols(mut self, symbols: Vec<String>) -> Self {
        self.symbols = symbols.into_iter().collect();
        self
    }

    pub fn with_security_code_history(
        mut self,
        context: Option<
            std::sync::Arc<
                crate::storage::sources::tushare::security_code_history::SecurityCodeHistory,
            >,
        >,
        inclusive_as_of: Option<Timestamp>,
    ) -> Result<Self, DataError> {
        if let (Some(owner), Some(as_of)) = (&context, inclusive_as_of) {
            owner.at_cutoff(as_of)?;
        }
        self.security_code_history = context;
        self.security_code_history_as_of = inclusive_as_of;
        Ok(self)
    }

    fn numeric_symbol_is_selected(&self, symbol: &str) -> bool {
        let exchange_ok = match self.product {
            TushareProduct::Stock => !is_bse_symbol(symbol),
            TushareProduct::Fund
            | TushareProduct::Calendar
            | TushareProduct::Cb
            | TushareProduct::Index
            | TushareProduct::Futures
            | TushareProduct::Option
            | TushareProduct::Macro => true,
        };
        exchange_ok
            && self
                .security_code_history
                .as_ref()
                .is_none_or(|owner| owner.numeric_symbol_is_selected(symbol))
            && self
                .code_change_catalog
                .as_ref()
                .is_none_or(|catalog| !catalog.is_previous_symbol(symbol))
            && (self.symbols.is_empty() || self.symbols.contains(symbol))
    }

    fn fallback_canonical_for(&self, symbol: &str, date_ymd: i64) -> Option<&str> {
        let catalog = self.code_change_catalog.as_deref()?;
        let canonical = catalog.fallback_target(symbol, date_ymd)?;
        self.numeric_symbol_is_selected(canonical)
            .then_some(canonical)
    }

    /// CR-118: raw history retains daily rows whose companion cells are absent.
    /// Only the private factor coverage/materialization owners select this;
    /// ordinary ingestion keeps its strict join and decoder identity.
    pub fn for_factor_history(mut self) -> Self {
        self.factor_history = true;
        self
    }

    pub fn with_schema_map(mut self, mut schema_map: SourceSchemaMap) -> Self {
        for entry in &mut schema_map.entries {
            entry.unit_from = match entry.source_column.as_str() {
                "vol" if entry.field.as_str() == "volume" => Some("hand".to_string()),
                "amount" => Some("thousand CNY".to_string()),
                "turnover_rate" | "turnover_rate_f" | "dv_ratio" | "dv_ttm" => {
                    Some("percent".to_string())
                }
                "total_share" | "float_share" | "free_share" => {
                    Some("ten thousand shares".to_string())
                }
                "total_mv" | "circ_mv" => Some("ten thousand CNY".to_string()),
                _ => None,
            };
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
        self.root.join("_fetch_state.json")
    }

    fn source_error(&self, reason: impl Into<String>) -> DataError {
        DataError::Transport {
            source: self.id,
            reason: reason.into(),
        }
    }

    fn load_state(&self) -> Result<FetchState, DataError> {
        FetchState::load(&self.state_path()).map_err(|error| {
            self.source_error(format!(
                "Tushare fetch state {} is unavailable: {error:#}",
                self.state_path().display()
            ))
        })
    }

    fn observed_at(
        &self,
        state: &FetchState,
        table: &str,
    ) -> Result<(String, Timestamp), DataError> {
        let entry = state.tables.get(table).ok_or_else(|| {
            self.source_error(format!("Tushare prerequisite {table} has no fetch state"))
        })?;
        if entry.contains_key("pending_run") {
            return Err(self.source_error(format!(
                "Tushare prerequisite {table} has a durable pending run; reads are blocked until it completes"
            )));
        }
        let observed = get_str(entry, "last_observed_at").ok_or_else(|| {
            self.source_error(format!(
                "Tushare prerequisite {table} has no last_observed_at"
            ))
        })?;
        let timestamp = parse_observed_at(&observed).map_err(|reason| {
            self.source_error(format!(
                "Tushare prerequisite {table} has invalid last_observed_at {observed:?}: {reason}"
            ))
        })?;
        Ok((observed, timestamp))
    }

    fn validate_schema_map(&self) -> Result<(), DataError> {
        const CB_BASIC_OPTIONAL_COLUMNS: [&str; 2] = ["issue_size", "conv_price"];
        for entry in &self.schema_map.entries {
            let allow_daily_basic = self.product == TushareProduct::Stock
                && DAILY_BASIC_COLUMNS.contains(&entry.source_column.as_str());
            let allow_cb_basic = self.product == TushareProduct::Cb
                && CB_BASIC_OPTIONAL_COLUMNS.contains(&entry.source_column.as_str());
            if !PHYSICAL_COLUMNS.contains(&entry.source_column.as_str())
                && !allow_daily_basic
                && !allow_cb_basic
            {
                return Err(DataError::UnknownReference {
                    kind: crate::ReferenceKind::Field,
                    key: format!(
                        "{} (Tushare {:?} hive source cannot supply it)",
                        entry.source_column, self.product
                    ),
                });
            }
            let valid_target = if self.product == TushareProduct::Cb {
                match entry.source_column.as_str() {
                    "ts_code" => entry.field.as_str() == "symbol",
                    "pre_close" => entry.field.as_str() == "prev_close",
                    "vol" => matches!(entry.field.as_str(), "volume" | "cb_volume"),
                    "open" => matches!(entry.field.as_str(), "open" | "cb_open"),
                    "high" => matches!(entry.field.as_str(), "high" | "cb_high"),
                    "low" => matches!(entry.field.as_str(), "low" | "cb_low"),
                    "close" => matches!(entry.field.as_str(), "close" | "cb_close"),
                    "amount" => matches!(entry.field.as_str(), "amount" | "cb_amount"),
                    other => entry.field.as_str() == other,
                }
            } else {
                let expected = match entry.source_column.as_str() {
                    "ts_code" => "symbol",
                    "pre_close" => "prev_close",
                    "vol" => "volume",
                    other => other,
                };
                entry.field.as_str() == expected
            };
            if !valid_target {
                let expected = match entry.source_column.as_str() {
                    "ts_code" => "symbol",
                    "pre_close" => "prev_close",
                    "vol" => "volume",
                    other => other,
                };
                return Err(DataError::UnsupportedLayout {
                    source: self.id,
                    layout: format!(
                        "unsupported Tushare mapping {} -> {}; expected {expected}",
                        entry.source_column,
                        entry.field.as_str()
                    ),
                });
            }
        }
        Ok(())
    }

    fn needs_daily_basic(&self) -> bool {
        self.product == TushareProduct::Stock
            && self
                .schema_map
                .entries
                .iter()
                .any(|entry| DAILY_BASIC_COLUMNS.contains(&entry.source_column.as_str()))
    }

    fn prerequisites(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.product
            .base_prerequisites()
            .iter()
            .copied()
            .chain(self.needs_daily_basic().then_some("daily_basic"))
    }

    fn validate_products(&self) -> Result<FetchState, DataError> {
        // cr-066: an EMPTY symbol scope = whole-table supply (the
        // universe-injection world declares no [instrument] block); the
        // row filter simply does not apply. A non-empty scope keeps the
        // cr-064 ingest filtering semantics.
        if self.product == TushareProduct::Calendar {
            let state = self.load_state()?;
            self.observed_at(&state, "trade_cal")?;
            let path = full_product(&self.hive_dir(), "trade_cal")
                .map_err(|e| self.source_error(e.to_string()))?;
            if !path.is_file() {
                return Err(self.source_error(format!(
                    "Tushare prerequisite product {} is missing",
                    path.display()
                )));
            }
            return Ok(state);
        }
        self.validate_schema_map()?;
        let state = self.load_state()?;
        for table in self.prerequisites() {
            self.observed_at(&state, table)?;
        }

        let basic_table = self.product.basic_table();
        let daily_table = self.product.daily_table();
        let adj_table = self.product.adj_table();
        let hive = self.hive_dir();
        let cal_path =
            full_product(&hive, "trade_cal").map_err(|e| self.source_error(e.to_string()))?;
        if !cal_path.is_file() {
            return Err(self.source_error(format!(
                "Tushare prerequisite product {} is missing",
                cal_path.display()
            )));
        }

        let daily_dir = hive.join(daily_table);
        if !daily_dir.is_dir() {
            return Err(self.source_error(format!(
                "Tushare prerequisite partition tree {} is missing",
                daily_dir.display()
            )));
        }
        if self.product.has_adj_table() {
            let adj_dir = hive.join(adj_table);
            if !adj_dir.is_dir() {
                return Err(self.source_error(format!(
                    "Tushare prerequisite partition tree {} is missing",
                    adj_dir.display()
                )));
            }
        }
        if self.needs_daily_basic() {
            let db_dir = hive.join("daily_basic");
            if !db_dir.is_dir() {
                return Err(self.source_error(format!(
                    "Tushare prerequisite partition tree {} is missing",
                    db_dir.display()
                )));
            }
        }

        // Stock and Fund strictly require their basic table; Cb validates against
        // optional cb_basic when present; Index requires only trade_cal + index_daily.
        let basic_path =
            full_product(&hive, basic_table).map_err(|e| self.source_error(e.to_string()))?;
        let require_basic = matches!(self.product, TushareProduct::Stock | TushareProduct::Fund);
        let check_optional_basic = self.product == TushareProduct::Cb
            && basic_path.is_file()
            && state.tables.contains_key(basic_table);
        if require_basic && !basic_path.is_file() {
            return Err(self.source_error(format!(
                "Tushare prerequisite product {} is missing",
                basic_path.display()
            )));
        }
        if require_basic || check_optional_basic {
            if check_optional_basic {
                self.observed_at(&state, basic_table)?;
            }
            let basic = read_parquet(&basic_path).map_err(|error| {
                self.source_error(format!(
                    "cannot read Tushare {basic_table} {}: {error:#}",
                    basic_path.display()
                ))
            })?;
            let mut available = HashSet::new();
            for row in 0..basic.num_rows() {
                available.insert(required_text(&basic, "ts_code", row).map_err(|reason| {
                    self.source_error(format!("invalid {basic_table} row {row}: {reason}"))
                })?);
            }
            let missing = self
                .symbols
                .iter()
                .filter(|symbol| !available.contains(symbol.as_str()))
                .cloned()
                .collect::<Vec<_>>();
            if !missing.is_empty() {
                return Err(self.source_error(format!(
                    "Tushare {basic_table} does not contain declared symbols {missing:?}"
                )));
            }
        }
        Ok(state)
    }

    fn received_at(&self, state: &FetchState) -> Result<Timestamp, DataError> {
        self.prerequisites()
            .map(|table| self.observed_at(state, table).map(|(_, ts)| ts))
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .max()
            .ok_or_else(|| self.source_error("Tushare prerequisites have no observation time"))
    }

    pub(crate) fn observation_snapshot(
        &self,
        state: &FetchState,
    ) -> Result<Vec<(&'static str, String)>, DataError> {
        self.prerequisites()
            .map(|table| {
                self.observed_at(state, table)
                    .map(|(observed_at, _)| (table, observed_at))
            })
            .collect()
    }

    fn verify_observation_snapshot(
        &self,
        expected: &[(&'static str, String)],
    ) -> Result<(), DataError> {
        let current = self.observation_snapshot(&self.load_state()?)?;
        if current != expected {
            return Err(self.source_error(format!(
                "Tushare prerequisites changed during read; expected {expected:?}, current {current:?}"
            )));
        }
        Ok(())
    }

    fn requested_columns(&self) -> HashSet<&str> {
        if self.schema_map.entries.is_empty() {
            PHYSICAL_COLUMNS.into_iter().collect()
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
            PHYSICAL_COLUMNS
                .into_iter()
                .filter(|col| {
                    let canonical = match *col {
                        "ts_code" => "symbol",
                        "pre_close" => "prev_close",
                        "vol" => "volume",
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

    fn pull_batch_impl(
        &self,
        window: Option<DateRange>,
        projected_canonical_fields: Option<&[String]>,
        max_threads: usize,
    ) -> Result<RawBatch, DataError> {
        if self.product == TushareProduct::Calendar {
            return Err(self.source_error(
                "Tushare product=\"calendar\" is calendar-only and cannot be synced as a bar dataset",
            ));
        }
        if self.security_code_history.is_some() {
            return Err(self.source_error("security code history is supported only by bounded research owners; ordinary Feed ingestion is unsupported"));
        }
        let state = self.validate_products()?;
        let observation_snapshot = self.observation_snapshot(&state)?;
        let received_at = self.received_at(&state)?;
        let requested = self.projected_vendor_columns(projected_canonical_fields);
        let dates = self.open_dates(window)?;
        let threads = max_threads.max(1).min(dates.len().max(1));
        let (rows, transitions) = if threads <= 1 || dates.len() <= 1 {
            let mut rows = Vec::new();
            let mut transitions = Vec::new();
            for date in &dates {
                let (day_rows, day_samples) =
                    self.rows_for_date_with_transitions(date, &requested)?;
                rows.extend(day_rows);
                if !day_samples.is_empty() {
                    transitions.push((date.as_str(), day_samples));
                }
            }
            (rows, transitions)
        } else {
            use rayon::prelude::*;
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .map_err(|error| {
                    self.source_error(format!("failed to build Tushare read pool: {error}"))
                })?;
            let per_date: Vec<(Vec<TypedRawRow>, Vec<AdjTransitionSample>)> =
                pool.install(|| {
                    dates
                        .par_iter()
                        .map(|date| self.rows_for_date_with_transitions(date, &requested))
                        .collect::<Result<Vec<_>, DataError>>()
                })?;
            let total: usize = per_date.iter().map(|(r, _)| r.len()).sum();
            let mut rows = Vec::with_capacity(total);
            let mut transitions = Vec::new();
            for (date, (chunk, day_samples)) in dates.iter().zip(per_date) {
                rows.extend(chunk);
                if !day_samples.is_empty() {
                    transitions.push((date.as_str(), day_samples));
                }
            }
            (rows, transitions)
        };
        if !transitions.is_empty() {
            let mut last_by_symbol: HashMap<String, (Option<f64>, Option<f64>, bool)> =
                HashMap::new();
            for (date, samples) in transitions {
                for sample in samples {
                    if let Some((prev_close, prev_adj, prev_fallback)) =
                        last_by_symbol.get(&sample.symbol)
                        && *prev_fallback != sample.adj_was_fallback
                    {
                        crate::CodeChangeCatalog::verify_adj_factor_transition_continuity(
                            *prev_close,
                            *prev_adj,
                            sample.pre_close,
                            sample.adj_factor,
                            &format!("{} on {date}", sample.symbol),
                        )?;
                    }
                    last_by_symbol.insert(
                        sample.symbol,
                        (sample.close, sample.adj_factor, sample.adj_was_fallback),
                    );
                }
            }
        }
        // Fetch publishes files before committing last_observed_at and marks
        // its run pending first. Re-reading durable state here catches both
        // an in-progress writer and a writer that completed during this
        // scan, so a mixed physical snapshot never reaches Feed/Archive.
        self.verify_observation_snapshot(&observation_snapshot)?;
        Ok(RawBatch {
            source: self.id,
            rows: RawRows::Typed(rows),
            received_at,
            encoding_applied: true,
        })
    }

    fn open_dates(&self, window: Option<DateRange>) -> Result<Vec<String>, DataError> {
        let path = full_product(&self.hive_dir(), "trade_cal")
            .map_err(|e| self.source_error(e.to_string()))?;
        let calendar = read_parquet(&path).map_err(|error| {
            self.source_error(format!(
                "cannot read Tushare trade_cal {}: {error:#}",
                path.display()
            ))
        })?;
        let mut dates = BTreeSet::new();
        for row in 0..calendar.num_rows() {
            let open = optional_number(&calendar, "is_open", row).map_err(|reason| {
                self.source_error(format!("invalid trade_cal row {row}: {reason}"))
            })?;
            if open != Some(1.0) {
                continue;
            }
            let value = required_date_text(&calendar, "cal_date", row).map_err(|reason| {
                self.source_error(format!("invalid trade_cal row {row}: {reason}"))
            })?;
            let date = parse_yyyymmdd(&value).map_err(|reason| {
                self.source_error(format!("invalid trade_cal cal_date {value:?}: {reason}"))
            })?;
            if window.is_none_or(|bounds| bounds.start() <= date && date <= bounds.end()) {
                dates.insert(value);
            }
        }
        Ok(dates.into_iter().collect())
    }

    /// Build the production Panel calendar from one stable vendor
    /// observation. The source name is the canonical StartupConfig name;
    /// runtime SourceId never enters persistent lineage.
    pub fn bound_calendar(&self, source_name: &str) -> Result<BoundCalendar, DataError> {
        let state = self.load_state()?;
        let (observed_text, published_at) = self.observed_at(&state, "trade_cal")?;
        let path = full_product(&self.hive_dir(), "trade_cal")
            .map_err(|e| self.source_error(e.to_string()))?;
        if !path.is_file() {
            return Err(self.source_error(format!(
                "Tushare trade calendar product {} is missing",
                path.display()
            )));
        }
        let calendar = read_parquet(&path).map_err(|error| {
            self.source_error(format!(
                "cannot read Tushare trade_cal {}: {error:#}",
                path.display()
            ))
        })?;
        let mut projection: BTreeMap<Date, bool> = BTreeMap::new();
        for row in 0..calendar.num_rows() {
            let date_text = required_date_text(&calendar, "cal_date", row).map_err(|reason| {
                self.source_error(format!("invalid trade_cal row {row}: {reason}"))
            })?;
            let date = parse_yyyymmdd(&date_text).map_err(|reason| {
                self.source_error(format!(
                    "invalid trade_cal cal_date {date_text:?}: {reason}"
                ))
            })?;
            let open = required_number(&calendar, "is_open", row).map_err(|reason| {
                self.source_error(format!("invalid trade_cal row {row}: {reason}"))
            })?;
            let is_open = match open {
                0.0 => false,
                1.0 => true,
                other => {
                    return Err(self.source_error(format!(
                        "trade_cal row {row} has non-canonical is_open {other}"
                    )));
                }
            };
            if let Some(previous) = projection.insert(date, is_open)
                && previous != is_open
            {
                return Err(self.source_error(format!(
                    "trade_cal has conflicting duplicate date {date_text}: {previous} vs {is_open}"
                )));
            }
        }
        if projection.values().all(|open| !open) {
            return Err(self.source_error("trade_cal contains no open dates"));
        }

        // Fetch marks a run pending before replacing products and commits
        // last_observed_at after them. Re-reading the state prevents a
        // mixed observation from being bound to stable lineage.
        let current = self.load_state()?;
        let (current_text, _) = self.observed_at(&current, "trade_cal")?;
        if current_text != observed_text {
            return Err(self.source_error(format!(
                "Tushare trade_cal changed during read: {observed_text:?} -> {current_text:?}"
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
                published_at,
            }),
        )
    }

    fn rows_for_date(
        &self,
        date: &str,
        requested: &HashSet<&str>,
    ) -> Result<Vec<TypedRawRow>, DataError> {
        self.rows_for_date_with_transitions(date, requested)
            .map(|(rows, _)| rows)
    }

    fn rows_for_date_with_transitions(
        &self,
        date: &str,
        requested: &HashSet<&str>,
    ) -> Result<(Vec<TypedRawRow>, Vec<AdjTransitionSample>), DataError> {
        validate_date_component("Tushare trade_date", date)
            .map_err(|error| self.source_error(error.to_string()))?;
        let date_ymd = date
            .parse::<i64>()
            .map_err(|error| self.source_error(format!("invalid trade_date {date}: {error}")))?;
        let hive = self.hive_dir();
        let daily_table = self.product.daily_table();
        let adj_table = self.product.adj_table();
        let daily_path = checked_partition_file(&hive, daily_table, "trade_date", date)
            .map_err(|error| self.source_error(error.to_string()))?;
        if !daily_path.is_file() {
            return Err(self.source_error(format!(
                "Tushare {daily_table} partition for open date {date} is missing: {}",
                daily_path.display()
            )));
        }
        let daily = read_parquet(&daily_path).map_err(|error| {
            self.source_error(format!("cannot read {}: {error:#}", daily_path.display()))
        })?;
        let adjustment = if self.product.has_adj_table() {
            let adj_path = checked_partition_file(&hive, adj_table, "trade_date", date)
                .map_err(|error| self.source_error(error.to_string()))?;
            if !adj_path.is_file() {
                return Err(self.source_error(format!(
                    "Tushare {adj_table} partition for open date {date} is missing: {}",
                    adj_path.display()
                )));
            }
            Some(read_parquet(&adj_path).map_err(|error| {
                self.source_error(format!("cannot read {}: {error:#}", adj_path.display()))
            })?)
        } else {
            None
        };
        if self.factor_history {
            for name in PHYSICAL_COLUMNS
                .into_iter()
                .filter(|name| !matches!(*name, "adj_factor" | "trade_date"))
            {
                column(&daily, name).map_err(|reason| self.source_error(reason))?;
            }
            // Hive carries trade_date in the validated partition path. When
            // also stored in rows, verify_partition_date checks equality.
            if let Some(ref adj_batch) = adjustment {
                for name in ["ts_code", "adj_factor"] {
                    column(adj_batch, name).map_err(|reason| self.source_error(reason))?;
                }
            }
        }

        let valuations = if self.product == TushareProduct::Stock
            && DAILY_BASIC_COLUMNS
                .iter()
                .any(|field| requested.contains(field))
        {
            let path = checked_partition_file(&hive, "daily_basic", "trade_date", date)
                .map_err(|error| self.source_error(error.to_string()))?;
            let batch = read_parquet(&path).map_err(|error| {
                self.source_error(format!("cannot read {}: {error:#}", path.display()))
            })?;
            if self.factor_history {
                for name in ["ts_code"].into_iter().chain(
                    DAILY_BASIC_COLUMNS
                        .into_iter()
                        .filter(|name| requested.contains(name)),
                ) {
                    column(&batch, name).map_err(|reason| self.source_error(reason))?;
                }
            }
            let mut by_symbol = HashMap::new();
            let mut fallback_by_symbol: HashMap<String, usize> = HashMap::new();
            for row in 0..batch.num_rows() {
                verify_partition_date(&batch, row, date)
                    .map_err(|reason| self.source_error(format!("daily_basic: {reason}")))?;
                let symbol = required_text(&batch, "ts_code", row).map_err(|reason| {
                    self.source_error(format!("invalid daily_basic {date} row {row}: {reason}"))
                })?;
                if self.numeric_symbol_is_selected(&symbol) {
                    if by_symbol.insert(symbol.clone(), row).is_some() {
                        return Err(self.source_error(format!(
                            "daily_basic {date} contains duplicate rows for {symbol}"
                        )));
                    }
                } else if let Some(canonical) = self.fallback_canonical_for(&symbol, date_ymd)
                    && fallback_by_symbol
                        .insert(canonical.to_owned(), row)
                        .is_some()
                {
                    return Err(self.source_error(format!(
                        "daily_basic {date} contains duplicate fallback rows for {canonical}"
                    )));
                }
            }
            for (canonical, row) in fallback_by_symbol {
                by_symbol.entry(canonical).or_insert(row);
            }
            Some((batch, by_symbol))
        } else {
            None
        };

        let mut factors = HashMap::new();
        let mut fallback_factors: HashMap<String, Option<f64>> = HashMap::new();
        let mut fallback_adj_symbols: HashSet<String> = HashSet::new();
        if let Some(ref adjustment) = adjustment {
            for row in 0..adjustment.num_rows() {
                verify_partition_date(adjustment, row, date)
                    .map_err(|reason| self.source_error(format!("adj_factor: {reason}")))?;
                let symbol = required_text(adjustment, "ts_code", row).map_err(|reason| {
                    self.source_error(format!("invalid adj_factor {date} row {row}: {reason}"))
                })?;
                let target = if self.numeric_symbol_is_selected(&symbol) {
                    Some((symbol, false))
                } else {
                    self.fallback_canonical_for(&symbol, date_ymd)
                        .map(|canonical| (canonical.to_owned(), true))
                };
                let Some((target_symbol, is_fallback)) = target else {
                    continue;
                };
                let factor = if self.factor_history {
                    optional_number(adjustment, "adj_factor", row)
                } else {
                    required_number(adjustment, "adj_factor", row).map(Some)
                }
                .map_err(|reason| {
                    self.source_error(format!("invalid adj_factor {date} row {row}: {reason}"))
                })?;
                if is_fallback {
                    if let Some(previous) = fallback_factors.insert(target_symbol.clone(), factor)
                        && previous != factor
                    {
                        return Err(self.source_error(format!(
                            "adj_factor {date} contains conflicting duplicate fallback rows for {target_symbol}: {previous:?} vs {factor:?}"
                        )));
                    }
                } else if let Some(previous) = factors.insert(target_symbol.clone(), factor)
                    && (previous != factor
                        || self
                            .security_code_history
                            .as_ref()
                            .is_some_and(|owner| owner.is_canonical_symbol(&target_symbol)))
                {
                    return Err(self.source_error(format!(
                        "adj_factor {date} contains conflicting duplicate rows for {target_symbol}: {previous:?} vs {factor:?}"
                    )));
                }
            }
            for (canonical, factor) in fallback_factors {
                if let std::collections::hash_map::Entry::Vacant(slot) =
                    factors.entry(canonical.clone())
                {
                    slot.insert(factor);
                    fallback_adj_symbols.insert(canonical);
                }
            }
        }

        // Optional cb_basic sidecar join for TushareProduct::Cb when basic fields are requested
        let cb_basic_sidecar = if self.product == TushareProduct::Cb
            && (requested.contains("issue_size") || requested.contains("conv_price"))
        {
            let basic_path =
                full_product(&hive, "cb_basic").map_err(|e| self.source_error(e.to_string()))?;
            if basic_path.is_file() {
                let batch = read_parquet(&basic_path).map_err(|error| {
                    self.source_error(format!(
                        "cannot read Tushare cb_basic {}: {error:#}",
                        basic_path.display()
                    ))
                })?;
                let mut by_symbol = HashMap::new();
                for row in 0..batch.num_rows() {
                    if let Ok(sym) = required_text(&batch, "ts_code", row) {
                        by_symbol.insert(sym, row);
                    }
                }
                Some((batch, by_symbol))
            } else {
                None
            }
        } else {
            None
        };

        let mut seen = HashSet::new();
        let mut selected_daily_rows: Vec<(String, usize)> = Vec::with_capacity(daily.num_rows());
        let mut fallback_daily_rows: Vec<(String, usize)> = Vec::new();
        for row in 0..daily.num_rows() {
            verify_partition_date(&daily, row, date)
                .map_err(|reason| self.source_error(format!("daily: {reason}")))?;
            let symbol = required_text(&daily, "ts_code", row).map_err(|reason| {
                self.source_error(format!("invalid daily {date} row {row}: {reason}"))
            })?;
            if self.numeric_symbol_is_selected(&symbol) {
                if !seen.insert(symbol.clone()) {
                    return Err(self.source_error(format!(
                        "daily {date} contains duplicate rows for {symbol}"
                    )));
                }
                selected_daily_rows.push((symbol, row));
            } else if let Some(canonical) = self.fallback_canonical_for(&symbol, date_ymd) {
                fallback_daily_rows.push((canonical.to_owned(), row));
            }
        }
        for (canonical, row) in fallback_daily_rows {
            if seen.insert(canonical.clone()) {
                selected_daily_rows.push((canonical, row));
            }
        }

        let mut rows = Vec::with_capacity(selected_daily_rows.len());
        let mut transition_samples = Vec::new();
        for (symbol, row) in selected_daily_rows {
            let factor = if self.product.has_adj_table() {
                let f = factors.get(&symbol).copied().flatten();
                if f.is_none() && !self.factor_history {
                    return Err(self.source_error(format!(
                        "{daily_table} {date} contains {symbol}, but the matching {adj_table} row is missing"
                    )));
                }
                f
            } else {
                Some(1.0)
            };

            let mut values = Vec::with_capacity(requested.len());
            push_text(&mut values, requested, "ts_code", &symbol);
            push_integer(&mut values, requested, "trade_date", date_ymd);
            let mut close_obs = None;
            let mut pre_close_obs = None;
            for vendor in ["open", "high", "low", "close", "pre_close"] {
                if let Some(number) = optional_number(&daily, vendor, row).map_err(|reason| {
                    self.source_error(format!("invalid daily {date} row {row}: {reason}"))
                })? {
                    if vendor == "close" {
                        close_obs = Some(number);
                    } else if vendor == "pre_close" {
                        pre_close_obs = Some(number);
                    }
                    push_number(&mut values, requested, vendor, number);
                }
            }
            if self
                .code_change_catalog
                .as_ref()
                .is_some_and(|catalog| catalog.is_canonical_symbol(&symbol))
            {
                transition_samples.push(AdjTransitionSample {
                    symbol: symbol.clone(),
                    close: close_obs,
                    pre_close: pre_close_obs,
                    adj_factor: factor,
                    adj_was_fallback: fallback_adj_symbols.contains(&symbol),
                });
            }

            let vendor_volume = optional_number(&daily, "vol", row).map_err(|reason| {
                self.source_error(format!("invalid daily {date} row {row}: {reason}"))
            })?;
            let vendor_amount = optional_number(&daily, "amount", row).map_err(|reason| {
                self.source_error(format!("invalid daily {date} row {row}: {reason}"))
            })?;
            if let Some(value) = vendor_volume {
                push_number(&mut values, requested, "vol", value);
            }
            if let Some(value) = vendor_amount {
                push_number(&mut values, requested, "amount", value);
            }
            if let Some(factor) = factor {
                push_number(&mut values, requested, "adj_factor", factor);
            }
            if let Some((batch, by_symbol)) = &valuations {
                let valuation_row = by_symbol.get(&symbol).copied();
                if valuation_row.is_none() && !self.factor_history {
                    return Err(self.source_error(format!(
                        "daily {date} contains {symbol}, but the requested daily_basic row is missing"
                    )));
                }
                if let Some(valuation_row) = valuation_row {
                    for field in DAILY_BASIC_COLUMNS {
                        if requested.contains(field)
                            && let Some(value) = optional_number(batch, field, valuation_row)
                                .map_err(|reason| {
                                    self.source_error(format!(
                                        "invalid daily_basic {date} row {valuation_row}: {reason}"
                                    ))
                                })?
                        {
                            push_number(&mut values, requested, field, value);
                        }
                    }
                }
            }
            if let Some((batch, by_symbol)) = &cb_basic_sidecar
                && let Some(&basic_row) = by_symbol.get(&symbol)
            {
                for field in ["issue_size", "conv_price"] {
                    if requested.contains(field)
                        && let Ok(Some(value)) = optional_number(batch, field, basic_row)
                    {
                        push_number(&mut values, requested, field, value);
                    }
                }
            }
            rows.push(TypedRawRow { values });
        }
        Ok((rows, transition_samples))
    }

    /// Open a bounded, read-only scan under the same product/schema checks as
    /// `DataSource::pull_batch`.  The returned guard owns no market rows.
    pub fn begin_bounded_read(&self, window: DateRange) -> Result<TushareBoundedRead, DataError> {
        if let Some(owner) = &self.security_code_history {
            let as_of = self.security_code_history_as_of.ok_or_else(|| {
                self.source_error("code-history bounded read lacks an inclusive research cutoff")
            })?;
            owner.at_cutoff(as_of)?;
            owner.validate_sources()?;
        }
        let state = self.validate_products()?;
        let observation_snapshot = self.observation_snapshot(&state)?;
        let received_at = self.received_at(&state)?;
        let dates = self.open_dates(Some(window))?;
        Ok(TushareBoundedRead {
            dates,
            observation_snapshot,
            received_at,
        })
    }

    /// Decode exactly one accepted trading-date partition.  Schema mapping,
    /// canonical derivation, dtype normalization, deduplication, and Gateway
    /// checks remain the Feed owner's next stage.
    pub fn pull_bounded_date(
        &self,
        read: &TushareBoundedRead,
        ordinal: usize,
    ) -> Result<RawBatch, DataError> {
        let date = read.dates.get(ordinal).ok_or_else(|| {
            self.source_error(format!(
                "bounded Tushare date ordinal {ordinal} is outside {} dates",
                read.dates.len()
            ))
        })?;
        Ok(RawBatch {
            source: self.id,
            rows: RawRows::Typed(self.rows_for_date(date, &self.requested_columns())?),
            received_at: read.received_at,
            encoding_applied: true,
        })
    }

    /// Close the scan by proving that none of its requested source
    /// prerequisites changed while partitions were being drained.
    pub fn finish_bounded_read(&self, read: &TushareBoundedRead) -> Result<(), DataError> {
        self.verify_observation_snapshot(&read.observation_snapshot)?;
        if let Some(owner) = &self.security_code_history {
            owner.validate_sources()?;
        }
        Ok(())
    }
}

/// Test-support projection of the durable Tushare observation used by
/// cross-layer real-data anchors. The physical reader remains owned by the
/// data submodule; downstream tests receive only parsed dates and observation
/// timestamps, never parquet paths or hand-written version identities.
#[cfg(any(test, feature = "test-support"))]
pub fn real_calendar_snapshot(
    root: impl Into<PathBuf>,
    window: DateRange,
) -> Result<(Vec<Date>, Timestamp, Timestamp), DataError> {
    let source = TushareHiveSource::new(SourceId(0), root);
    let state = source.load_state()?;
    let observation = source.observation_snapshot(&state)?;
    let (_, calendar_observed_at) = source.observed_at(&state, "trade_cal")?;
    let received_at = source.received_at(&state)?;
    let dates = source
        .open_dates(Some(window))?
        .into_iter()
        .map(|value| {
            parse_yyyymmdd(&value).map_err(|reason| {
                source.source_error(format!("invalid real trade_cal date {value:?}: {reason}"))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    source.verify_observation_snapshot(&observation)?;
    Ok((dates, calendar_observed_at, received_at))
}

/// Observation authority for the existing OHLC plus daily_basic oracle inputs.
/// Reuse the source's pending-run and timestamp admission for every table.
#[cfg(test)]
pub fn real_oracle_observation_times(
    root: impl Into<PathBuf>,
) -> Result<std::collections::BTreeMap<&'static str, Timestamp>, DataError> {
    let source = TushareHiveSource::new(SourceId(0), root);
    let state = source.load_state()?;
    PREREQUISITES
        .iter()
        .copied()
        .chain(std::iter::once("daily_basic"))
        .map(|table| {
            source
                .observed_at(&state, table)
                .map(|(_, time)| (table, time))
        })
        .collect()
}

impl DataSource for TushareHiveSource {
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
        // Tushare products are revision-bearing snapshots. Incremental sync
        // must re-read its explicit window rather than hide corrections
        // behind a row watermark.
        Ok(None)
    }

    fn ack(&mut self, _dataset: &DatasetHandle, _cursor: &SyncCursor) -> Result<(), DataError> {
        // Revision-bearing snapshots deliberately keep no row watermark.
        // Acknowledgement is therefore an idempotent no-op.
        Ok(())
    }

    fn validate(&self) -> Result<(), DataError> {
        self.validate_products().map(|_| ())
    }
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

fn column<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a dyn Array, String> {
    batch
        .column_by_name(name)
        .map(|array| array.as_ref())
        .ok_or_else(|| format!("column {name:?} is missing"))
}

fn required_text(batch: &RecordBatch, name: &str, row: usize) -> Result<String, String> {
    let array = column(batch, name)?;
    if array.is_null(row) {
        return Err(format!("column {name:?} is null"));
    }
    match array.data_type() {
        DataType::Utf8 => Ok(array
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| format!("column {name:?} Utf8 downcast failed"))?
            .value(row)
            .to_string()),
        DataType::LargeUtf8 => Ok(array
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .ok_or_else(|| format!("column {name:?} LargeUtf8 downcast failed"))?
            .value(row)
            .to_string()),
        other => Err(format!("column {name:?} has type {other:?}, expected Utf8")),
    }
}

pub fn required_date_text(batch: &RecordBatch, name: &str, row: usize) -> Result<String, String> {
    let array = column(batch, name)?;
    if array.is_null(row) {
        return Err(format!("column {name:?} is null"));
    }
    let value = match array.data_type() {
        DataType::Utf8 | DataType::LargeUtf8 => required_text(batch, name, row)?,
        DataType::Int64 => array
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| format!("column {name:?} Int64 downcast failed"))?
            .value(row)
            .to_string(),
        DataType::Int32 => array
            .as_any()
            .downcast_ref::<Int32Array>()
            .ok_or_else(|| format!("column {name:?} Int32 downcast failed"))?
            .value(row)
            .to_string(),
        DataType::UInt64 => array
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| format!("column {name:?} UInt64 downcast failed"))?
            .value(row)
            .to_string(),
        DataType::UInt32 => array
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| format!("column {name:?} UInt32 downcast failed"))?
            .value(row)
            .to_string(),
        other => {
            return Err(format!(
                "column {name:?} has type {other:?}, expected YYYYMMDD text/integer"
            ));
        }
    };
    validate_date_component(name, &value).map_err(|error| error.to_string())?;
    Ok(value)
}

fn verify_partition_date(batch: &RecordBatch, row: usize, partition: &str) -> Result<(), String> {
    if batch.column_by_name("trade_date").is_some()
        && required_date_text(batch, "trade_date", row)? != partition
    {
        return Err(format!(
            "row {row} trade_date differs from partition {partition}"
        ));
    }
    Ok(())
}

fn required_number(batch: &RecordBatch, name: &str, row: usize) -> Result<f64, String> {
    optional_number(batch, name, row)?.ok_or_else(|| format!("column {name:?} is null"))
}

#[cfg(test)]
pub fn code_history_audit_number(
    batch: &RecordBatch,
    name: &str,
    row: usize,
) -> Result<Option<f64>, String> {
    optional_number(batch, name, row)
}

#[cfg(test)]
pub fn code_history_audit_partition_date(
    batch: &RecordBatch,
    row: usize,
    partition: &str,
) -> Result<(), String> {
    verify_partition_date(batch, row, partition)
}

fn optional_number(batch: &RecordBatch, name: &str, row: usize) -> Result<Option<f64>, String> {
    let array = column(batch, name)?;
    if array.is_null(row) || matches!(array.data_type(), DataType::Null) {
        return Ok(None);
    }
    let value = match array.data_type() {
        DataType::Float64 => array
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or_else(|| format!("column {name:?} Float64 downcast failed"))?
            .value(row),
        DataType::Float32 => f64::from(
            array
                .as_any()
                .downcast_ref::<Float32Array>()
                .ok_or_else(|| format!("column {name:?} Float32 downcast failed"))?
                .value(row),
        ),
        DataType::Int64 => array
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| format!("column {name:?} Int64 downcast failed"))?
            .value(row) as f64,
        DataType::Int32 => f64::from(
            array
                .as_any()
                .downcast_ref::<Int32Array>()
                .ok_or_else(|| format!("column {name:?} Int32 downcast failed"))?
                .value(row),
        ),
        DataType::UInt64 => array
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| format!("column {name:?} UInt64 downcast failed"))?
            .value(row) as f64,
        DataType::UInt32 => f64::from(
            array
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| format!("column {name:?} UInt32 downcast failed"))?
                .value(row),
        ),
        DataType::Utf8 | DataType::LargeUtf8 => required_text(batch, name, row)?
            .parse::<f64>()
            .map_err(|error| format!("column {name:?} is not numeric: {error}"))?,
        other => {
            return Err(format!(
                "column {name:?} has unsupported numeric type {other:?}"
            ));
        }
    };
    if !value.is_finite() {
        return Err(format!("column {name:?} is not finite"));
    }
    Ok(Some(value))
}

fn push_text(
    values: &mut Vec<(FieldName, TypedValue)>,
    requested: &HashSet<&str>,
    name: &str,
    value: &str,
) {
    if requested.contains(name) {
        values.push((FieldName::new(name), TypedValue::Text(value.to_string())));
    }
}

fn push_integer(
    values: &mut Vec<(FieldName, TypedValue)>,
    requested: &HashSet<&str>,
    name: &str,
    value: i64,
) {
    if requested.contains(name) {
        values.push((FieldName::new(name), TypedValue::Integer(value)));
    }
}

fn push_number(
    values: &mut Vec<(FieldName, TypedValue)>,
    requested: &HashSet<&str>,
    name: &str,
    value: f64,
) {
    if requested.contains(name) {
        values.push((FieldName::new(name), TypedValue::Number(value)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Master, SyncMode, assemble};
    use alfars_core::time::{ProdCtx, VisibilityCtx};

    #[test]
    fn tushare_observation_timestamp_is_exact_utc() {
        let parsed = parse_observed_at("20260815T025553211334000Z").unwrap();
        assert_eq!(parsed.micros(), 1_786_762_553_211_334);
    }

    fn write_test_fetch_state(path: &std::path::Path, state: &FetchState) {
        let mut obj = serde_json::Map::new();
        obj.insert(
            "version".to_string(),
            serde_json::Value::Number(state.version.max(2).into()),
        );
        let tables = state
            .tables
            .iter()
            .map(|(k, v)| (k.clone(), serde_json::Value::Object(v.clone())))
            .collect();
        obj.insert("tables".to_string(), serde_json::Value::Object(tables));
        let bytes = serde_json::to_vec_pretty(&serde_json::Value::Object(obj)).unwrap();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn tushare_source_rejects_prerequisite_change_during_read() {
        let dir = tempfile::tempdir().unwrap();
        let source = TushareHiveSource::new(SourceId(1), dir.path());
        let mut state = FetchState {
            version: 2,
            tables: BTreeMap::new(),
        };
        for table in PREREQUISITES {
            state.tables.entry(table.to_string()).or_default().insert(
                "last_observed_at".to_string(),
                serde_json::Value::String("20260815T010000000000000Z".to_string()),
            );
        }
        write_test_fetch_state(&source.state_path(), &state);
        let snapshot = source.observation_snapshot(&state).unwrap();
        source.verify_observation_snapshot(&snapshot).unwrap();

        state.tables.entry("daily".to_string()).or_default().insert(
            "last_observed_at".to_string(),
            serde_json::Value::String("20260815T020000000000000Z".to_string()),
        );
        write_test_fetch_state(&source.state_path(), &state);
        let error = source.verify_observation_snapshot(&snapshot).unwrap_err();
        assert!(format!("{error:?}").contains("changed during read"));

        state.tables.entry("daily".to_string()).or_default().insert(
            "pending_run".to_string(),
            serde_json::json!({"run_id": "concurrent"}),
        );
        write_test_fetch_state(&source.state_path(), &state);
        let error = source.verify_observation_snapshot(&snapshot).unwrap_err();
        assert!(format!("{error:?}").contains("durable pending run"));
    }

    #[test]
    fn tushare_trade_date_parser_rejects_non_civil_dates() {
        assert!(parse_yyyymmdd("20240229").is_ok());
        assert!(parse_yyyymmdd("20240230").is_err());
        assert!(parse_yyyymmdd("2024-02-29").is_err());
    }

    #[test]
    fn tushare_bse_rows_do_not_require_daily_basic_partners() {
        use arrow::datatypes::{Field, Schema};

        let temporary = tempfile::tempdir().unwrap();
        let date = "20180102";
        let write = |table: &str, batch: &RecordBatch| {
            let path = temporary
                .path()
                .join(format!("hive/{table}/trade_date={date}/{date}.parquet"));
            super::super::hive::write_parquet(&path, batch).unwrap();
        };
        let codes =
            |values: &[&str]| -> Arc<dyn Array> { Arc::new(StringArray::from(values.to_vec())) };
        let floats =
            |values: &[f64]| -> Arc<dyn Array> { Arc::new(Float64Array::from(values.to_vec())) };

        // Two SH/SZ securities plus two BSE securities; the BSE rows have no
        // daily_basic partner, which must not fail the strict join.
        let make_daily = |syms: &[&str]| {
            let n = syms.len();
            let ones = vec![10.0; n];
            let vols = vec![100.0; n];
            RecordBatch::try_new(
                Arc::new(Schema::new(vec![
                    Field::new("ts_code", DataType::Utf8, false),
                    Field::new("open", DataType::Float64, false),
                    Field::new("high", DataType::Float64, false),
                    Field::new("low", DataType::Float64, false),
                    Field::new("close", DataType::Float64, false),
                    Field::new("pre_close", DataType::Float64, false),
                    Field::new("vol", DataType::Float64, false),
                    Field::new("amount", DataType::Float64, false),
                ])),
                vec![
                    codes(syms),
                    floats(&ones),
                    floats(&ones),
                    floats(&ones),
                    floats(&ones),
                    floats(&ones),
                    floats(&vols),
                    floats(&vols),
                ],
            )
            .unwrap()
        };
        let symbols = ["600001.SH", "000001.SZ", "430047.BJ", "920001.BJ"];
        let daily = make_daily(&symbols);
        write("daily", &daily);
        let adjustment = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("ts_code", DataType::Utf8, false),
                Field::new("adj_factor", DataType::Float64, false),
            ])),
            vec![codes(&symbols), floats(&[1.0, 1.0, 1.0, 1.0])],
        )
        .unwrap();
        write("adj_factor", &adjustment);

        let complete = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("ts_code", DataType::Utf8, false),
                Field::new("pe", DataType::Float64, false),
                Field::new("pb", DataType::Float64, false),
            ])),
            vec![
                codes(&["600001.SH", "000001.SZ"]),
                floats(&[10.0, 11.0]),
                floats(&[1.0, 2.0]),
            ],
        )
        .unwrap();
        write("daily_basic", &complete);

        let source = valuation_source(temporary.path());
        let requested = source.requested_columns();
        let rows = source.rows_for_date(date, &requested).unwrap();
        assert_eq!(rows.len(), 2, "BSE rows are outside the product");
        let valuations = rows
            .iter()
            .map(|row| {
                row.values
                    .iter()
                    .find(|(field, _)| field.as_str() == "pe")
                    .map(|(_, value)| match value {
                        TypedValue::Number(value) => *value,
                        other => panic!("unexpected pe value {other:?}"),
                    })
                    .unwrap()
            })
            .collect::<Vec<_>>();
        assert_eq!(valuations, vec![10.0, 11.0]);

        // A missing SH/SZ partner still fails closed even when the remaining
        // daily_basic rows are BSE rows.
        let bse_only = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("ts_code", DataType::Utf8, false),
                Field::new("pe", DataType::Float64, false),
                Field::new("pb", DataType::Float64, false),
            ])),
            vec![
                codes(&["430047.BJ", "920001.BJ"]),
                floats(&[20.0, 21.0]),
                floats(&[3.0, 4.0]),
            ],
        )
        .unwrap();
        write("daily_basic", &bse_only);
        let error = source.rows_for_date(date, &requested).unwrap_err();
        let text = format!("{error:?}");
        assert!(
            text.contains("requested daily_basic row is missing"),
            "{text}"
        );
        assert!(text.contains("600001.SH"), "{text}");
        assert!(
            !text.contains(".BJ"),
            "BSE rows are never reported as missing partners: {text}"
        );

        // A partition holding only BSE rows needs no partner at all.
        let bse_daily = make_daily(&["430047.BJ", "920001.BJ"]);
        write("daily", &bse_daily);
        write("daily_basic", &complete.slice(0, 0));
        assert!(source.rows_for_date(date, &requested).unwrap().is_empty());
    }

    fn valuation_source(root: &std::path::Path) -> TushareHiveSource {
        let entries = ["pe", "pb"]
            .iter()
            .map(|name| crate::SchemaMapEntry {
                source_column: (*name).to_string(),
                field: FieldName::new(*name),
                dtype: crate::FieldDType::Ratio,
                unit_from: None,
                tz_from: None,
            })
            .collect();
        TushareHiveSource::new(SourceId(1), root).with_schema_map(SourceSchemaMap { entries })
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn tushare_real_valuation_source_dependencies_and_invalid_joins() {
        let root = crate::testkit::require_tushare_root(
            "tushare_real_valuation_source_dependencies_and_invalid_joins",
        )
        .unwrap();
        let temporary = tempfile::tempdir().unwrap();
        let date = "20240614";
        let source = valuation_source(temporary.path());
        let mut state = FetchState::load(&root.join("_fetch_state.json")).unwrap();
        write_test_fetch_state(&source.state_path(), &state);
        let snapshot = source.observation_snapshot(&state).unwrap();
        assert_eq!(snapshot.len(), 5);
        let price_source = TushareHiveSource::new(SourceId(2), temporary.path());
        let price_snapshot = price_source.observation_snapshot(&state).unwrap();
        assert_eq!(price_snapshot.len(), 4);
        assert_eq!(price_source.requested_columns().len(), 10);

        // Remove authentic metadata rather than inventing a source observation.
        state.tables.remove("daily_basic");
        write_test_fetch_state(&source.state_path(), &state);
        assert!(source.verify_observation_snapshot(&snapshot).is_err());
        price_source
            .verify_observation_snapshot(&price_snapshot)
            .unwrap();

        for table in ["daily", "adj_factor", "daily_basic"] {
            let relative = format!("hive/{table}/trade_date={date}/{date}.parquet");
            let destination = temporary.path().join(&relative);
            std::fs::create_dir_all(destination.parent().unwrap()).unwrap();
            std::fs::copy(root.join(relative), destination).unwrap();
        }
        let requested = source.requested_columns();
        let complete = source.rows_for_date(date, &requested).unwrap();
        let history = valuation_source(temporary.path()).for_factor_history();
        assert_eq!(history.rows_for_date(date, &requested).unwrap(), complete);
        // Genuine observations from a different trading day must not be
        // relabelled by the destination directory's date.
        for table in ["daily", "adj_factor", "daily_basic"] {
            let relative = format!("hive/{table}/trade_date={date}/{date}.parquet");
            let destination = temporary.path().join(&relative);
            let mut previous = read_parquet(
                &root.join(format!("hive/{table}/trade_date=20240613/20240613.parquet")),
            )
            .unwrap();
            if previous.column_by_name("trade_date").is_none() {
                // Canonical Hive omits partition keys. Retain the genuine
                // source date explicitly before placing rows under a wrong
                // path, so this tests row/path conflict rather than missing joins.
                let mut fields = previous.schema().fields().to_vec();
                fields.push(Arc::new(arrow::datatypes::Field::new(
                    "trade_date",
                    DataType::Utf8,
                    false,
                )));
                let mut columns = previous.columns().to_vec();
                columns.push(Arc::new(StringArray::from(vec![
                    "20240613";
                    previous.num_rows()
                ])));
                previous =
                    RecordBatch::try_new(Arc::new(arrow::datatypes::Schema::new(fields)), columns)
                        .unwrap();
            }
            super::super::hive::write_parquet(&destination, &previous).unwrap();
            let error = source.rows_for_date(date, &requested).unwrap_err();
            assert!(
                format!("{error:?}").contains("trade_date differs from partition"),
                "{table}: {error:?}"
            );
            assert!(history.rows_for_date(date, &requested).is_err());
            std::fs::copy(root.join(relative), destination).unwrap();
        }
        let basic_path = temporary
            .path()
            .join(format!("hive/daily_basic/trade_date={date}/{date}.parquet"));
        let basic = read_parquet(&basic_path).unwrap();
        let duplicated =
            super::super::hive::concat_batches(&[basic.clone(), basic.slice(0, 1)]).unwrap();
        super::super::hive::write_parquet(&basic_path, &duplicated).unwrap();
        let error = source.rows_for_date(date, &requested).unwrap_err();
        assert!(format!("{error:?}").contains("duplicate rows"));
        assert!(history.rows_for_date(date, &requested).is_err());

        let daily_path = temporary
            .path()
            .join(format!("hive/daily/trade_date={date}/{date}.parquet"));
        let daily = read_parquet(&daily_path).unwrap();
        let symbol = required_text(&daily, "ts_code", 0).unwrap();
        let retained: Vec<u32> = (0..basic.num_rows())
            .filter(|row| required_text(&basic, "ts_code", *row).unwrap() != symbol)
            .map(|row| row as u32)
            .collect();
        let missing = super::super::hive::select_rows(&basic, &retained).unwrap();
        super::super::hive::write_parquet(&basic_path, &missing).unwrap();
        let error = source.rows_for_date(date, &requested).unwrap_err();
        assert!(format!("{error:?}").contains("requested daily_basic row is missing"));
        let partial = history.rows_for_date(date, &requested).unwrap();
        assert_eq!(partial.len(), complete.len());
        for (row, (actual, expected)) in partial.iter().zip(&complete).enumerate() {
            if required_text(&daily, "ts_code", row).unwrap() == symbol {
                assert!(
                    actual.values.is_empty(),
                    "absent requested PE/PB stay unavailable"
                );
            } else {
                assert_eq!(actual, expected, "unrelated stock changed");
            }
        }
        std::fs::remove_file(basic_path).unwrap();
        assert!(source.rows_for_date(date, &requested).is_err());
        assert!(history.rows_for_date(date, &requested).is_err());
        assert!(
            price_source
                .rows_for_date(date, &price_source.requested_columns())
                .is_ok()
        );
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn factor_library_binding_partial_history_keeps_raw_and_rejects_adjustment() {
        use crate::{AdjustmentAnchor, CleanRows, MissingReason, PanelPriceBasis};
        let root = crate::testkit::require_tushare_root(
            "factor_library_binding_partial_history_keeps_raw_and_rejects_adjustment",
        )
        .unwrap();
        let root_text = serde_json::to_string(root.to_str().unwrap()).unwrap();
        let config = crate::storage::config::parse_config(&format!(
            r#"
version = 1
[env]
scope = "research"
[data]
calendar_source = "local_daily"
[[data.sources]]
name = "local_daily"
kind = "tushare"
transport = "FileScan"
params = {{ root = {root_text} }}
rename = {{ ts_code = "symbol", trade_date = "trade_date", open = "open", high = "high", low = "low", close = "close", pre_close = "prev_close", vol = "volume", amount = "amount", adj_factor = "adj_factor", pe = "pe", pe_ttm = "pe_ttm", pb = "pb", ps = "ps", ps_ttm = "ps_ttm", total_mv = "total_mv", circ_mv = "circ_mv", turnover_rate = "turnover_rate", turnover_rate_f = "turnover_rate_f", volume_ratio = "volume_ratio", dv_ratio = "dv_ratio", dv_ttm = "dv_ttm", total_share = "total_share", float_share = "float_share", free_share = "free_share" }}
derive = ["vwap"]
[[data.datasets]]
name = "daily"
source = "local_daily"
frequency = "1d"
[[data.market_inputs]]
market = "CN"
frequency = "1d"
dataset = "daily"
"#
        ))
        .unwrap();
        let env = crate::storage::config::assemble(&config).unwrap();
        let dataset = env.registry.resolve("daily").unwrap();
        let id = env.registry.descriptor(&dataset).unwrap().source;
        let capabilities = env.feed.inspect_source_capabilities(id).unwrap();
        let make_source = || {
            TushareHiveSource::new(id, &root)
                .with_schema_map(capabilities.schema_map.clone())
                .with_derived_fields(capabilities.derived_fields.clone())
                .with_symbols(vec!["600018.SH".into()])
        };
        let strict = make_source();
        let requested = strict.requested_columns();
        let date = "20050705";
        let error = strict.rows_for_date(date, &requested).unwrap_err();
        assert!(format!("{error:?}").contains("matching adj_factor row is missing"));
        let history = make_source().for_factor_history();
        let rows = history.rows_for_date(date, &requested).unwrap();
        assert_eq!(rows.len(), 1);
        let state = FetchState::load(&root.join("_fetch_state.json")).unwrap();
        let clean = env
            .feed
            .project_expr_corpus_batch(
                id,
                dataset,
                RawBatch {
                    source: id,
                    rows: RawRows::Typed(rows),
                    received_at: history.received_at(&state).unwrap(),
                    encoding_applied: true,
                },
            )
            .unwrap();
        let CleanRows::Numeric(rows) = clean.rows else {
            panic!("numeric Data output required")
        };
        assert_eq!(rows.len(), 1);
        let actual = |name: &str| {
            rows[0]
                .fields
                .iter()
                .find(|(f, _)| f.as_str() == name)
                .unwrap()
                .1
        };
        let daily =
            read_parquet(&root.join(format!("hive/daily/trade_date={date}/{date}.parquet")))
                .unwrap();
        let row = (0..daily.num_rows())
            .find(|i| required_text(&daily, "ts_code", *i).unwrap() == "600018.SH")
            .unwrap();
        for (vendor, canonical, multiplier) in [
            ("close", "close", 1.0),
            ("vol", "volume", 100.0),
            ("amount", "amount", 1000.0),
        ] {
            let expected = required_number(&daily, vendor, row).unwrap() * multiplier;
            assert_eq!(actual(canonical).to_bits(), expected.to_bits());
        }
        assert_eq!(actual("close"), 15.92); // Fresh TuShare observation, not a generated price.
        assert!(actual("adj_factor").is_nan());
        assert_eq!(rows[0].missing, Some(MissingReason::Missing));
        let fields = ["adj_factor", "close"].map(FieldName::new);
        let day = Date::from_civil(2005, 7, 5).unwrap();
        let cal = env.bound_calendar().unwrap();
        let dates = cal
            .semantics()
            .trading_days_in(DateRange::new(day, day).unwrap());
        let values = vec![actual("adj_factor"), actual("close")];
        let missing = vec![Some(MissingReason::Missing), None];
        let (raw, masks) = crate::feed::pool::apply_panel_price_basis(
            &fields,
            &fields,
            &dates,
            &[rows[0].instrument],
            PanelPriceBasis::Raw,
            values.clone(),
            missing.clone(),
        )
        .unwrap();
        assert!(raw[0].is_nan());
        assert_eq!(raw[1], actual("close"));
        assert_eq!(masks, missing);
        assert!(matches!(
            crate::feed::pool::apply_panel_price_basis(
                &fields,
                &[FieldName::new("close")],
                &dates,
                &[rows[0].instrument],
                PanelPriceBasis::BackwardAdjusted {
                    anchor: AdjustmentAnchor::FirstValid
                },
                values,
                missing,
            ),
            Err(DataError::PriceUnavailable { .. })
        ));

        // An empty genuine companion selection is allowed, a missing column/file is not.
        let temporary = tempfile::tempdir().unwrap();
        let good_day = "20240614";
        for table in ["daily", "adj_factor"] {
            let relative = format!("hive/{table}/trade_date={good_day}/{good_day}.parquet");
            let destination = temporary.path().join(&relative);
            std::fs::create_dir_all(destination.parent().unwrap()).unwrap();
            std::fs::copy(root.join(relative), destination).unwrap();
        }
        let source = TushareHiveSource::new(id, temporary.path()).for_factor_history();
        let requested = source.requested_columns();
        let path = temporary.path().join(format!(
            "hive/adj_factor/trade_date={good_day}/{good_day}.parquet"
        ));
        let adjustment = read_parquet(&path).unwrap().slice(0, 0);
        super::super::hive::write_parquet(&path, &adjustment).unwrap();
        let partial = source.rows_for_date(good_day, &requested).unwrap();
        assert!(!partial.is_empty());
        assert!(
            partial
                .iter()
                .all(|r| !r.values.iter().any(|(f, _)| f.as_str() == "adj_factor"))
        );
        let columns = adjustment
            .schema()
            .fields()
            .iter()
            .enumerate()
            .filter_map(|(i, f)| (f.name() != "adj_factor").then_some(i))
            .collect::<Vec<_>>();
        super::super::hive::write_parquet(&path, &adjustment.project(&columns).unwrap()).unwrap();
        assert!(source.rows_for_date(good_day, &requested).is_err());
        std::fs::remove_file(path).unwrap();
        assert!(source.rows_for_date(good_day, &requested).is_err());
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn tushare_real_valuation_data_api_preserves_values_and_nulls() {
        let root = crate::testkit::require_tushare_root(
            "tushare_real_valuation_data_api_preserves_values_and_nulls",
        )
        .unwrap();
        let basic =
            read_parquet(&root.join("hive/daily_basic/trade_date=20240614/20240614.parquet"))
                .unwrap();
        // The reference is the published Arrow cells, independent of source
        // optional_number and its date/symbol join implementation.
        let codes = basic
            .column_by_name("ts_code")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let pe = basic
            .column_by_name("pe")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        let pb = basic
            .column_by_name("pb")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        let finite = (0..basic.num_rows())
            .find(|row| !pe.is_null(*row) && !pb.is_null(*row))
            .unwrap();
        let missing = (0..basic.num_rows())
            .find(|row| pe.is_null(*row) && !pb.is_null(*row))
            .unwrap();
        let mut selected = vec![finite, missing];
        if let Some(negative) =
            (0..basic.num_rows()).find(|row| !pb.is_null(*row) && pb.value(*row) < 0.0)
        {
            selected.push(negative);
        }
        let instruments: String = selected
            .iter()
            .map(|row| {
                format!(
                    "[[instrument.symbols]]\nsymbol = {:?}\nasset_class = \"equity\"\n",
                    codes.value(*row)
                )
            })
            .collect();
        let root_text = root.to_string_lossy().replace('\\', "/");
        let config = format!(
            r#"
version = 1
[env]
scope = "research"
{instruments}
[[data.sources]]
name = "tushare_valuation"
kind = "tushare"
transport = "FileScan"
params = {{ root = "{root_text}" }}
rename = {{ ts_code = "symbol", trade_date = "trade_date", close = "close", pe = "pe", pb = "pb" }}
[[data.datasets]]
name = "stock_valuation"
source = "tushare_valuation"
frequency = "1d"
"#
        );
        let parsed = crate::storage::config::parse_config(&config).unwrap();
        let mut env = assemble(&parsed).unwrap();
        let source = env.sources[0].1;
        let dataset = env.datasets[0].1;
        let master = Master::new(&env.archive, &env.registry);
        let pool = env.pool(&master);
        let day = Date::from_civil(2024, 6, 14).unwrap();
        let window = DateRange::new(day, day).unwrap();
        env.feed
            .sync(
                &pool,
                &source,
                &dataset,
                SyncMode::FullBaseline,
                Some(window),
            )
            .unwrap();
        let fields = [FieldName::new("pe"), FieldName::new("pb")];
        for row in selected {
            let slice = pool
                .slice(
                    &VisibilityCtx::Prod(ProdCtx),
                    &dataset,
                    crate::storage::sources::stable_instrument_id(codes.value(row)),
                    window,
                    &fields,
                )
                .unwrap();
            assert_eq!(slice.rows.len(), 1);
            for (field, published) in [("pe", pe), ("pb", pb)] {
                let actual = &slice
                    .columns
                    .iter()
                    .find(|(name, _)| name.as_str() == field)
                    .unwrap()
                    .1;
                let reason = &slice
                    .missing
                    .iter()
                    .find(|(name, _)| name.as_str() == field)
                    .unwrap()
                    .1;
                if published.is_null(row) {
                    assert!(actual[0].is_nan());
                    assert_eq!(reason[0], Some(crate::MissingReason::Missing));
                } else {
                    assert_eq!(actual[0].to_bits(), published.value(row).to_bits());
                    assert!(reason[0].is_none());
                }
            }
        }
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn factor_library_binding_daily_basic_units_and_nulls() {
        let root = crate::testkit::require_tushare_root(
            "factor_library_binding_daily_basic_units_and_nulls",
        )
        .unwrap();
        let basic =
            read_parquet(&root.join("hive/daily_basic/trade_date=20240614/20240614.parquet"))
                .unwrap();
        let codes = basic
            .column_by_name("ts_code")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let references: Vec<(&str, &Float64Array, f64)> = DAILY_BASIC_COLUMNS
            .iter()
            .map(|&name| {
                let values = basic
                    .column_by_name(name)
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .unwrap();
                // Independent provider-unit anchor: TuShare doc_id=32.
                let multiplier = match name {
                    "turnover_rate" | "turnover_rate_f" | "dv_ratio" | "dv_ttm" => 0.01,
                    "total_share" | "float_share" | "free_share" | "total_mv" | "circ_mv" => {
                        10_000.0
                    }
                    _ => 1.0,
                };
                (name, values, multiplier)
            })
            .collect();
        // Cover at least one genuine present and null cell of every column
        // having that class in the authentic partition, not invented values.
        let mut selected = BTreeSet::new();
        for (_, values, _) in &references {
            selected.extend((0..values.len()).find(|&i| values.is_null(i)));
            selected.extend((0..values.len()).find(|&i| !values.is_null(i)));
        }
        let instruments: String = selected
            .iter()
            .map(|&row| {
                format!(
                    "[[instrument.symbols]]\nsymbol = {:?}\nasset_class = \"equity\"\n",
                    codes.value(row)
                )
            })
            .collect();
        let rename = DAILY_BASIC_COLUMNS
            .iter()
            .map(|name| format!("{name} = \"{name}\""))
            .collect::<Vec<_>>()
            .join(", ");
        let root_text = root.to_string_lossy().replace('\\', "/");
        let config = format!(
            r#"
version = 1
[env]
scope = "research"
{instruments}
[[data.sources]]
name = "daily_library"
kind = "tushare"
transport = "FileScan"
params = {{ root = "{root_text}" }}
rename = {{ ts_code = "symbol", trade_date = "trade_date", {rename} }}
[[data.datasets]]
name = "daily_library"
source = "daily_library"
frequency = "1d"
"#
        );
        let parsed = crate::storage::config::parse_config(&config).unwrap();
        let mut env = assemble(&parsed).unwrap();
        let source = env.sources[0].1;
        let dataset = env.datasets[0].1;
        let master = Master::new(&env.archive, &env.registry);
        let pool = env.pool(&master);
        let day = Date::from_civil(2024, 6, 14).unwrap();
        let window = DateRange::new(day, day).unwrap();
        env.feed
            .sync(
                &pool,
                &source,
                &dataset,
                SyncMode::FullBaseline,
                Some(window),
            )
            .unwrap();
        let fields = DAILY_BASIC_COLUMNS
            .iter()
            .map(|name| FieldName::new(*name))
            .collect::<Vec<_>>();
        let mut observed_nulls = 0;
        for row in selected {
            let slice = pool
                .slice(
                    &VisibilityCtx::Prod(ProdCtx),
                    &dataset,
                    crate::storage::sources::stable_instrument_id(codes.value(row)),
                    window,
                    &fields,
                )
                .unwrap();
            assert_eq!(slice.rows.len(), 1);
            for (name, published, multiplier) in &references {
                let actual = &slice
                    .columns
                    .iter()
                    .find(|(field, _)| field.as_str() == *name)
                    .unwrap()
                    .1;
                let missing = &slice
                    .missing
                    .iter()
                    .find(|(field, _)| field.as_str() == *name)
                    .unwrap()
                    .1;
                if published.is_null(row) {
                    observed_nulls += 1;
                    assert!(actual[0].is_nan(), "{name}");
                    assert_eq!(missing[0], Some(crate::MissingReason::Missing));
                } else {
                    assert_eq!(
                        actual[0].to_bits(),
                        (published.value(row) * multiplier).to_bits(),
                        "{name}"
                    );
                    assert!(missing[0].is_none(), "{name}");
                }
            }
        }
        assert!(observed_nulls > 0, "provider null anchor must be exercised");
    }

    /// Real-data acceptance. This intentionally has no mock, synthetic
    /// fallback, ignore flag, or environment-based skip. The configured
    /// Tushare lake must contain both symbols and all three trading days.
    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn tushare_real_canonical_data_api_two_symbols_three_days() {
        let root = crate::testkit::require_tushare_root(
            "tushare_real_canonical_data_api_two_symbols_three_days",
        )
        .unwrap()
        .to_str()
        .expect("Tushare save_dir must be UTF-8")
        .replace('\\', "\\\\")
        .replace('"', "\\\"");
        let config = format!(
            r#"
version = 1

[env]
scope = "research"

[[instrument.symbols]]
symbol = "000001.SZ"
asset_class = "equity"

[[instrument.symbols]]
symbol = "000002.SZ"
asset_class = "equity"

[[data.sources]]
name = "tushare_daily"
kind = "tushare"
transport = "FileScan"
params = {{ root = "{root}" }}
rename = {{ ts_code = "symbol", trade_date = "trade_date", close = "close", vol = "volume", amount = "amount", adj_factor = "adj_factor" }}
derive = ["vwap"]

[[data.datasets]]
name = "stock_1d_000001"
source = "tushare_daily"
frequency = "1d"

[[data.datasets]]
name = "stock_1d_000002"
source = "tushare_daily"
frequency = "1d"
"#
        );
        let parsed = crate::storage::config::parse_config(&config)
            .expect("real Tushare acceptance config must parse");
        let mut env = assemble(&parsed).expect("real Tushare source must assemble");
        let source = env.sources[0].1;
        let master = Master::new(&env.archive, &env.registry);
        let pool = env.pool(&master);
        let window = DateRange::new(
            Date::from_civil(2024, 6, 12).unwrap(),
            Date::from_civil(2024, 6, 14).unwrap(),
        )
        .unwrap();
        let fields = ["close", "volume", "amount", "vwap", "adj_factor"].map(FieldName::new);

        for (dataset_name, expect_factor_change) in
            [("stock_1d_000001", true), ("stock_1d_000002", false)]
        {
            let dataset = env
                .datasets
                .iter()
                .find(|(name, _)| name == dataset_name)
                .map(|(_, handle)| *handle)
                .unwrap_or_else(|| panic!("dataset {dataset_name} must be assembled"));
            let first = env
                .feed
                .sync(
                    &pool,
                    &source,
                    &dataset,
                    SyncMode::FullBaseline,
                    Some(window),
                )
                .unwrap_or_else(|error| panic!("real sync for {dataset_name} failed: {error:?}"));
            assert_eq!(first.receipt.version.schema.major, 1);
            assert_eq!(first.receipt.version.fingerprint.len(), 64);
            assert!(first.receipt.version.created_at.micros() > 0);
            let lineage = env.archive.lineage(&first.receipt.version).unwrap();
            assert_eq!(lineage.steps.len(), 1);
            assert_eq!(lineage.steps[0].stage, "gateway-append");
            assert_eq!(lineage.steps[0].output, first.receipt.version);

            // cr-064: mixed table — each fixture symbol sees its own 3 bars.
            let mut per_symbol_rows = Vec::new();
            for probe in ["000001.SZ", "000002.SZ"] {
                let before = pool
                    .slice(
                        &VisibilityCtx::Prod(ProdCtx),
                        &dataset,
                        crate::storage::sources::stable_instrument_id(probe),
                        window,
                        &fields,
                    )
                    .unwrap_or_else(|error| {
                        panic!("real Pool::slice for {dataset_name}/{probe} failed: {error:?}")
                    });
                assert_eq!(
                    before.rows.len(),
                    3,
                    "{dataset_name}/{probe} must have 3 bars"
                );
                per_symbol_rows.push(before);
            }
            let before = per_symbol_rows.into_iter().next().unwrap();
            assert_eq!(before.version, first.receipt.version);
            for (_, missing) in &before.missing {
                assert!(
                    missing.iter().all(Option::is_none),
                    "{dataset_name} has unexpected missing canonical values: {missing:?}"
                );
            }
            let values = |name: &str| {
                before
                    .columns
                    .iter()
                    .find(|(field, _)| field.as_str() == name)
                    .map(|(_, values)| values.clone())
                    .unwrap_or_else(|| panic!("canonical field {name} is missing"))
            };
            let volume = values("volume");
            let amount = values("amount");
            let vwap = values("vwap");
            let factor = values("adj_factor");
            for row in 0..3 {
                assert!(volume[row] > 0.0 && amount[row] > 0.0);
                assert!((vwap[row] - amount[row] / volume[row]).abs() < 1e-10);
            }
            if expect_factor_change {
                assert!(
                    factor[2] > factor[0],
                    "000001.SZ ex-right window must contain the vendor factor change: {factor:?}"
                );
            }

            let second = env
                .feed
                .sync(
                    &pool,
                    &source,
                    &dataset,
                    SyncMode::FullBaseline,
                    Some(window),
                )
                .unwrap_or_else(|error| {
                    panic!("idempotent real re-sync for {dataset_name} failed: {error:?}")
                });
            assert_eq!(
                second.receipt.version.fingerprint, first.receipt.version.fingerprint,
                "same real content must keep the same fingerprint"
            );
            let after = pool
                .slice(
                    &VisibilityCtx::Prod(ProdCtx),
                    &dataset,
                    crate::storage::sources::stable_instrument_id("000001.SZ"),
                    window,
                    &fields,
                )
                .unwrap();
            assert_eq!(after.rows, before.rows);
            assert_eq!(after.columns, before.columns);
            assert_eq!(after.missing, before.missing);
        }
    }
}
