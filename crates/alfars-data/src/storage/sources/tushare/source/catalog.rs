//! `TushareProduct`, `TushareHiveSource` configuration/validation, and Arrow column decoders (L1).

use std::collections::{BTreeSet, HashSet};
use std::path::PathBuf;

use alfars_core::time::{Date, Timestamp};
use arrow::array::{
    Array, Float32Array, Float64Array, Int32Array, Int64Array, LargeStringArray, StringArray,
    UInt32Array, UInt64Array,
};
use arrow::datatypes::DataType;
use arrow::record_batch::RecordBatch;
use chrono::NaiveDateTime;

use super::super::hive::{full_product, read_parquet, validate_date_component};
use super::super::state::{FetchState, get_str};
use crate::{DataError, FieldName, SourceId, SourceSchemaMap, TypedValue};

pub(super) const PREREQUISITES: [&str; 4] = ["stock_basic", "trade_cal", "daily", "adj_factor"];
pub(super) const FUND_PREREQUISITES: [&str; 4] =
    ["fund_basic", "trade_cal", "fund_daily", "fund_adj"];
pub(super) const CALENDAR_PREREQUISITES: [&str; 1] = ["trade_cal"];
pub(super) const CB_PREREQUISITES: [&str; 2] = ["trade_cal", "cb_daily"];
pub(super) const INDEX_PREREQUISITES: [&str; 2] = ["trade_cal", "index_daily"];
pub(super) const FUTURES_PREREQUISITES: [&str; 2] = ["trade_cal", "fut_daily"];
pub(super) const OPTION_PREREQUISITES: [&str; 2] = ["trade_cal", "opt_daily"];
pub(super) const MACRO_PREREQUISITES: [&str; 2] = ["trade_cal", "shibor"];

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
pub(super) const PHYSICAL_COLUMNS: [&str; 10] = [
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
pub(super) const DAILY_BASIC_COLUMNS: [&str; 15] = [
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
pub(super) fn is_bse_symbol(symbol: &str) -> bool {
    symbol.ends_with(".BJ")
}

/// Read-only physical view of daily bars and optional daily indicators.
///
/// `root` is the fetcher's configured `save_dir`, not its `hive/` child.
/// The source requires an explicit instrument supply scope so a full sync
/// cannot accidentally materialize the whole A-share history in memory.
pub struct TushareHiveSource {
    pub(super) id: SourceId,
    pub(super) root: PathBuf,
    pub(super) product: TushareProduct,
    pub(super) symbols: BTreeSet<String>,
    pub(super) schema_map: SourceSchemaMap,
    pub(super) derived_fields: Vec<FieldName>,
    pub(super) factor_history: bool,
    pub(super) code_change_catalog: Option<std::sync::Arc<crate::CodeChangeCatalog>>,
    pub(super) security_code_history: Option<
        std::sync::Arc<
            crate::storage::sources::tushare::security_code_history::SecurityCodeHistory,
        >,
    >,
    pub(super) security_code_history_as_of: Option<Timestamp>,
}

/// Lightweight per-date sample emitted only for symbols participating in a
/// configured `CodeChangeCatalog`, used after date assembly to enforce the
/// CR-203 `adj_factor` cross-code scale continuity guard.
pub(super) struct AdjTransitionSample {
    pub(super) symbol: String,
    pub(super) close: Option<f64>,
    pub(super) pre_close: Option<f64>,
    pub(super) adj_factor: Option<f64>,
    pub(super) adj_was_fallback: bool,
}

/// Immutable observation guard for a bounded corpus read.  Each partition is
/// still decoded by `TushareHiveSource`; the guard merely keeps the source
/// observation and accepted date order fixed across calls so a writer can
/// drain one trading day at a time.
pub struct TushareBoundedRead {
    pub(super) dates: Vec<String>,
    pub(super) observation_snapshot: Vec<(&'static str, String)>,
    pub(super) received_at: Timestamp,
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

    pub(super) fn numeric_symbol_is_selected(&self, symbol: &str) -> bool {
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

    pub(super) fn fallback_canonical_for(&self, symbol: &str, date_ymd: i64) -> Option<&str> {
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

    pub(super) fn hive_dir(&self) -> PathBuf {
        self.root.join("hive")
    }

    pub(super) fn state_path(&self) -> PathBuf {
        self.root.join("_fetch_state.json")
    }

    pub(super) fn source_error(&self, reason: impl Into<String>) -> DataError {
        DataError::Transport {
            source: self.id,
            reason: reason.into(),
        }
    }

    pub(super) fn load_state(&self) -> Result<FetchState, DataError> {
        FetchState::load(&self.state_path()).map_err(|error| {
            self.source_error(format!(
                "Tushare fetch state {} is unavailable: {error:#}",
                self.state_path().display()
            ))
        })
    }

    pub(super) fn observed_at(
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

    pub(super) fn validate_schema_map(&self) -> Result<(), DataError> {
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

    pub(super) fn needs_daily_basic(&self) -> bool {
        self.product == TushareProduct::Stock
            && self
                .schema_map
                .entries
                .iter()
                .any(|entry| DAILY_BASIC_COLUMNS.contains(&entry.source_column.as_str()))
    }

    pub(super) fn prerequisites(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.product
            .base_prerequisites()
            .iter()
            .copied()
            .chain(self.needs_daily_basic().then_some("daily_basic"))
    }

    pub(super) fn validate_products(&self) -> Result<FetchState, DataError> {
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

    pub(super) fn received_at(&self, state: &FetchState) -> Result<Timestamp, DataError> {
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

    pub(super) fn verify_observation_snapshot(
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

    pub(super) fn requested_columns(&self) -> HashSet<&str> {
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

    pub(super) fn projected_vendor_columns<'a>(
        &'a self,
        projected: Option<&[String]>,
    ) -> HashSet<&'a str> {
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
}

pub(super) fn parse_observed_at(value: &str) -> Result<Timestamp, String> {
    let parsed = NaiveDateTime::parse_from_str(value, "%Y%m%dT%H%M%S%fZ")
        .map_err(|error| error.to_string())?;
    let micros = parsed.and_utc().timestamp_micros();
    if micros < 0 {
        return Err("observation precedes Unix epoch".to_string());
    }
    Ok(Timestamp::from_micros(micros as u64))
}

pub(super) fn parse_yyyymmdd(value: &str) -> Result<Date, String> {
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

pub(super) fn column<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a dyn Array, String> {
    batch
        .column_by_name(name)
        .map(|array| array.as_ref())
        .ok_or_else(|| format!("column {name:?} is missing"))
}

pub(super) fn required_text(batch: &RecordBatch, name: &str, row: usize) -> Result<String, String> {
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

pub(super) fn verify_partition_date(
    batch: &RecordBatch,
    row: usize,
    partition: &str,
) -> Result<(), String> {
    if batch.column_by_name("trade_date").is_some()
        && required_date_text(batch, "trade_date", row)? != partition
    {
        return Err(format!(
            "row {row} trade_date differs from partition {partition}"
        ));
    }
    Ok(())
}

pub(super) fn required_number(batch: &RecordBatch, name: &str, row: usize) -> Result<f64, String> {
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

pub(super) fn optional_number(
    batch: &RecordBatch,
    name: &str,
    row: usize,
) -> Result<Option<f64>, String> {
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

pub(super) fn push_text(
    values: &mut Vec<(FieldName, TypedValue)>,
    requested: &HashSet<&str>,
    name: &str,
    value: &str,
) {
    if requested.contains(name) {
        values.push((FieldName::new(name), TypedValue::Text(value.to_string())));
    }
}

pub(super) fn push_integer(
    values: &mut Vec<(FieldName, TypedValue)>,
    requested: &HashSet<&str>,
    name: &str,
    value: i64,
) {
    if requested.contains(name) {
        values.push((FieldName::new(name), TypedValue::Integer(value)));
    }
}

pub(super) fn push_number(
    values: &mut Vec<(FieldName, TypedValue)>,
    requested: &HashSet<&str>,
    name: &str,
    value: f64,
) {
    if requested.contains(name) {
        values.push((FieldName::new(name), TypedValue::Number(value)));
    }
}
