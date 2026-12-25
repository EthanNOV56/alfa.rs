//! Pure declarative `DataSpec` AST, source, calendar-session, and join data structures (L1).
//!
//! Depth-0 leaf inside `panel::dataspec` (imports only `storage::sources::clickhouse::spec`,
//! zero imports from `dsl_parse` or `dsl`), breaking the intra-`dataspec` SCC cycle.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::record_batch::RecordBatch;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::storage::sources::clickhouse::spec::{ClickHouseTableSpec, validate_ch_ident};
use crate::{DataError, Sha256Hasher};
use alfars_core::time::{Date, SessionWindow, Timestamp};

/// Expand leading `~` and canonicalize `path` when it exists on disk (falling back to
/// lexical absolute normalization so `to_json()` never fails on symbolic/future paths).
pub fn normalize_path(path: &Path) -> PathBuf {
    let expanded = if let Some(s) = path.to_str() {
        if let Some(rest) = s.strip_prefix("~/")
            && let Ok(home) = std::env::var("HOME")
        {
            PathBuf::from(home).join(rest)
        } else if s == "~"
            && let Ok(home) = std::env::var("HOME")
        {
            PathBuf::from(home)
        } else {
            path.to_path_buf()
        }
    } else {
        path.to_path_buf()
    };

    if let Ok(canon) = std::fs::canonicalize(&expanded) {
        return canon;
    }
    if expanded.is_absolute() {
        expanded
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(expanded)
    } else {
        expanded
    }
}

/// Format a path using POSIX forward slashes (matching `Path.as_posix()`).
pub fn path_to_posix(path: &Path) -> String {
    normalize_path(path).to_string_lossy().replace('\\', "/")
}

/// Compute lowercase hex SHA-256 truncated to `hex_len` characters.
pub fn sha256_hex_prefix(bytes: &[u8], hex_len: usize) -> String {
    let mut out = Sha256Hasher::digest_hex(bytes);
    out.truncate(hex_len);
    out
}

/// Normalize `(fields, aliases)` matching `_norm_fields_spec`:
/// - `fields` may be a list of physical column names or `(physical, alias)` pairs;
/// - `aliases` overrides or extends the physical->alias map.
pub fn normalize_fields_spec(
    fields: Option<&[String]>,
    field_map: Option<&[(String, String)]>,
    aliases: &BTreeMap<String, String>,
) -> (Option<Vec<String>>, BTreeMap<String, String>) {
    let mut alias_map = BTreeMap::new();
    let phys = if let Some(pairs) = field_map {
        let mut cols = Vec::with_capacity(pairs.len());
        for (k, v) in pairs {
            cols.push(k.clone());
            alias_map.insert(k.clone(), v.clone());
        }
        Some(cols)
    } else {
        fields.map(|fs| fs.to_vec())
    };
    for (k, v) in aliases {
        alias_map.insert(k.clone(), v.clone());
    }
    (phys, alias_map)
}

// ---------------------------------------------------------------------------
// UniverseSpec
// ---------------------------------------------------------------------------

/// Declarative, JSON-serializable cascading PIT universe specification (AF-034).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UniverseSpec {
    pub name: String,
    pub expr: String,
    #[serde(default)]
    pub parent: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
}

impl UniverseSpec {
    pub fn try_new(
        name: impl Into<String>,
        expr: impl Into<String>,
        parent: Option<String>,
        description: Option<String>,
    ) -> Result<Self, DataError> {
        let name = name.into();
        let expr = expr.into();
        let parent = parent.and_then(|p| {
            let trimmed = p.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        });
        let spec = Self {
            name,
            expr,
            parent,
            description,
        };
        spec.validate()?;
        Ok(spec)
    }

    pub fn validate(&self) -> Result<(), DataError> {
        if self.name.trim().is_empty() {
            return Err(DataError::Contract {
                detail: "UniverseSpec.name must be a non-empty string".into(),
            });
        }
        if self.expr.trim().is_empty() {
            return Err(DataError::Contract {
                detail: "UniverseSpec.expr must be a non-empty string".into(),
            });
        }
        Ok(())
    }

    pub fn to_json_value(&self) -> Value {
        let mut m = Map::new();
        m.insert(
            "description".into(),
            match &self.description {
                Some(d) => Value::String(d.clone()),
                None => Value::Null,
            },
        );
        m.insert("expr".into(), Value::String(self.expr.clone()));
        m.insert("name".into(), Value::String(self.name.clone()));
        m.insert(
            "parent".into(),
            match &self.parent {
                Some(p) => Value::String(p.clone()),
                None => Value::Null,
            },
        );
        Value::Object(m)
    }

    pub fn to_json(&self, pretty: bool) -> Result<String, DataError> {
        let v = self.to_json_value();
        let res = if pretty {
            serde_json::to_string_pretty(&v)
        } else {
            serde_json::to_string(&v)
        };
        res.map_err(|e| DataError::Internal {
            reason: format!("failed to serialize UniverseSpec: {e}"),
        })
    }

    pub fn from_json(payload: &str) -> Result<Self, DataError> {
        let parsed: Self = serde_json::from_str(payload).map_err(|e| DataError::Contract {
            detail: format!("failed to parse UniverseSpec JSON: {e}"),
        })?;
        Self::try_new(parsed.name, parsed.expr, parsed.parent, parsed.description)
    }

    /// Deterministic 16-hex-char SHA-256 fingerprint over canonical sorted JSON.
    pub fn fingerprint(&self) -> String {
        let raw = serde_json::to_string(&self.to_json_value()).unwrap_or_default();
        sha256_hex_prefix(raw.as_bytes(), 16)
    }
}

/// Backing data source: a Parquet file / Hive directory / glob path, an explicit file list,
/// an in-memory Arrow `RecordBatch`, or a declarative read-only ClickHouse table (AF-147).
#[derive(Debug, Clone)]
#[allow(
    clippy::large_enum_variant,
    reason = "cold metadata enum (<20 instances per DataSpec); preserves flat SourceRef::ClickHouse ergonomics"
)]
pub enum SourceRef {
    Path(PathBuf),
    Files(Vec<PathBuf>),
    Batch(Arc<RecordBatch>),
    ClickHouse(ClickHouseTableSpec),
}

impl SourceRef {
    pub fn as_path(&self) -> Option<&Path> {
        match self {
            Self::Path(p) => Some(p.as_path()),
            Self::Files(_) | Self::Batch(_) | Self::ClickHouse(_) => None,
        }
    }

    pub fn as_files(&self) -> Option<&[PathBuf]> {
        match self {
            Self::Files(fs) => Some(fs.as_slice()),
            Self::Path(_) | Self::Batch(_) | Self::ClickHouse(_) => None,
        }
    }

    pub fn as_batch(&self) -> Option<&Arc<RecordBatch>> {
        match self {
            Self::Batch(b) => Some(b),
            Self::Path(_) | Self::Files(_) | Self::ClickHouse(_) => None,
        }
    }

    pub fn as_clickhouse(&self) -> Option<&ClickHouseTableSpec> {
        match self {
            Self::ClickHouse(spec) => Some(spec),
            Self::Path(_) | Self::Files(_) | Self::Batch(_) => None,
        }
    }

    pub fn is_file_backed(&self) -> bool {
        matches!(self, Self::Path(_) | Self::Files(_))
    }

    pub fn to_json_repr(&self) -> Value {
        match self {
            Self::Path(p) => Value::String(path_to_posix(p)),
            Self::Files(fs) => {
                Value::Array(fs.iter().map(|p| Value::String(path_to_posix(p))).collect())
            }
            Self::Batch(_) => Value::String("<in-memory>".into()),
            Self::ClickHouse(spec) => spec.to_json_value(),
        }
    }
}

impl From<ClickHouseTableSpec> for SourceRef {
    fn from(spec: ClickHouseTableSpec) -> Self {
        Self::ClickHouse(spec)
    }
}

impl From<PathBuf> for SourceRef {
    fn from(p: PathBuf) -> Self {
        Self::Path(p)
    }
}

impl From<&Path> for SourceRef {
    fn from(p: &Path) -> Self {
        Self::Path(p.to_path_buf())
    }
}

impl From<&PathBuf> for SourceRef {
    fn from(p: &PathBuf) -> Self {
        Self::Path(p.clone())
    }
}

impl From<String> for SourceRef {
    fn from(s: String) -> Self {
        Self::Path(PathBuf::from(s))
    }
}

impl From<&str> for SourceRef {
    fn from(s: &str) -> Self {
        Self::Path(PathBuf::from(s))
    }
}

impl From<Vec<PathBuf>> for SourceRef {
    fn from(files: Vec<PathBuf>) -> Self {
        Self::Files(files)
    }
}

impl From<Vec<String>> for SourceRef {
    fn from(files: Vec<String>) -> Self {
        Self::Files(files.into_iter().map(PathBuf::from).collect())
    }
}

impl From<Arc<RecordBatch>> for SourceRef {
    fn from(b: Arc<RecordBatch>) -> Self {
        Self::Batch(b)
    }
}

impl From<RecordBatch> for SourceRef {
    fn from(b: RecordBatch) -> Self {
        Self::Batch(Arc::new(b))
    }
}

/// Parse strict `"HH:MM:SS"` (24-hour clock) into seconds since midnight (`0..86400`).
pub fn parse_hms_strict(raw: &str) -> Option<i32> {
    let mut parts = raw.trim().split(':');
    let hh = parts.next()?;
    let mm = parts.next()?;
    let ss = parts.next()?;
    if parts.next().is_some() || hh.len() != 2 || mm.len() != 2 || ss.len() != 2 {
        return None;
    }
    let h = hh.parse::<i32>().ok()?;
    let m = mm.parse::<i32>().ok()?;
    let s = ss.parse::<i32>().ok()?;
    if (0..=23).contains(&h) && (0..=59).contains(&m) && (0..=59).contains(&s) {
        Some(h * 3600 + m * 60 + s)
    } else {
        None
    }
}

/// Exchange intraday session clock controlling lunch-break resets and cross-midnight
/// `trading_day` night-session rollover (`AF-084`, `AF-085`, `AF-090`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SessionClock {
    /// CN equity sessions: AM `09:30:00..=11:30:00`, PM `13:00:00..=15:00:00` (no night rollover).
    CnEquity,
    /// CN futures sessions: night rollover `>= 20:00:00` belongs to next trading day (`T+1`),
    /// with distinct night (`20:00..24:00`, `00:00..02:30`), day AM (`09:00..11:30`), and
    /// day PM (`13:30..15:00`) session boundaries.
    CnFutures,
    /// Continuous 24x7 UTC clock (`00:00:00..=23:59:59`, no night rollover).
    Utc24x7,
    /// Custom session windows `(start_sec, end_sec)` with optional night rollover threshold.
    Custom {
        sessions: Vec<(i32, i32)>,
        night_rollover_sec: Option<i32>,
    },
}

impl SessionClock {
    pub fn parse_name(name: &str) -> Result<Self, DataError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "cn_equity" => Ok(Self::CnEquity),
            "cn_futures" => Ok(Self::CnFutures),
            "utc_24x7" => Ok(Self::Utc24x7),
            other => Err(DataError::Contract {
                detail: format!(
                    "unsupported SessionClock {other:?} (expected 'cn_equity', 'cn_futures', or 'utc_24x7')"
                ),
            }),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::CnEquity => "cn_equity",
            Self::CnFutures => "cn_futures",
            Self::Utc24x7 => "utc_24x7",
            Self::Custom { .. } => "custom",
        }
    }

    /// Threshold in seconds-since-midnight at or above which bars belong to the next trading day.
    pub fn night_rollover_sec(&self) -> Option<i32> {
        match self {
            Self::CnEquity | Self::Utc24x7 => None,
            Self::CnFutures => Some(20 * 3600),
            Self::Custom {
                night_rollover_sec, ..
            } => *night_rollover_sec,
        }
    }

    /// Chronological sort key within a single `trading_day` (night bars precede post-midnight/day bars).
    pub fn intra_day_sort_sec(&self, sec_of_day: i32) -> i32 {
        match self.night_rollover_sec() {
            Some(roll) if sec_of_day >= roll => sec_of_day - 86_400,
            _ => sec_of_day,
        }
    }

    /// Discrete session bucket identifier for `sec_of_day` (used to reset cross-gap microstructure ops).
    pub fn session_id_for_sec(&self, sec_of_day: i32) -> i32 {
        match self {
            Self::CnEquity => {
                if sec_of_day <= 11 * 3600 + 30 * 60 {
                    0
                } else if sec_of_day >= 13 * 3600 {
                    1
                } else {
                    2
                }
            }
            Self::CnFutures => {
                if sec_of_day >= 20 * 3600 || sec_of_day <= 2 * 3600 + 30 * 60 {
                    0
                } else if (9 * 3600..=11 * 3600 + 30 * 60).contains(&sec_of_day) {
                    1
                } else if (13 * 3600 + 30 * 60..=15 * 3600).contains(&sec_of_day) {
                    2
                } else {
                    -1
                }
            }
            Self::Utc24x7 => 0,
            Self::Custom { sessions, .. } => {
                for (idx, &(lo, hi)) in sessions.iter().enumerate() {
                    if sec_of_day >= lo && sec_of_day <= hi {
                        return idx as i32;
                    }
                }
                -1
            }
        }
    }

    pub fn validate(&self) -> Result<(), DataError> {
        if let Self::Custom {
            sessions,
            night_rollover_sec,
        } = self
        {
            if sessions.is_empty() {
                return Err(DataError::Contract {
                    detail: "SessionClock::Custom.sessions must be non-empty".into(),
                });
            }
            for &(lo, hi) in sessions {
                if lo < 0 || hi >= 86_400 || lo > hi {
                    return Err(DataError::Contract {
                        detail: format!(
                            "SessionClock::Custom session ({lo}, {hi}) must satisfy 0 <= lo <= hi < 86400"
                        ),
                    });
                }
            }
            if let Some(r) = night_rollover_sec
                && !(0..86_400).contains(r)
            {
                return Err(DataError::Contract {
                    detail: format!(
                        "SessionClock::Custom.night_rollover_sec must be in 0..86400 (got {r})"
                    ),
                });
            }
        }
        Ok(())
    }

    pub fn to_json_value(&self) -> Value {
        match self {
            Self::CnEquity | Self::CnFutures | Self::Utc24x7 => {
                Value::String(self.as_str().to_string())
            }
            Self::Custom {
                sessions,
                night_rollover_sec,
            } => json!({
                "kind": "custom",
                "night_rollover_sec": night_rollover_sec,
                "sessions": sessions.iter().map(|&(a, b)| vec![a, b]).collect::<Vec<_>>(),
            }),
        }
    }

    /// Resolve the UTC `SessionWindow` (`[open, close]`) for trading civil `date`.
    ///
    /// - `CnEquity`: `09:30..=15:00` CST (`01:30..=07:00` UTC on `date`).
    /// - `CnFutures`: `20:00` CST on `date - 1` (`12:00` UTC on `date - 1`) through
    ///   `15:00` CST (`07:00` UTC) on `date`.
    /// - `Utc24x7`: `00:00:00.000000` through `23:59:59.999999` UTC on `date`.
    /// - `Custom`: earliest session start to latest session end (applying
    ///   `night_rollover_sec` offsets to the prior UTC day).
    pub fn session_window(&self, date: Date) -> Option<SessionWindow> {
        const DAY_US: i64 = 86_400_000_000;
        const SEC_US: i64 = 1_000_000;
        let midnight_us = i64::from(date.days()).checked_mul(DAY_US)?;
        let from_offset = |offset_us: i64| -> Option<Timestamp> {
            let total = midnight_us.checked_add(offset_us)?;
            u64::try_from(total).ok().map(Timestamp::from_micros)
        };
        match self {
            Self::CnEquity => {
                // 09:30 CST = 01:30 UTC (5_400s); 15:00 CST = 07:00 UTC (25_200s)
                let open = from_offset(5_400 * SEC_US)?;
                let close = from_offset(25_200 * SEC_US)?;
                SessionWindow::new(open, close)
            }
            Self::CnFutures => {
                // 20:00 CST on date-1 = 12:00 UTC on date-1 (-12h = -43_200s);
                // 15:00 CST on date = 07:00 UTC on date (+7h = +25_200s)
                let open = from_offset(-43_200 * SEC_US)?;
                let close = from_offset(25_200 * SEC_US)?;
                SessionWindow::new(open, close)
            }
            Self::Utc24x7 => {
                let open = from_offset(0)?;
                let close = from_offset(DAY_US - 1)?;
                SessionWindow::new(open, close)
            }
            Self::Custom { sessions, .. } => {
                if sessions.is_empty() {
                    return None;
                }
                let mut min_open_sec = i32::MAX;
                let mut max_close_sec = i32::MIN;
                for &(lo, hi) in sessions {
                    if lo < 0 || hi >= 86_400 || lo > hi {
                        return None;
                    }
                    let lo_off = self.intra_day_sort_sec(lo);
                    let hi_off = self.intra_day_sort_sec(hi);
                    min_open_sec = min_open_sec.min(lo_off);
                    max_close_sec = max_close_sec.max(hi_off);
                }
                if min_open_sec > max_close_sec {
                    return None;
                }
                let open = from_offset(i64::from(min_open_sec) * SEC_US)?;
                let close = from_offset(i64::from(max_close_sec) * SEC_US)?;
                SessionWindow::new(open, close)
            }
        }
    }
}

/// Declarative Parquet file, Hive directory, glob/file-list, or in-memory Arrow `RecordBatch` table source (AF-032/038/084).
#[derive(Debug, Clone)]
pub struct TableSource {
    pub source: SourceRef,
    pub key: String,
    pub date_col: String,
    pub partition_keys: Option<Vec<String>>,
    pub glob: Option<String>,
    pub frequency: Option<String>,
    pub timestamp_col: Option<String>,
    pub session_clock: Option<SessionClock>,
}

impl TableSource {
    pub fn new(source: impl Into<SourceRef>) -> Self {
        Self {
            source: source.into(),
            key: "ts_code".into(),
            date_col: "trade_date".into(),
            partition_keys: None,
            glob: None,
            frequency: None,
            timestamp_col: None,
            session_clock: None,
        }
    }

    pub fn with_key(mut self, key: impl Into<String>) -> Self {
        self.key = key.into();
        self
    }

    pub fn with_date_col(mut self, date_col: impl Into<String>) -> Self {
        self.date_col = date_col.into();
        self
    }

    pub fn with_partition_keys(mut self, keys: Vec<String>) -> Self {
        self.partition_keys = Some(keys);
        self
    }

    pub fn with_glob(mut self, glob: impl Into<String>) -> Self {
        self.glob = Some(glob.into());
        self
    }

    pub fn with_frequency(mut self, frequency: impl Into<String>) -> Self {
        self.frequency = Some(frequency.into());
        self
    }

    pub fn with_timestamp_col(mut self, timestamp_col: impl Into<String>) -> Self {
        self.timestamp_col = Some(timestamp_col.into());
        self
    }

    pub fn with_session_clock(mut self, session_clock: SessionClock) -> Self {
        self.session_clock = Some(session_clock);
        self
    }

    pub fn validate(&self) -> Result<(), DataError> {
        if let SourceRef::ClickHouse(ref ch) = self.source {
            ch.validate()?;
            if !self.key.trim().is_empty() {
                validate_ch_ident(&self.key, "TableSource.key")?;
            }
            if !self.date_col.trim().is_empty() {
                validate_ch_ident(&self.date_col, "TableSource.date_col")?;
            }
        }
        if let Some(freq) = &self.frequency {
            const VALID_FREQS: &[&str] = &["1d", "1h", "8h", "30m", "15m", "5m", "1m", "tick"];
            if !VALID_FREQS.contains(&freq.as_str()) {
                return Err(DataError::Contract {
                    detail: format!(
                        "TableSource.frequency must be one of {:?} (got {freq:?})",
                        VALID_FREQS
                    ),
                });
            }
        }
        if let Some(ts) = &self.timestamp_col
            && ts.trim().is_empty()
        {
            return Err(DataError::Contract {
                detail: "TableSource.timestamp_col must be non-empty when specified".into(),
            });
        }
        if let Some(clock) = &self.session_clock {
            clock.validate()?;
        }
        Ok(())
    }

    pub fn to_json_value(&self) -> Value {
        let mut m = Map::new();
        m.insert("date_col".into(), Value::String(self.date_col.clone()));
        if let Some(freq) = &self.frequency {
            m.insert("frequency".into(), Value::String(freq.clone()));
        }
        m.insert(
            "glob".into(),
            match &self.glob {
                Some(g) => Value::String(g.clone()),
                None => Value::Null,
            },
        );
        m.insert("key".into(), Value::String(self.key.clone()));
        m.insert(
            "partition_keys".into(),
            match &self.partition_keys {
                Some(ks) => Value::Array(ks.iter().cloned().map(Value::String).collect()),
                None => Value::Null,
            },
        );
        m.insert("path".into(), self.source.to_json_repr());
        if let Some(clock) = &self.session_clock {
            m.insert("session_clock".into(), clock.to_json_value());
        }
        if let Some(ts) = &self.timestamp_col {
            m.insert("timestamp_col".into(), Value::String(ts.clone()));
        }
        Value::Object(m)
    }
}

impl<T: Into<SourceRef>> From<T> for TableSource {
    fn from(v: T) -> Self {
        Self::new(v)
    }
}

/// Exact-key PIT left join onto the primary panel (e.g. `adj_factor`, `daily_basic`).
#[derive(Debug, Clone)]
pub struct TableJoin {
    pub source: TableSource,
    pub on: Vec<String>,
    pub fields: Option<Vec<String>>,
    pub aliases: BTreeMap<String, String>,
    pub filter: Option<String>,
}

/// Static instrument-master left join onto the primary panel (e.g. `basic.parquet`).
#[derive(Debug, Clone)]
pub struct StaticJoin {
    pub source: TableSource,
    pub on: String,
    pub fields: Option<Vec<String>>,
    pub aliases: BTreeMap<String, String>,
    pub filter: Option<String>,
}

/// PIT backward as-of join (`event_date <= trade_date`, or `<` when `strict_after = true`) per instrument key.
#[derive(Debug, Clone)]
pub struct AsofJoin {
    pub source: TableSource,
    pub by: String,
    pub left_on: Option<String>,
    pub right_on: Option<String>,
    pub event_date: String,
    pub fields: Option<Vec<String>>,
    pub aliases: BTreeMap<String, String>,
    pub filter: Option<String>,
    pub freshness_days: Option<i64>,
    pub map_non_trading_to: Option<String>,
    pub order_by: Vec<String>,
    /// Require strictly `trade_date > effective_event_date` (T+1 session visibility).
    pub strict_after: bool,
    /// Non-negative calendar-day offset added to `event_date` before matching (must be `>= 0`).
    pub date_offset_days: i64,
    /// Optional causal vintage/disclosure column: physically pruned to `<= cutoff` and per-date
    /// filtered to `vintage_date <= trade_date`, deduplicating each `(key, event_date)` by latest vintage.
    pub vintage_date: Option<String>,
}

/// PIT irreversible event trigger join (e.g. `is_called` once `ann_date <= trade_date`).
#[derive(Debug, Clone)]
pub struct EventTriggerJoin {
    pub source: TableSource,
    pub by: String,
    pub left_on: Option<String>,
    pub right_on: Option<String>,
    pub event_date: String,
    pub predicate: Option<String>,
    pub alias: String,
    pub mode: String,
    pub filter: Option<String>,
}

/// PIT trailing trading-day event counter (e.g. `susp_20d` over `window_td=20`).
#[derive(Debug, Clone)]
pub struct EventCountJoin {
    pub source: TableSource,
    pub by: String,
    pub left_on: Option<String>,
    pub right_on: Option<String>,
    pub date_col: String,
    pub predicate: Option<String>,
    pub window_td: usize,
    pub alias: String,
    pub filter: Option<String>,
}

/// PIT date-interval membership join (`eff_start <= trade_date <= end_date`), clamping future end dates.
#[derive(Debug, Clone)]
pub struct IntervalJoin {
    pub source: TableSource,
    pub by: String,
    pub left_on: Option<String>,
    pub right_on: Option<String>,
    pub start_date: String,
    pub end_date: String,
    /// Optional causal announcement date column: effective start is `max(start_date, ann_date)`.
    /// Rows with null `ann_date` or `ann_date > cutoff` are conservatively excluded.
    pub ann_date: Option<String>,
    pub predicate: Option<String>,
    pub alias: String,
    pub fields: Option<Vec<String>>,
    pub aliases: BTreeMap<String, String>,
    pub filter: Option<String>,
}

/// Date-only macro PIT backward as-of join (e.g. `china_yield.parquet` on `trade_date`).
#[derive(Debug, Clone)]
pub struct DateAsofJoin {
    pub source: TableSource,
    pub event_date: String,
    pub fields: Option<Vec<String>>,
    pub aliases: BTreeMap<String, String>,
    pub filter: Option<String>,
    pub freshness_days: Option<i64>,
    pub order_by: Vec<String>,
    /// Require strictly `trade_date > effective_event_date` (T+1 session visibility).
    pub strict_after: bool,
    /// Non-negative calendar-day offset added to `event_date` before matching (must be `>= 0`).
    pub date_offset_days: i64,
    /// Optional causal vintage/release column: physically pruned to `<= cutoff` and per-date
    /// filtered to `vintage_date <= trade_date`, deduplicating each `event_date` by latest vintage.
    pub vintage_date: Option<String>,
}

/// Parsed aggregation primitive for [`EventAggJoin`] (AF-053 / AF-076).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EventAggOp {
    Count,
    Sum(String),
    SumSq(String),
    Mean(String),
    Median(String),
    Min(String),
    Max(String),
    First(String),
    Last(String),
    NUnique(String),
    RevisionMean(String),
    RevisionMedian(String),
    RevisionUpRatio(String),
}

/// scheduled-target event-stream aggregation join (AF-053 / AF-076).
#[derive(Debug, Clone)]
pub struct EventAggJoin {
    pub source: TableSource,
    pub by: String,
    pub left_on: Option<String>,
    pub right_on: Option<String>,
    pub event_date: String,
    pub window_days: Option<u32>,
    /// Optional inclusive lagged calendar-day window `(lo, hi)` selecting events in
    /// `[t - hi, t - lo]` (`0 <= lo <= hi`). Mutually exclusive with `window_days`.
    pub window_offset_days: Option<(u32, u32)>,
    pub aggs: BTreeMap<String, String>,
    pub filter: Option<String>,
    pub freshness_days: Option<u32>,
    /// Optional subkey columns within each entity: keeps only the latest row per `(key, dedup_by)`
    /// inside each causal window before applying `aggs` (required for `revision_*` aggs).
    pub dedup_by: Vec<String>,
    /// Optional deterministic tie-break columns after `event_date` (before `orig_row`).
    pub order_by: Vec<String>,
    /// Optional scheduled future/target date column (dual-date causal gate: `event_date <= t`
    /// AND `t + lo <= target_date <= t + hi`). Must be paired with `target_window_days`.
    pub target_date: Option<String>,
    /// Inclusive relative calendar-day bounds `(lo, hi)` around `t` for `target_date` (`lo <= hi`).
    pub target_window_days: Option<(i64, i64)>,
}

/// Deduplication policy for `(key, period_end)` filings in [`FundamentalAsofJoinSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum FundamentalDedupMode {
    #[default]
    FirstFiling,
    LatestRestatement,
}

/// differencing, and exact fiscal-quarter lags (AF-075).
#[derive(Debug, Clone)]
pub struct FundamentalAsofJoinSpec {
    pub source: TableSource,
    pub left_key: String,
    pub right_key: String,
    pub ann_date: String,
    pub f_ann_date: Option<String>,
    pub update_flag: Option<String>,
    pub period_end: String,
    pub valid_period_mmdd: Vec<String>,
    pub dedup_mode: FundamentalDedupMode,
    pub enforce_monotonic_period: bool,
    pub map_non_trading_to: Option<String>,
    /// `(source_col, output_prefix)` pairs emitting `<prefix>_q` and `<prefix>_ttm`.
    pub ytd_flow_fields: Vec<(String, String)>,
    /// `(source_col, output_name)` pairs for balance-sheet / point-in-time stock items.
    pub stock_fields: Vec<(String, String)>,
    /// `emitted_col -> [k1, k2, ...]` (each `k >= 1`) emitting `<col>_lag{k}q`.
    pub quarter_lags: BTreeMap<String, Vec<usize>>,
    /// Optional output column emitting integer fiscal quarter index `year * 4 + q` as `f64`.
    pub expose_period_index: Option<String>,
    pub filter: Option<String>,
    pub freshness_days: Option<i64>,
}

/// Type alias matching the `<Name>Join` naming convention of sibling joins.
pub type FundamentalAsofJoin = FundamentalAsofJoinSpec;

/// Single declarative state transition rule for [`EventStateJoinSpec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EventStateTransition {
    pub predicate: String,
    pub state_value: f64,
    pub priority: i32,
}

/// PIT event-driven state machine or subkey-tracked active-position aggregator (AF-076).
#[derive(Debug, Clone)]
pub struct EventStateJoinSpec {
    pub source: TableSource,
    pub left_key: String,
    pub right_key: String,
    pub event_date: String,
    pub transitions: Vec<EventStateTransition>,
    pub alias: String,
    pub initial_state: f64,
    pub ttl_days: Option<i64>,
    pub expiry_date_col: Option<String>,
    pub subkey: Option<String>,
    pub subkey_value_col: Option<String>,
    pub subkey_agg: Option<String>,
    pub filter: Option<String>,
    pub map_non_trading_to: Option<String>,
}

/// Type alias matching the `<Name>Join` naming convention of sibling joins.
pub type EventStateJoin = EventStateJoinSpec;

/// operators and cross-midnight session clock pruning (`AF-084`, `AF-085`, `AF-090`).
#[derive(Debug, Clone)]
pub struct IntradayRollupJoinSpec {
    pub source: TableSource,
    pub left_key: String,
    pub right_key: String,
    pub bar_derived: Vec<(String, String)>,
    pub aggs: Vec<(String, String)>,
    pub bar_cutoff_time: Option<String>,
    pub filter: Option<String>,
    pub session_clock: Option<SessionClock>,
}

/// Type alias matching the `<Name>Join` naming convention of sibling joins.
pub type IntradayRollupJoin = IntradayRollupJoinSpec;

/// Strictly causal futures continuous-contract & term-structure join (`AF-086`, `AF-131`).
#[derive(Debug, Clone)]
pub struct FuturesRollJoinSpec {
    pub source: TableSource,
    pub product_col: String,
    pub contract_col: String,
    pub expiry_col: Option<String>,
    pub rank_by: String,
    pub decision_lag_td: usize,
    pub monotonic_forward: bool,
    pub confirm_days: usize,
    pub slots: Vec<String>,
    pub fields: Vec<String>,
    pub compute_roll_adjusted_ret: bool,
    pub filter: Option<String>,
}

/// Type alias matching the `<Name>Join` naming convention of sibling joins.
pub type FuturesRollJoin = FuturesRollJoinSpec;

/// Strictly single-date option chain to underlying volatility-surface join (`AF-087`).
#[derive(Debug, Clone)]
pub struct OptionSurfaceJoinSpec {
    pub source: TableSource,
    pub underlying_col: String,
    pub contract_col: String,
    pub call_put_col: String,
    pub strike_col: String,
    pub expiry_col: String,
    pub price_col: String,
    pub spot_col: Option<String>,
    pub vol_col: String,
    pub oi_col: String,
    pub multiplier_col: Option<String>,
    pub multiplier_policy: String,
    pub min_dte: i64,
    pub target_tenors_days: Vec<i64>,
    pub metrics: Vec<String>,
    pub rf_field: String,
    pub div_yield_field: Option<String>,
    pub filter: Option<String>,
}

/// Type alias matching the `<Name>Join` naming convention of sibling joins.
pub type OptionSurfaceJoin = OptionSurfaceJoinSpec;

/// Tagged union of all 13 declarative Stage-1 PIT join specifications.
#[derive(Debug, Clone)]
pub enum JoinSpec {
    Table(TableJoin),
    Static(StaticJoin),
    Asof(AsofJoin),
    EventTrigger(EventTriggerJoin),
    EventCount(EventCountJoin),
    Interval(IntervalJoin),
    DateAsof(DateAsofJoin),
    EventAgg(EventAggJoin),
    FundamentalAsof(FundamentalAsofJoinSpec),
    EventState(EventStateJoinSpec),
    IntradayRollup(IntradayRollupJoinSpec),
    FuturesRoll(FuturesRollJoinSpec),
    OptionSurface(OptionSurfaceJoinSpec),
}

impl From<IntradayRollupJoinSpec> for JoinSpec {
    fn from(j: IntradayRollupJoinSpec) -> Self {
        Self::IntradayRollup(j)
    }
}
impl From<FuturesRollJoinSpec> for JoinSpec {
    fn from(j: FuturesRollJoinSpec) -> Self {
        Self::FuturesRoll(j)
    }
}
impl From<OptionSurfaceJoinSpec> for JoinSpec {
    fn from(j: OptionSurfaceJoinSpec) -> Self {
        Self::OptionSurface(j)
    }
}

impl From<TableJoin> for JoinSpec {
    fn from(j: TableJoin) -> Self {
        Self::Table(j)
    }
}
impl From<StaticJoin> for JoinSpec {
    fn from(j: StaticJoin) -> Self {
        Self::Static(j)
    }
}
impl From<AsofJoin> for JoinSpec {
    fn from(j: AsofJoin) -> Self {
        Self::Asof(j)
    }
}
impl From<EventTriggerJoin> for JoinSpec {
    fn from(j: EventTriggerJoin) -> Self {
        Self::EventTrigger(j)
    }
}
impl From<EventCountJoin> for JoinSpec {
    fn from(j: EventCountJoin) -> Self {
        Self::EventCount(j)
    }
}
impl From<IntervalJoin> for JoinSpec {
    fn from(j: IntervalJoin) -> Self {
        Self::Interval(j)
    }
}
impl From<DateAsofJoin> for JoinSpec {
    fn from(j: DateAsofJoin) -> Self {
        Self::DateAsof(j)
    }
}
impl From<EventAggJoin> for JoinSpec {
    fn from(j: EventAggJoin) -> Self {
        Self::EventAgg(j)
    }
}
impl From<FundamentalAsofJoinSpec> for JoinSpec {
    fn from(j: FundamentalAsofJoinSpec) -> Self {
        Self::FundamentalAsof(j)
    }
}
impl From<EventStateJoinSpec> for JoinSpec {
    fn from(j: EventStateJoinSpec) -> Self {
        Self::EventState(j)
    }
}

// ---------------------------------------------------------------------------
// ForeignAsset, SanitizeAdjFactor, DataSpec
// ---------------------------------------------------------------------------

/// Policy for sanitizing missing/non-positive `adj_factor` during Stage-1 assembly (AF-037).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SanitizeAdjFactor {
    #[default]
    FfillOrOne,
    Strict,
}

impl SanitizeAdjFactor {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FfillOrOne => "ffill_or_one",
            Self::Strict => "strict",
        }
    }

    pub fn parse(s: &str) -> Result<Self, DataError> {
        match s {
            "ffill_or_one" => Ok(Self::FfillOrOne),
            "strict" => Ok(Self::Strict),
            other => Err(DataError::Contract {
                detail: format!(
                    "DataSpec.sanitize_adj_factor must be 'ffill_or_one' or 'strict' (got {other:?})"
                ),
            }),
        }
    }
}

/// Cross-asset foreign-key relation evaluated on the source full-history/full-market axis (AF-033/035).
#[derive(Debug, Clone)]
pub struct ForeignAsset {
    pub data: Box<DataSpec>,
    pub foreign_key: String,
    pub target_key: String,
    pub project_fields: Option<Vec<(String, String)>>,
    pub project_universes: Option<Vec<String>>,
    pub lookback_days: Option<usize>,
}

/// Asset-agnostic declarative multi-source PIT panel specification (AF-032/033/034/037).
#[derive(Debug, Clone)]
pub struct DataSpec {
    pub primary: TableSource,
    pub calendar: Option<TableSource>,
    pub joins: Vec<JoinSpec>,
    pub row_filter: Option<String>,
    /// Ordered `(column_name, dsl_expr)` pairs preserving chained dependency order.
    pub derived: Vec<(String, String)>,
    pub foreign_assets: BTreeMap<String, ForeignAsset>,
    pub universes: Vec<UniverseSpec>,
    pub aliases: BTreeMap<String, String>,
    pub rename: BTreeMap<String, String>,
    pub symbols: Option<Vec<String>>,
    pub custom_fields: Option<Vec<String>>,
    pub allow_custom_fields: bool,
    /// Ordered `(column_name, dsl_expr)` pairs evaluated after `ForeignAsset` projection.
    pub post_derived: Vec<(String, String)>,
    pub sanitize_adj_factor: SanitizeAdjFactor,
}
