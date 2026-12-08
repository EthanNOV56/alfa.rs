//! Pure-Rust declarative DataSpec types matching `alfars/dataspec.py` 100% (L1).
//!
//! Includes `UniverseSpec`, `TableSource`, all 7 PIT join specs (`TableJoin`,
//! `StaticJoin`, `AsofJoin`, `EventTriggerJoin`, `EventCountJoin`, `IntervalJoin`,
//! `DateAsofJoin`), `ForeignAsset`, `SanitizeAdjFactor`, and `DataSpec`, along with
//! validation, canonical JSON serialization, and deterministic SHA-256 fingerprinting.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::record_batch::RecordBatch;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::DataError;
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
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(hex_len);
    for byte in digest {
        if out.len() >= hex_len {
            break;
        }
        out.push_str(&format!("{byte:02x}"));
    }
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

// ---------------------------------------------------------------------------
// ClickHouseTableSpec, SourceRef & TableSource
// ---------------------------------------------------------------------------

/// Pure declarative, read-only ClickHouse table source specification (AF-147).
///
/// Zero raw SQL is exposed to callers: table/column/order identifiers and optional row-level
/// `where_clause` predicates are strictly validated before internal SQL construction, and
/// connection URLs / credentials are resolved exclusively from environment variables (never
/// serialized into canonical JSON, fingerprints, or disk cache keys).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClickHouseTableSpec {
    pub table: String,
    #[serde(default)]
    pub columns: Option<Vec<String>>,
    #[serde(default)]
    pub where_clause: Option<String>,
    #[serde(default)]
    pub final_: bool,
    #[serde(default)]
    pub dedup_order_by: Option<String>,
    /// Native date column format: `None` / `"auto"` | `"date"` | `"ymd_int"` | `"ymd_str"` | `"ymd_iso"` | `"datetime"`.
    #[serde(default)]
    pub date_format: Option<String>,
    #[serde(default)]
    pub cache_dir: Option<PathBuf>,
    #[serde(default = "default_ch_url_env")]
    pub url_env: String,
    #[serde(default = "default_ch_user_env")]
    pub user_env: String,
    #[serde(default = "default_ch_password_env")]
    pub password_env: String,
    #[serde(default = "default_ch_database_env")]
    pub database_env: String,
    #[serde(default = "default_ch_timeout_secs")]
    pub timeout_secs: u64,
    #[serde(default)]
    pub max_rows: Option<usize>,
}

fn default_ch_url_env() -> String {
    crate::storage::sources::clickhouse::DEFAULT_CH_URL_ENV.to_string()
}

fn default_ch_user_env() -> String {
    crate::storage::sources::clickhouse::DEFAULT_CH_USER_ENV.to_string()
}

fn default_ch_password_env() -> String {
    crate::storage::sources::clickhouse::DEFAULT_CH_PASSWORD_ENV.to_string()
}

fn default_ch_database_env() -> String {
    crate::storage::sources::clickhouse::DEFAULT_CH_DATABASE_ENV.to_string()
}

fn default_ch_timeout_secs() -> u64 {
    crate::storage::sources::clickhouse::DEFAULT_CH_TIMEOUT_SECS
}

impl ClickHouseTableSpec {
    pub fn new(table: impl Into<String>) -> Self {
        Self {
            table: table.into(),
            columns: None,
            where_clause: None,
            final_: false,
            dedup_order_by: None,
            date_format: None,
            cache_dir: None,
            url_env: default_ch_url_env(),
            user_env: default_ch_user_env(),
            password_env: default_ch_password_env(),
            database_env: default_ch_database_env(),
            timeout_secs: default_ch_timeout_secs(),
            max_rows: None,
        }
    }

    pub fn with_columns(mut self, columns: Vec<String>) -> Self {
        self.columns = Some(columns);
        self
    }

    pub fn with_where_clause(mut self, clause: impl Into<String>) -> Self {
        self.where_clause = Some(clause.into());
        self
    }

    pub fn with_final(mut self, final_: bool) -> Self {
        self.final_ = final_;
        self
    }

    pub fn with_dedup_order_by(mut self, col: impl Into<String>) -> Self {
        self.dedup_order_by = Some(col.into());
        self
    }

    pub fn with_date_format(mut self, fmt: impl Into<String>) -> Self {
        self.date_format = Some(fmt.into());
        self
    }

    pub fn with_cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(dir.into());
        self
    }

    pub fn with_url_env(mut self, env: impl Into<String>) -> Self {
        self.url_env = env.into();
        self
    }

    pub fn with_user_env(mut self, env: impl Into<String>) -> Self {
        self.user_env = env.into();
        self
    }

    pub fn with_password_env(mut self, env: impl Into<String>) -> Self {
        self.password_env = env.into();
        self
    }

    pub fn with_database_env(mut self, env: impl Into<String>) -> Self {
        self.database_env = env.into();
        self
    }

    pub fn with_timeout_secs(mut self, secs: u64) -> Self {
        self.timeout_secs = secs;
        self
    }

    pub fn with_max_rows(mut self, max_rows: usize) -> Self {
        self.max_rows = Some(max_rows);
        self
    }

    pub fn validate(&self) -> Result<(), DataError> {
        crate::storage::sources::clickhouse::validate_ch_table_ident(&self.table)?;
        if let Some(ref cols) = self.columns {
            if cols.is_empty() {
                return Err(DataError::Contract {
                    detail: "ClickHouseTableSpec.columns must be non-empty when specified".into(),
                });
            }
            for col in cols {
                crate::storage::sources::clickhouse::validate_ch_ident(col, "column")?;
            }
        }
        if let Some(ref clause) = self.where_clause {
            crate::storage::sources::clickhouse::validate_ch_where_clause(clause)?;
        }
        if let Some(ref ord) = self.dedup_order_by {
            crate::storage::sources::clickhouse::validate_ch_ident(ord, "dedup_order_by")?;
        }
        let _ = crate::storage::sources::clickhouse::ClickHouseDateFormat::parse_opt(
            self.date_format.as_deref(),
        )?;
        if self.url_env.trim().is_empty() {
            return Err(DataError::Contract {
                detail: "ClickHouseTableSpec.url_env must be non-empty".into(),
            });
        }
        if self.timeout_secs == 0 {
            return Err(DataError::Contract {
                detail: "ClickHouseTableSpec.timeout_secs must be >= 1".into(),
            });
        }
        if let Some(mr) = self.max_rows
            && mr == 0
        {
            return Err(DataError::Contract {
                detail: "ClickHouseTableSpec.max_rows must be >= 1 when specified".into(),
            });
        }
        Ok(())
    }

    /// Canonical credential-free JSON representation (excludes URL/host/env/cache_dir/timeout).
    pub fn to_json_value(&self) -> Value {
        json!({
            "columns": self.columns,
            "date_format": self.date_format,
            "dedup_order_by": self.dedup_order_by,
            "final": self.final_,
            "kind": "clickhouse",
            "max_rows": self.max_rows,
            "table": self.table,
            "where_clause": self.where_clause,
        })
    }
}

/// Backing data source: a Parquet file / Hive directory / glob path, an explicit file list,
/// an in-memory Arrow `RecordBatch`, or a declarative read-only ClickHouse table (AF-147).
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)] // Cold metadata enum (<20 instances per DataSpec); keeps flat SourceRef::ClickHouse(ClickHouseTableSpec) ergonomics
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
                crate::storage::sources::clickhouse::validate_ch_ident(
                    &self.key,
                    "TableSource.key",
                )?;
            }
            if !self.date_col.trim().is_empty() {
                crate::storage::sources::clickhouse::validate_ch_ident(
                    &self.date_col,
                    "TableSource.date_col",
                )?;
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

// ---------------------------------------------------------------------------
// 7 Declarative PIT Join Specs
// ---------------------------------------------------------------------------

/// Exact-key PIT left join onto the primary panel (e.g. `adj_factor`, `daily_basic`).
#[derive(Debug, Clone)]
pub struct TableJoin {
    pub source: TableSource,
    pub on: Vec<String>,
    pub fields: Option<Vec<String>>,
    pub aliases: BTreeMap<String, String>,
    pub filter: Option<String>,
}

impl TableJoin {
    pub fn new(source: impl Into<TableSource>) -> Self {
        Self {
            source: source.into(),
            on: vec!["ts_code".into(), "trade_date".into()],
            fields: None,
            aliases: BTreeMap::new(),
            filter: None,
        }
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "aliases": self.aliases,
            "fields": self.fields,
            "filter": self.filter,
            "kind": "table_join",
            "on": self.on,
            "source": self.source.to_json_value(),
        })
    }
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

impl StaticJoin {
    pub fn new(source: impl Into<TableSource>) -> Self {
        Self {
            source: source.into(),
            on: "ts_code".into(),
            fields: None,
            aliases: BTreeMap::new(),
            filter: None,
        }
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "aliases": self.aliases,
            "fields": self.fields,
            "filter": self.filter,
            "kind": "static_join",
            "on": self.on,
            "source": self.source.to_json_value(),
        })
    }
}

fn resolve_effective_keys<'a>(
    by: &'a str,
    left_on: Option<&'a str>,
    right_on: Option<&'a str>,
    primary_key: &'a str,
) -> (&'a str, &'a str) {
    let left = left_on.unwrap_or(if by.is_empty() { primary_key } else { by });
    let right = right_on.unwrap_or(by);
    (left, right)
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

impl AsofJoin {
    pub fn new(source: impl Into<TableSource>) -> Self {
        Self {
            source: source.into(),
            by: "ts_code".into(),
            left_on: None,
            right_on: None,
            event_date: "ann_date".into(),
            fields: None,
            aliases: BTreeMap::new(),
            filter: None,
            freshness_days: None,
            map_non_trading_to: None,
            order_by: Vec::new(),
            strict_after: false,
            date_offset_days: 0,
            vintage_date: None,
        }
    }

    pub fn effective_keys<'a>(&'a self, primary_key: &'a str) -> (&'a str, &'a str) {
        resolve_effective_keys(
            &self.by,
            self.left_on.as_deref(),
            self.right_on.as_deref(),
            primary_key,
        )
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "aliases": self.aliases,
            "by": self.by,
            "date_offset_days": self.date_offset_days,
            "event_date": self.event_date,
            "fields": self.fields,
            "filter": self.filter,
            "freshness_days": self.freshness_days,
            "kind": "asof_join",
            "left_on": self.left_on,
            "map_non_trading_to": self.map_non_trading_to,
            "order_by": self.order_by,
            "right_on": self.right_on,
            "source": self.source.to_json_value(),
            "strict_after": self.strict_after,
            "vintage_date": self.vintage_date,
        })
    }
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

impl EventTriggerJoin {
    pub fn new(source: impl Into<TableSource>) -> Self {
        Self {
            source: source.into(),
            by: "ts_code".into(),
            left_on: None,
            right_on: None,
            event_date: "ann_date".into(),
            predicate: None,
            alias: "triggered".into(),
            mode: "ever_triggered".into(),
            filter: None,
        }
    }

    pub fn effective_keys<'a>(&'a self, primary_key: &'a str) -> (&'a str, &'a str) {
        resolve_effective_keys(
            &self.by,
            self.left_on.as_deref(),
            self.right_on.as_deref(),
            primary_key,
        )
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "alias": self.alias,
            "by": self.by,
            "event_date": self.event_date,
            "filter": self.filter,
            "kind": "event_trigger_join",
            "left_on": self.left_on,
            "mode": self.mode,
            "predicate": self.predicate,
            "right_on": self.right_on,
            "source": self.source.to_json_value(),
        })
    }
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

impl EventCountJoin {
    pub fn new(source: impl Into<TableSource>) -> Self {
        Self {
            source: source.into(),
            by: "ts_code".into(),
            left_on: None,
            right_on: None,
            date_col: "trade_date".into(),
            predicate: None,
            window_td: 20,
            alias: "event_count".into(),
            filter: None,
        }
    }

    pub fn effective_keys<'a>(&'a self, primary_key: &'a str) -> (&'a str, &'a str) {
        resolve_effective_keys(
            &self.by,
            self.left_on.as_deref(),
            self.right_on.as_deref(),
            primary_key,
        )
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "alias": self.alias,
            "by": self.by,
            "date_col": self.date_col,
            "filter": self.filter,
            "kind": "event_count_join",
            "left_on": self.left_on,
            "predicate": self.predicate,
            "right_on": self.right_on,
            "source": self.source.to_json_value(),
            "window_td": self.window_td,
        })
    }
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

impl IntervalJoin {
    pub fn new(source: impl Into<TableSource>) -> Self {
        Self {
            source: source.into(),
            by: "ts_code".into(),
            left_on: None,
            right_on: None,
            start_date: "start_date".into(),
            end_date: "end_date".into(),
            ann_date: None,
            predicate: None,
            alias: "in_interval".into(),
            fields: None,
            aliases: BTreeMap::new(),
            filter: None,
        }
    }

    pub fn effective_keys<'a>(&'a self, primary_key: &'a str) -> (&'a str, &'a str) {
        resolve_effective_keys(
            &self.by,
            self.left_on.as_deref(),
            self.right_on.as_deref(),
            primary_key,
        )
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "alias": self.alias,
            "aliases": self.aliases,
            "ann_date": self.ann_date,
            "by": self.by,
            "end_date": self.end_date,
            "fields": self.fields,
            "filter": self.filter,
            "kind": "interval_join",
            "left_on": self.left_on,
            "predicate": self.predicate,
            "right_on": self.right_on,
            "source": self.source.to_json_value(),
            "start_date": self.start_date,
        })
    }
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

impl DateAsofJoin {
    pub fn new(source: impl Into<TableSource>) -> Self {
        Self {
            source: source.into(),
            event_date: "trade_date".into(),
            fields: None,
            aliases: BTreeMap::new(),
            filter: None,
            freshness_days: None,
            order_by: Vec::new(),
            strict_after: false,
            date_offset_days: 0,
            vintage_date: None,
        }
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "aliases": self.aliases,
            "date_offset_days": self.date_offset_days,
            "event_date": self.event_date,
            "fields": self.fields,
            "filter": self.filter,
            "freshness_days": self.freshness_days,
            "kind": "date_asof_join",
            "order_by": self.order_by,
            "source": self.source.to_json_value(),
            "strict_after": self.strict_after,
            "vintage_date": self.vintage_date,
        })
    }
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

impl EventAggOp {
    /// Referenced right-table column name, if any (`None` for `count()`).
    pub fn column(&self) -> Option<&str> {
        match self {
            Self::Count => None,
            Self::Sum(c)
            | Self::SumSq(c)
            | Self::Mean(c)
            | Self::Median(c)
            | Self::Min(c)
            | Self::Max(c)
            | Self::First(c)
            | Self::Last(c)
            | Self::NUnique(c)
            | Self::RevisionMean(c)
            | Self::RevisionMedian(c)
            | Self::RevisionUpRatio(c) => Some(c.as_str()),
        }
    }

    /// True if this aggregator computes sequential same-subkey revisions (requires non-empty `dedup_by`).
    pub fn is_revision(&self) -> bool {
        matches!(
            self,
            Self::RevisionMean(_) | Self::RevisionMedian(_) | Self::RevisionUpRatio(_)
        )
    }
}

/// Parse an [`EventAggJoin`] aggregation expression such as `"count()"`, `"mean(eps)"`,
/// `"sum_sq(val)"`, `"median(val)"`, `"min(val)"`, `"max(val)"`, `"first(dt)"`, `"last(dt)"`,
/// `"n_unique(broker)"`, `"revision_mean(eps)"`, `"revision_median(eps)"`, or `"revision_up_ratio(eps)"`.
pub fn parse_event_agg_expr(raw: &str) -> Result<EventAggOp, DataError> {
    let trimmed = raw.trim();
    let Some(open) = trimmed.find('(') else {
        return Err(DataError::Contract {
            detail: format!(
                "invalid EventAggJoin agg expression {raw:?}: expected 'op(col)' or 'count()'"
            ),
        });
    };
    if !trimmed.ends_with(')') {
        return Err(DataError::Contract {
            detail: format!("invalid EventAggJoin agg expression {raw:?}: missing closing ')'"),
        });
    }
    let op_name = trimmed[..open].trim();
    let arg = trimmed[open + 1..trimmed.len() - 1].trim();
    if op_name == "count" {
        if !arg.is_empty() {
            return Err(DataError::Contract {
                detail: format!(
                    "invalid EventAggJoin agg expression {raw:?}: count() takes no arguments"
                ),
            });
        }
        return Ok(EventAggOp::Count);
    }
    if arg.is_empty() || arg.contains(['(', ')', ',']) {
        return Err(DataError::Contract {
            detail: format!(
                "invalid EventAggJoin agg expression {raw:?}: {op_name}() requires a single column name"
            ),
        });
    }
    let col = arg.to_string();
    match op_name {
        "sum" => Ok(EventAggOp::Sum(col)),
        "sum_sq" => Ok(EventAggOp::SumSq(col)),
        "mean" => Ok(EventAggOp::Mean(col)),
        "median" => Ok(EventAggOp::Median(col)),
        "min" => Ok(EventAggOp::Min(col)),
        "max" => Ok(EventAggOp::Max(col)),
        "first" => Ok(EventAggOp::First(col)),
        "last" => Ok(EventAggOp::Last(col)),
        "n_unique" => Ok(EventAggOp::NUnique(col)),
        "revision_mean" => Ok(EventAggOp::RevisionMean(col)),
        "revision_median" => Ok(EventAggOp::RevisionMedian(col)),
        "revision_up_ratio" => Ok(EventAggOp::RevisionUpRatio(col)),
        other => Err(DataError::Contract {
            detail: format!(
                "unsupported EventAggJoin aggregation primitive {other:?} in {raw:?} \
                 (supported: count, sum, sum_sq, mean, median, min, max, first, last, n_unique, \
                  revision_mean, revision_median, revision_up_ratio)"
            ),
        }),
    }
}

/// PIT rolling-window (`[t - window_days, t]`), cumulative (`(-inf, t]`), or dual-date
/// scheduled-target event-stream aggregation join (AF-053 / AF-076).
#[derive(Debug, Clone)]
pub struct EventAggJoin {
    pub source: TableSource,
    pub by: String,
    pub left_on: Option<String>,
    pub right_on: Option<String>,
    pub event_date: String,
    pub window_days: Option<u32>,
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

impl EventAggJoin {
    pub fn new(source: impl Into<TableSource>) -> Self {
        Self {
            source: source.into(),
            by: "ts_code".into(),
            left_on: None,
            right_on: None,
            event_date: "ann_date".into(),
            window_days: None,
            aggs: BTreeMap::new(),
            filter: None,
            freshness_days: None,
            dedup_by: Vec::new(),
            order_by: Vec::new(),
            target_date: None,
            target_window_days: None,
        }
    }

    pub fn effective_keys<'a>(&'a self, primary_key: &'a str) -> (&'a str, &'a str) {
        resolve_effective_keys(
            &self.by,
            self.left_on.as_deref(),
            self.right_on.as_deref(),
            primary_key,
        )
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "aggs": self.aggs,
            "by": self.by,
            "dedup_by": self.dedup_by,
            "event_date": self.event_date,
            "filter": self.filter,
            "freshness_days": self.freshness_days,
            "kind": "event_agg_join",
            "left_on": self.left_on,
            "order_by": self.order_by,
            "right_on": self.right_on,
            "source": self.source.to_json_value(),
            "target_date": self.target_date,
            "target_window_days": self.target_window_days.map(|(lo, hi)| vec![lo, hi]),
            "window_days": self.window_days,
        })
    }
}

// ---------------------------------------------------------------------------
// 9. FundamentalAsofJoin (AF-075)
// ---------------------------------------------------------------------------

/// Deduplication policy for `(key, period_end)` filings in [`FundamentalAsofJoinSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum FundamentalDedupMode {
    #[default]
    FirstFiling,
    LatestRestatement,
}

impl FundamentalDedupMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FirstFiling => "first_filing",
            Self::LatestRestatement => "latest_restatement",
        }
    }

    pub fn parse(s: &str) -> Result<Self, DataError> {
        match s {
            "first_filing" => Ok(Self::FirstFiling),
            "latest_restatement" => Ok(Self::LatestRestatement),
            other => Err(DataError::Contract {
                detail: format!(
                    "FundamentalAsofJoin.dedup_mode must be 'first_filing' or 'latest_restatement' (got {other:?})"
                ),
            }),
        }
    }
}

/// Schema-agnostic PIT quarterly fundamental join with restatement gating, YTD->SingleQ/TTM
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

impl FundamentalAsofJoinSpec {
    pub fn new(source: impl Into<TableSource>) -> Self {
        Self {
            source: source.into(),
            left_key: "ts_code".into(),
            right_key: "ts_code".into(),
            ann_date: "ann_date".into(),
            f_ann_date: Some("f_ann_date".into()),
            update_flag: Some("update_flag".into()),
            period_end: "end_date".into(),
            valid_period_mmdd: vec!["0331".into(), "0630".into(), "0930".into(), "1231".into()],
            dedup_mode: FundamentalDedupMode::FirstFiling,
            enforce_monotonic_period: true,
            map_non_trading_to: Some("next_open".into()),
            ytd_flow_fields: Vec::new(),
            stock_fields: Vec::new(),
            quarter_lags: BTreeMap::new(),
            expose_period_index: None,
            filter: None,
            freshness_days: None,
        }
    }

    pub fn validate(&self) -> Result<(), DataError> {
        if self.left_key.trim().is_empty() {
            return Err(DataError::Contract {
                detail: "FundamentalAsofJoin.left_key must be non-empty".into(),
            });
        }
        if self.right_key.trim().is_empty() {
            return Err(DataError::Contract {
                detail: "FundamentalAsofJoin.right_key must be non-empty".into(),
            });
        }
        if self.ann_date.trim().is_empty() {
            return Err(DataError::Contract {
                detail: "FundamentalAsofJoin.ann_date must be non-empty".into(),
            });
        }
        if self.period_end.trim().is_empty() {
            return Err(DataError::Contract {
                detail: "FundamentalAsofJoin.period_end must be non-empty".into(),
            });
        }
        if let Some(c) = &self.f_ann_date
            && c.trim().is_empty()
        {
            return Err(DataError::Contract {
                detail: "FundamentalAsofJoin.f_ann_date must be non-empty when specified".into(),
            });
        }
        if let Some(c) = &self.update_flag
            && c.trim().is_empty()
        {
            return Err(DataError::Contract {
                detail: "FundamentalAsofJoin.update_flag must be non-empty when specified".into(),
            });
        }
        if self.valid_period_mmdd.is_empty() {
            return Err(DataError::Contract {
                detail: "FundamentalAsofJoin.valid_period_mmdd must be non-empty".into(),
            });
        }
        for mmdd in &self.valid_period_mmdd {
            if !matches!(mmdd.as_str(), "0331" | "0630" | "0930" | "1231") {
                return Err(DataError::Contract {
                    detail: format!(
                        "FundamentalAsofJoin.valid_period_mmdd contains unsupported period end {mmdd:?} \
                         (expected subset of '0331', '0630', '0930', '1231')"
                    ),
                });
            }
        }
        if let Some(m) = &self.map_non_trading_to
            && m != "next_open"
        {
            return Err(DataError::Contract {
                detail: format!(
                    "FundamentalAsofJoin.map_non_trading_to must be 'next_open' or None (got {m:?})"
                ),
            });
        }
        if let Some(f) = self.freshness_days
            && f < 0
        {
            return Err(DataError::Contract {
                detail: format!("FundamentalAsofJoin.freshness_days must be >= 0 (got {f})"),
            });
        }
        let mut emitted = std::collections::HashSet::new();
        for (src, prefix) in &self.ytd_flow_fields {
            if src.trim().is_empty() || prefix.trim().is_empty() {
                return Err(DataError::Contract {
                    detail: "FundamentalAsofJoin.ytd_flow_fields entries must be non-empty".into(),
                });
            }
            emitted.insert(format!("{prefix}_q"));
            emitted.insert(format!("{prefix}_ttm"));
        }
        for (src, out) in &self.stock_fields {
            if src.trim().is_empty() || out.trim().is_empty() {
                return Err(DataError::Contract {
                    detail: "FundamentalAsofJoin.stock_fields entries must be non-empty".into(),
                });
            }
            emitted.insert(out.clone());
        }
        if let Some(col) = &self.expose_period_index
            && col.trim().is_empty()
        {
            return Err(DataError::Contract {
                detail: "FundamentalAsofJoin.expose_period_index must be non-empty when specified"
                    .into(),
            });
        }
        for (col, lags) in &self.quarter_lags {
            if !emitted.contains(col) {
                return Err(DataError::Contract {
                    detail: format!(
                        "FundamentalAsofJoin.quarter_lags references unknown emitted column {col:?} \
                         (available: {:?})",
                        emitted
                    ),
                });
            }
            for &k in lags {
                if k == 0 {
                    return Err(DataError::Contract {
                        detail: format!(
                            "FundamentalAsofJoin.quarter_lags for {col:?} must have k >= 1 (got 0)"
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "ann_date": self.ann_date,
            "dedup_mode": self.dedup_mode.as_str(),
            "enforce_monotonic_period": self.enforce_monotonic_period,
            "expose_period_index": self.expose_period_index,
            "f_ann_date": self.f_ann_date,
            "filter": self.filter,
            "freshness_days": self.freshness_days,
            "kind": "fundamental_asof_join",
            "left_key": self.left_key,
            "map_non_trading_to": self.map_non_trading_to,
            "period_end": self.period_end,
            "quarter_lags": self.quarter_lags,
            "right_key": self.right_key,
            "source": self.source.to_json_value(),
            "stock_fields": self.stock_fields,
            "update_flag": self.update_flag,
            "valid_period_mmdd": self.valid_period_mmdd,
            "ytd_flow_fields": self.ytd_flow_fields,
        })
    }
}

// ---------------------------------------------------------------------------
// 10. EventStateJoin (AF-076)
// ---------------------------------------------------------------------------

/// Single declarative state transition rule for [`EventStateJoinSpec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EventStateTransition {
    pub predicate: String,
    pub state_value: f64,
    pub priority: i32,
}

impl EventStateTransition {
    pub fn to_json_value(&self) -> Value {
        json!({
            "predicate": self.predicate,
            "priority": self.priority,
            "state_value": self.state_value,
        })
    }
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

impl EventStateJoinSpec {
    pub fn new(source: impl Into<TableSource>) -> Self {
        Self {
            source: source.into(),
            left_key: "ts_code".into(),
            right_key: "ts_code".into(),
            event_date: "ann_date".into(),
            transitions: Vec::new(),
            alias: "event_state".into(),
            initial_state: 0.0,
            ttl_days: None,
            expiry_date_col: None,
            subkey: None,
            subkey_value_col: None,
            subkey_agg: None,
            filter: None,
            map_non_trading_to: None,
        }
    }

    pub fn validate(&self) -> Result<(), DataError> {
        if self.left_key.trim().is_empty() {
            return Err(DataError::Contract {
                detail: "EventStateJoin.left_key must be non-empty".into(),
            });
        }
        if self.right_key.trim().is_empty() {
            return Err(DataError::Contract {
                detail: "EventStateJoin.right_key must be non-empty".into(),
            });
        }
        if self.event_date.trim().is_empty() {
            return Err(DataError::Contract {
                detail: "EventStateJoin.event_date must be non-empty".into(),
            });
        }
        if self.alias.trim().is_empty() {
            return Err(DataError::Contract {
                detail: "EventStateJoin.alias must be non-empty".into(),
            });
        }
        if let Some(ttl) = self.ttl_days
            && ttl < 0
        {
            return Err(DataError::Contract {
                detail: format!("EventStateJoin.ttl_days must be >= 0 (got {ttl})"),
            });
        }
        if let Some(exp) = &self.expiry_date_col
            && exp.trim().is_empty()
        {
            return Err(DataError::Contract {
                detail: "EventStateJoin.expiry_date_col must be non-empty when specified".into(),
            });
        }
        if let Some(m) = &self.map_non_trading_to
            && m != "next_open"
        {
            return Err(DataError::Contract {
                detail: format!(
                    "EventStateJoin.map_non_trading_to must be 'next_open' or None (got {m:?})"
                ),
            });
        }
        if let Some(sk) = &self.subkey {
            if sk.trim().is_empty() {
                return Err(DataError::Contract {
                    detail: "EventStateJoin.subkey must be non-empty when specified".into(),
                });
            }
            let agg = self.subkey_agg.as_deref().unwrap_or("sum");
            if !matches!(agg, "sum" | "count") {
                return Err(DataError::Contract {
                    detail: format!(
                        "EventStateJoin.subkey_agg must be 'sum' or 'count' (got {agg:?})"
                    ),
                });
            }
            if agg == "sum"
                && self
                    .subkey_value_col
                    .as_deref()
                    .is_none_or(|c| c.trim().is_empty())
            {
                return Err(DataError::Contract {
                    detail: "EventStateJoin subkey_agg='sum' requires non-empty subkey_value_col"
                        .into(),
                });
            }
            if let Some(vc) = &self.subkey_value_col
                && vc.trim().is_empty()
            {
                return Err(DataError::Contract {
                    detail: "EventStateJoin.subkey_value_col must be non-empty when specified"
                        .into(),
                });
            }
        } else {
            if self.subkey_agg.is_some() || self.subkey_value_col.is_some() {
                return Err(DataError::Contract {
                    detail: "EventStateJoin subkey_agg/subkey_value_col require subkey to be set"
                        .into(),
                });
            }
            if self.transitions.is_empty() {
                return Err(DataError::Contract {
                    detail: "EventStateJoin requires non-empty transitions when subkey is None"
                        .into(),
                });
            }
            for (idx, tr) in self.transitions.iter().enumerate() {
                if tr.predicate.trim().is_empty() {
                    return Err(DataError::Contract {
                        detail: format!(
                            "EventStateJoin.transitions[{idx}].predicate must be non-empty"
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "alias": self.alias,
            "event_date": self.event_date,
            "expiry_date_col": self.expiry_date_col,
            "filter": self.filter,
            "initial_state": self.initial_state,
            "kind": "event_state_join",
            "left_key": self.left_key,
            "map_non_trading_to": self.map_non_trading_to,
            "right_key": self.right_key,
            "source": self.source.to_json_value(),
            "subkey": self.subkey,
            "subkey_agg": self.subkey_agg,
            "subkey_value_col": self.subkey_value_col,
            "transitions": self.transitions.iter().map(EventStateTransition::to_json_value).collect::<Vec<_>>(),
            "ttl_days": self.ttl_days,
        })
    }
}

// ---------------------------------------------------------------------------
// 11. IntradayRollupJoin (AF-084 / AF-085 / AF-090)
// ---------------------------------------------------------------------------

fn check_intraday_expr_safety(
    expr_str: &str,
    has_bar_cutoff: bool,
    context: &str,
) -> Result<super::dsl_parse::DslAst, DataError> {
    if has_bar_cutoff && (expr_str.contains("primary.") || expr_str.contains("primary::")) {
        return Err(DataError::Contract {
            detail: format!(
                "IntradayRollupJoin {context} {expr_str:?} cannot reference same-day daily 'primary.*' columns when bar_cutoff_time is set"
            ),
        });
    }
    let ast = super::dsl_parse::parse_dsl(expr_str)?;
    fn walk_ast(node: &super::dsl_parse::DslAst, context: &str) -> Result<(), DataError> {
        if let super::dsl_parse::DslAst::Call { name, args } = node {
            if name == "lag_g"
                && let Some(k_arg) = args.get(1)
                && let Some(k) = super::dsl::extract_const_num(k_arg)
                && (!k.is_finite() || k < 0.0 || k.fract() != 0.0 || k > f64::from(i32::MAX))
            {
                return Err(DataError::Contract {
                    detail: format!(
                        "IntradayRollupJoin {context}: lag_g() requires a non-negative integer lag 0 <= k <= {} (got {k})",
                        i32::MAX
                    ),
                });
            }
            for a in args {
                walk_ast(a, context)?;
            }
        }
        Ok(())
    }
    walk_ast(&ast, context)?;
    Ok(ast)
}

/// Declarative sub-daily bar-to-daily rollup join with completed-session microstructure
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

impl IntradayRollupJoinSpec {
    pub fn new(source: impl Into<TableSource>) -> Self {
        Self {
            source: source.into(),
            left_key: "ts_code".into(),
            right_key: "ts_code".into(),
            bar_derived: Vec::new(),
            aggs: Vec::new(),
            bar_cutoff_time: None,
            filter: None,
            session_clock: None,
        }
    }

    pub fn validate(&self) -> Result<(), DataError> {
        self.source.validate()?;
        if self.left_key.trim().is_empty() {
            return Err(DataError::Contract {
                detail: "IntradayRollupJoin.left_key must be non-empty".into(),
            });
        }
        if self.right_key.trim().is_empty() {
            return Err(DataError::Contract {
                detail: "IntradayRollupJoin.right_key must be non-empty".into(),
            });
        }
        if let Some(clock) = &self.session_clock {
            clock.validate()?;
        }
        if let Some(cut) = &self.bar_cutoff_time
            && parse_hms_strict(cut).is_none()
        {
            return Err(DataError::Contract {
                detail: format!(
                    "IntradayRollupJoin.bar_cutoff_time must be valid 'HH:MM:SS' (got {cut:?})"
                ),
            });
        }
        if self.aggs.is_empty() {
            return Err(DataError::Contract {
                detail: "IntradayRollupJoin.aggs must be non-empty".into(),
            });
        }
        let has_cutoff = self.bar_cutoff_time.is_some();
        for (col, expr) in &self.bar_derived {
            if col.trim().is_empty() || expr.trim().is_empty() {
                return Err(DataError::Contract {
                    detail:
                        "IntradayRollupJoin.bar_derived names and expressions must be non-empty"
                            .into(),
                });
            }
            drop(check_intraday_expr_safety(expr, has_cutoff, "bar_derived")?);
        }
        for (out_col, expr) in &self.aggs {
            if out_col.trim().is_empty() || expr.trim().is_empty() {
                return Err(DataError::Contract {
                    detail: "IntradayRollupJoin.aggs output column names and expressions must be non-empty".into(),
                });
            }
            let ast = check_intraday_expr_safety(expr, has_cutoff, "aggs")?;
            let super::dsl_parse::DslAst::Call { name, args } = ast else {
                return Err(DataError::Contract {
                    detail: format!(
                        "IntradayRollupJoin.aggs[{out_col:?}] must be an outer aggregation call (got {expr:?})"
                    ),
                });
            };
            match name.as_str() {
                "sum" | "mean" | "std" | "skew" | "kurt" | "first" | "last" | "min" | "max" => {
                    if args.len() != 1 {
                        return Err(DataError::Contract {
                            detail: format!(
                                "IntradayRollupJoin agg {name}() expects 1 argument, got {}",
                                args.len()
                            ),
                        });
                    }
                }
                "count" => {
                    if args.len() > 1 {
                        return Err(DataError::Contract {
                            detail: format!(
                                "IntradayRollupJoin agg count() expects 0 or 1 argument, got {}",
                                args.len()
                            ),
                        });
                    }
                }
                "quantile" | "cov" | "corr" => {
                    if args.len() != 2 {
                        return Err(DataError::Contract {
                            detail: format!(
                                "IntradayRollupJoin agg {name}() expects 2 arguments, got {}",
                                args.len()
                            ),
                        });
                    }
                    if name == "quantile"
                        && let Some(q_arg) = args.get(1)
                    {
                        let q = super::dsl::extract_const_num(q_arg).ok_or_else(|| {
                            DataError::Contract {
                                detail: format!(
                                    "IntradayRollupJoin quantile() second argument must be a numeric literal in [0, 1] (got {expr:?})"
                                ),
                            }
                        })?;
                        if !q.is_finite() || !(0.0..=1.0).contains(&q) {
                            return Err(DataError::Contract {
                                detail: format!(
                                    "IntradayRollupJoin quantile() q must be in [0, 1] (got {q})"
                                ),
                            });
                        }
                    }
                }
                other => {
                    return Err(DataError::Contract {
                        detail: format!(
                            "unsupported IntradayRollupJoin aggregation {other:?} in {expr:?} \
                             (supported: sum, mean, std, skew, kurt, quantile, first, last, min, max, count, cov, corr)"
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "aggs": self.aggs,
            "bar_cutoff_time": self.bar_cutoff_time,
            "bar_derived": self.bar_derived,
            "filter": self.filter,
            "kind": "intraday_rollup_join",
            "left_key": self.left_key,
            "right_key": self.right_key,
            "session_clock": self.session_clock.as_ref().map(SessionClock::to_json_value),
            "source": self.source.to_json_value(),
        })
    }
}

// ---------------------------------------------------------------------------
// 12. FuturesRollJoin (AF-086)
// ---------------------------------------------------------------------------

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

impl FuturesRollJoinSpec {
    pub fn new(source: impl Into<TableSource>) -> Self {
        Self {
            source: source.into(),
            product_col: "fut_code".into(),
            contract_col: "ts_code".into(),
            expiry_col: Some("delist_date".into()),
            rank_by: "oi".into(),
            decision_lag_td: 1,
            monotonic_forward: true,
            confirm_days: 1,
            slots: vec![
                "dominant".into(),
                "near".into(),
                "next".into(),
                "far".into(),
            ],
            fields: vec![
                "open".into(),
                "high".into(),
                "low".into(),
                "close".into(),
                "settle".into(),
                "vol".into(),
                "oi".into(),
                "amount".into(),
            ],
            compute_roll_adjusted_ret: true,
            filter: None,
        }
    }

    pub fn validate(&self) -> Result<(), DataError> {
        self.source.validate()?;
        if self.decision_lag_td < 1 {
            return Err(DataError::Contract {
                detail: format!(
                    "FuturesRollJoin.decision_lag_td must be >= 1 (got {}); zero-lag selection leaks same-day OI/volume",
                    self.decision_lag_td
                ),
            });
        }
        if self.confirm_days < 1 {
            return Err(DataError::Contract {
                detail: format!(
                    "FuturesRollJoin.confirm_days must be >= 1 (got {})",
                    self.confirm_days
                ),
            });
        }
        if self.product_col.trim().is_empty()
            || self.contract_col.trim().is_empty()
            || self.rank_by.trim().is_empty()
        {
            return Err(DataError::Contract {
                detail: "FuturesRollJoin product_col, contract_col, and rank_by must be non-empty"
                    .into(),
            });
        }
        if let Some(exp) = &self.expiry_col
            && exp.trim().is_empty()
        {
            return Err(DataError::Contract {
                detail: "FuturesRollJoin.expiry_col must be non-empty when specified".into(),
            });
        }
        if self.slots.is_empty() {
            return Err(DataError::Contract {
                detail: "FuturesRollJoin.slots must be non-empty".into(),
            });
        }
        for slot in &self.slots {
            if !matches!(
                slot.as_str(),
                "dominant" | "sub_dominant" | "near" | "next" | "far"
            ) {
                return Err(DataError::Contract {
                    detail: format!(
                        "unsupported FuturesRollJoin slot {slot:?} (expected dominant|sub_dominant|near|next|far)"
                    ),
                });
            }
        }
        if self.fields.is_empty() || self.fields.iter().any(|f| f.trim().is_empty()) {
            return Err(DataError::Contract {
                detail: "FuturesRollJoin.fields must be non-empty".into(),
            });
        }
        Ok(())
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "compute_roll_adjusted_ret": self.compute_roll_adjusted_ret,
            "confirm_days": self.confirm_days,
            "contract_col": self.contract_col,
            "decision_lag_td": self.decision_lag_td,
            "expiry_col": self.expiry_col,
            "fields": self.fields,
            "filter": self.filter,
            "kind": "futures_roll_join",
            "monotonic_forward": self.monotonic_forward,
            "product_col": self.product_col,
            "rank_by": self.rank_by,
            "slots": self.slots,
            "source": self.source.to_json_value(),
        })
    }
}

// ---------------------------------------------------------------------------
// 13. OptionSurfaceJoin (AF-087)
// ---------------------------------------------------------------------------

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

impl OptionSurfaceJoinSpec {
    pub fn new(source: impl Into<TableSource>) -> Self {
        Self {
            source: source.into(),
            underlying_col: "underlying".into(),
            contract_col: "ts_code".into(),
            call_put_col: "call_put".into(),
            strike_col: "exercise_price".into(),
            expiry_col: "maturity_date".into(),
            price_col: "close".into(),
            spot_col: None,
            vol_col: "vol".into(),
            oi_col: "oi".into(),
            multiplier_col: Some("per_unit".into()),
            multiplier_policy: "dominant_oi".into(),
            min_dte: 7,
            target_tenors_days: vec![30, 60],
            metrics: vec![
                "atm_iv".into(),
                "rr25".into(),
                "bf25".into(),
                "term_slope".into(),
                "pc_vol_ratio".into(),
                "pc_oi_ratio".into(),
            ],
            rf_field: "rf".into(),
            div_yield_field: None,
            filter: None,
        }
    }

    pub fn validate(&self) -> Result<(), DataError> {
        self.source.validate()?;
        if self.underlying_col.trim().is_empty()
            || self.contract_col.trim().is_empty()
            || self.call_put_col.trim().is_empty()
            || self.strike_col.trim().is_empty()
            || self.expiry_col.trim().is_empty()
            || self.price_col.trim().is_empty()
        {
            return Err(DataError::Contract {
                detail: "OptionSurfaceJoin required column names must be non-empty".into(),
            });
        }
        if self.min_dte < 0 {
            return Err(DataError::Contract {
                detail: format!(
                    "OptionSurfaceJoin.min_dte must be >= 0 (got {})",
                    self.min_dte
                ),
            });
        }
        if self.target_tenors_days.is_empty() {
            return Err(DataError::Contract {
                detail: "OptionSurfaceJoin.target_tenors_days must be non-empty".into(),
            });
        }
        for &tenor in &self.target_tenors_days {
            if tenor <= 0 {
                return Err(DataError::Contract {
                    detail: format!(
                        "OptionSurfaceJoin.target_tenors_days entries must be > 0 (got {tenor})"
                    ),
                });
            }
        }
        if !matches!(
            self.multiplier_policy.as_str(),
            "dominant_oi" | "standard_only" | "all"
        ) {
            return Err(DataError::Contract {
                detail: format!(
                    "unsupported OptionSurfaceJoin.multiplier_policy {:?} (expected dominant_oi|standard_only|all)",
                    self.multiplier_policy
                ),
            });
        }
        if self.metrics.is_empty() {
            return Err(DataError::Contract {
                detail: "OptionSurfaceJoin.metrics must be non-empty".into(),
            });
        }
        for metric in &self.metrics {
            if !matches!(
                metric.as_str(),
                "atm_iv" | "rr25" | "bf25" | "term_slope" | "pc_vol_ratio" | "pc_oi_ratio"
            ) {
                return Err(DataError::Contract {
                    detail: format!(
                        "unsupported OptionSurfaceJoin metric {metric:?} (expected atm_iv|rr25|bf25|term_slope|pc_vol_ratio|pc_oi_ratio)"
                    ),
                });
            }
        }
        Ok(())
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "call_put_col": self.call_put_col,
            "contract_col": self.contract_col,
            "div_yield_field": self.div_yield_field,
            "expiry_col": self.expiry_col,
            "filter": self.filter,
            "kind": "option_surface_join",
            "metrics": self.metrics,
            "min_dte": self.min_dte,
            "multiplier_col": self.multiplier_col,
            "multiplier_policy": self.multiplier_policy,
            "oi_col": self.oi_col,
            "price_col": self.price_col,
            "rf_field": self.rf_field,
            "source": self.source.to_json_value(),
            "spot_col": self.spot_col,
            "strike_col": self.strike_col,
            "target_tenors_days": self.target_tenors_days,
            "underlying_col": self.underlying_col,
            "vol_col": self.vol_col,
        })
    }
}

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

impl JoinSpec {
    pub fn source(&self) -> &TableSource {
        match self {
            Self::Table(j) => &j.source,
            Self::Static(j) => &j.source,
            Self::Asof(j) => &j.source,
            Self::EventTrigger(j) => &j.source,
            Self::EventCount(j) => &j.source,
            Self::Interval(j) => &j.source,
            Self::DateAsof(j) => &j.source,
            Self::EventAgg(j) => &j.source,
            Self::FundamentalAsof(j) => &j.source,
            Self::EventState(j) => &j.source,
            Self::IntradayRollup(j) => &j.source,
            Self::FuturesRoll(j) => &j.source,
            Self::OptionSurface(j) => &j.source,
        }
    }

    pub fn to_json_value(&self) -> Value {
        match self {
            Self::Table(j) => j.to_json_value(),
            Self::Static(j) => j.to_json_value(),
            Self::Asof(j) => j.to_json_value(),
            Self::EventTrigger(j) => j.to_json_value(),
            Self::EventCount(j) => j.to_json_value(),
            Self::Interval(j) => j.to_json_value(),
            Self::DateAsof(j) => j.to_json_value(),
            Self::EventAgg(j) => j.to_json_value(),
            Self::FundamentalAsof(j) => j.to_json_value(),
            Self::EventState(j) => j.to_json_value(),
            Self::IntradayRollup(j) => j.to_json_value(),
            Self::FuturesRoll(j) => j.to_json_value(),
            Self::OptionSurface(j) => j.to_json_value(),
        }
    }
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

impl ForeignAsset {
    pub fn new(data: DataSpec) -> Self {
        Self {
            data: Box::new(data),
            foreign_key: "stk_code".into(),
            target_key: "ts_code".into(),
            project_fields: None,
            project_universes: None,
            lookback_days: None,
        }
    }

    pub fn validate(&self) -> Result<(), DataError> {
        if self.foreign_key.trim().is_empty() {
            return Err(DataError::Contract {
                detail: "ForeignAsset.foreign_key must be non-empty".into(),
            });
        }
        if self.target_key.trim().is_empty() {
            return Err(DataError::Contract {
                detail: "ForeignAsset.target_key must be non-empty".into(),
            });
        }
        self.data.validate()
    }

    pub fn to_json_value(&self) -> Value {
        let pf = match &self.project_fields {
            None => Value::Null,
            Some(pairs) => {
                let mut m = Map::new();
                for (k, v) in pairs {
                    m.insert(k.clone(), Value::String(v.clone()));
                }
                Value::Object(m)
            }
        };
        let pu = match &self.project_universes {
            None => Value::Null,
            Some(us) => Value::Array(us.iter().cloned().map(Value::String).collect()),
        };
        json!({
            "data": self.data.to_json_value(),
            "foreign_key": self.foreign_key,
            "lookback_days": self.lookback_days,
            "project_fields": pf,
            "project_universes": pu,
            "target_key": self.target_key,
        })
    }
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

impl DataSpec {
    pub fn new(primary: impl Into<TableSource>) -> Self {
        Self {
            primary: primary.into(),
            calendar: None,
            joins: Vec::new(),
            row_filter: None,
            derived: Vec::new(),
            foreign_assets: BTreeMap::new(),
            universes: Vec::new(),
            aliases: BTreeMap::new(),
            rename: BTreeMap::new(),
            symbols: None,
            custom_fields: None,
            allow_custom_fields: true,
            post_derived: Vec::new(),
            sanitize_adj_factor: SanitizeAdjFactor::FfillOrOne,
        }
    }

    pub fn validate(&self) -> Result<(), DataError> {
        self.primary.validate()?;
        if let Some(cal) = &self.calendar {
            cal.validate()?;
        }
        if self.primary.key.trim().is_empty() {
            return Err(DataError::Contract {
                detail: "DataSpec.primary.key must be non-empty".into(),
            });
        }
        if self.primary.date_col.trim().is_empty() {
            return Err(DataError::Contract {
                detail: "DataSpec.primary.date_col must be non-empty".into(),
            });
        }
        for u in &self.universes {
            u.validate()?;
        }
        for (ns, fa) in &self.foreign_assets {
            if ns.trim().is_empty() {
                return Err(DataError::Contract {
                    detail: "DataSpec.foreign_assets key must be non-empty".into(),
                });
            }
            fa.validate()?;
        }
        let check_opt_key = |opt: Option<&str>, ctx: &str| -> Result<(), DataError> {
            if let Some(s) = opt
                && s.trim().is_empty()
            {
                return Err(DataError::Contract {
                    detail: format!("{ctx} must be non-empty when specified"),
                });
            }
            Ok(())
        };
        for j in &self.joins {
            match j {
                JoinSpec::EventTrigger(et) => {
                    if et.mode != "ever_triggered" {
                        return Err(DataError::Contract {
                            detail: format!(
                                "unsupported EventTriggerJoin mode {:?} (expected 'ever_triggered')",
                                et.mode
                            ),
                        });
                    }
                    check_opt_key(et.left_on.as_deref(), "EventTriggerJoin.left_on")?;
                    check_opt_key(et.right_on.as_deref(), "EventTriggerJoin.right_on")?;
                }
                JoinSpec::Asof(aj) => {
                    check_opt_key(aj.left_on.as_deref(), "AsofJoin.left_on")?;
                    check_opt_key(aj.right_on.as_deref(), "AsofJoin.right_on")?;
                    check_opt_key(aj.vintage_date.as_deref(), "AsofJoin.vintage_date")?;
                    if aj.date_offset_days < 0 {
                        return Err(DataError::Contract {
                            detail: format!(
                                "AsofJoin.date_offset_days must be >= 0 (got {})",
                                aj.date_offset_days
                            ),
                        });
                    }
                }
                JoinSpec::DateAsof(da) => {
                    check_opt_key(da.vintage_date.as_deref(), "DateAsofJoin.vintage_date")?;
                    if da.date_offset_days < 0 {
                        return Err(DataError::Contract {
                            detail: format!(
                                "DateAsofJoin.date_offset_days must be >= 0 (got {})",
                                da.date_offset_days
                            ),
                        });
                    }
                }
                JoinSpec::EventCount(ec) => {
                    check_opt_key(ec.left_on.as_deref(), "EventCountJoin.left_on")?;
                    check_opt_key(ec.right_on.as_deref(), "EventCountJoin.right_on")?;
                }
                JoinSpec::Interval(iv) => {
                    check_opt_key(iv.left_on.as_deref(), "IntervalJoin.left_on")?;
                    check_opt_key(iv.right_on.as_deref(), "IntervalJoin.right_on")?;
                    check_opt_key(iv.ann_date.as_deref(), "IntervalJoin.ann_date")?;
                }
                JoinSpec::EventAgg(ea) => {
                    check_opt_key(ea.left_on.as_deref(), "EventAggJoin.left_on")?;
                    check_opt_key(ea.right_on.as_deref(), "EventAggJoin.right_on")?;
                    check_opt_key(ea.target_date.as_deref(), "EventAggJoin.target_date")?;
                    if ea.target_date.is_some() != ea.target_window_days.is_some() {
                        return Err(DataError::Contract {
                            detail: "EventAggJoin.target_date and target_window_days must be set together".into(),
                        });
                    }
                    if let Some((lo, hi)) = ea.target_window_days
                        && lo > hi
                    {
                        return Err(DataError::Contract {
                            detail: format!(
                                "EventAggJoin.target_window_days requires lo <= hi (got ({lo}, {hi}))"
                            ),
                        });
                    }
                    for col in &ea.dedup_by {
                        if col.trim().is_empty() {
                            return Err(DataError::Contract {
                                detail: "EventAggJoin.dedup_by column names must be non-empty"
                                    .into(),
                            });
                        }
                    }
                    if ea.aggs.is_empty() {
                        return Err(DataError::Contract {
                            detail: "EventAggJoin.aggs must be non-empty".into(),
                        });
                    }
                    for (out_col, expr) in &ea.aggs {
                        if out_col.trim().is_empty() {
                            return Err(DataError::Contract {
                                detail: "EventAggJoin.aggs output column name must be non-empty"
                                    .into(),
                            });
                        }
                        let op = parse_event_agg_expr(expr)?;
                        if op.is_revision() && ea.dedup_by.is_empty() {
                            return Err(DataError::Contract {
                                detail: format!(
                                    "EventAggJoin revision aggregator {expr:?} requires non-empty dedup_by"
                                ),
                            });
                        }
                    }
                }
                JoinSpec::FundamentalAsof(fa) => {
                    fa.validate()?;
                }
                JoinSpec::EventState(es) => {
                    es.validate()?;
                }
                JoinSpec::IntradayRollup(ir) => {
                    ir.validate()?;
                }
                JoinSpec::FuturesRoll(fr) => {
                    fr.validate()?;
                }
                JoinSpec::OptionSurface(os) => {
                    os.validate()?;
                }
                JoinSpec::Table(tj) => {
                    tj.source.validate()?;
                }
                JoinSpec::Static(sj) => {
                    sj.source.validate()?;
                }
            }
        }
        Ok(())
    }

    pub fn to_json_value(&self) -> Value {
        let derived_val = if self.derived.is_empty() {
            Value::Null
        } else {
            let mut m = Map::new();
            for (k, v) in &self.derived {
                m.insert(k.clone(), Value::String(v.clone()));
            }
            Value::Object(m)
        };
        let post_derived_val = if self.post_derived.is_empty() {
            Value::Null
        } else {
            let mut m = Map::new();
            for (k, v) in &self.post_derived {
                m.insert(k.clone(), Value::String(v.clone()));
            }
            Value::Object(m)
        };
        let fa_val = if self.foreign_assets.is_empty() {
            Value::Null
        } else {
            let mut m = Map::new();
            for (k, fa) in &self.foreign_assets {
                m.insert(k.clone(), fa.to_json_value());
            }
            Value::Object(m)
        };
        let aliases_val = if self.aliases.is_empty() {
            Value::Null
        } else {
            json!(self.aliases)
        };
        let rename_val = if self.rename.is_empty() {
            Value::Null
        } else {
            json!(self.rename)
        };

        json!({
            "aliases": aliases_val,
            "allow_custom_fields": self.allow_custom_fields,
            "calendar": self.calendar.as_ref().map(TableSource::to_json_value),
            "custom_fields": self.custom_fields,
            "derived": derived_val,
            "foreign_assets": fa_val,
            "joins": self.joins.iter().map(JoinSpec::to_json_value).collect::<Vec<_>>(),
            "post_derived": post_derived_val,
            "primary": self.primary.to_json_value(),
            "rename": rename_val,
            "row_filter": self.row_filter,
            "sanitize_adj_factor": self.sanitize_adj_factor.as_str(),
            "schema_version": 1,
            "symbols": self.symbols,
            "universes": self.universes.iter().map(UniverseSpec::to_json_value).collect::<Vec<_>>(),
        })
    }

    pub fn to_json(&self, pretty: bool) -> Result<String, DataError> {
        let v = self.to_json_value();
        let res = if pretty {
            serde_json::to_string_pretty(&v)
        } else {
            serde_json::to_string(&v)
        };
        res.map_err(|e| DataError::Internal {
            reason: format!("failed to serialize DataSpec: {e}"),
        })
    }

    /// Deterministic 16-hex-char SHA-256 fingerprint over canonical sorted JSON.
    pub fn fingerprint(&self) -> String {
        let raw = serde_json::to_string(&self.to_json_value()).unwrap_or_default();
        sha256_hex_prefix(raw.as_bytes(), 16)
    }
}

#[cfg(test)]
mod session_window_tests {
    use super::*;

    #[test]
    fn session_clock_windows_cover_all_variants() {
        let d = Date::from_civil(2024, 5, 6).unwrap();

        let eq = SessionClock::CnEquity.session_window(d).unwrap();
        assert_eq!(
            eq.open,
            Timestamp::from_civil_utc(2024, 5, 6, 1, 30, 0, 0).unwrap()
        );
        assert_eq!(
            eq.close,
            Timestamp::from_civil_utc(2024, 5, 6, 7, 0, 0, 0).unwrap()
        );

        let fut = SessionClock::CnFutures.session_window(d).unwrap();
        assert_eq!(
            fut.open,
            Timestamp::from_civil_utc(2024, 5, 5, 12, 0, 0, 0).unwrap()
        );
        assert_eq!(
            fut.close,
            Timestamp::from_civil_utc(2024, 5, 6, 7, 0, 0, 0).unwrap()
        );

        let utc = SessionClock::Utc24x7.session_window(d).unwrap();
        assert_eq!(
            utc.open,
            Timestamp::from_civil_utc(2024, 5, 6, 0, 0, 0, 0).unwrap()
        );
        assert_eq!(
            utc.close,
            Timestamp::from_civil_utc(2024, 5, 6, 23, 59, 59, 999_999).unwrap()
        );

        let custom = SessionClock::Custom {
            sessions: vec![(20 * 3600, 23 * 3600 + 59 * 60), (0, 2 * 3600)],
            night_rollover_sec: Some(20 * 3600),
        }
        .session_window(d)
        .unwrap();
        assert_eq!(
            custom.open,
            Timestamp::from_civil_utc(2024, 5, 5, 20, 0, 0, 0).unwrap()
        );
        assert_eq!(
            custom.close,
            Timestamp::from_civil_utc(2024, 5, 6, 2, 0, 0, 0).unwrap()
        );

        let empty_custom = SessionClock::Custom {
            sessions: vec![],
            night_rollover_sec: None,
        };
        assert!(empty_custom.session_window(d).is_none());
    }
}
