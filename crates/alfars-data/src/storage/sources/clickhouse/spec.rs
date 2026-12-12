//! Declarative ClickHouse table specification, identifier/WHERE validators, and date-format codecs (L1).
//!
//! Pure `storage` leaf — zero imports from `panel::dataspec`, breaking the
//! `storage::sources::clickhouse <-> panel::dataspec::spec` cross-domain SCC cycle.

use std::path::PathBuf;

use chrono::NaiveDate;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::DataError;

/// Default environment variable for ClickHouse HTTP endpoint URL.
pub const DEFAULT_CH_URL_ENV: &str = "ALFARS_CH_URL";
/// Default environment variable for ClickHouse HTTP username.
pub const DEFAULT_CH_USER_ENV: &str = "ALFARS_CH_USER";
/// Default environment variable for ClickHouse HTTP password.
pub const DEFAULT_CH_PASSWORD_ENV: &str = "ALFARS_CH_PASSWORD";
/// Default environment variable for ClickHouse database name.
pub const DEFAULT_CH_DATABASE_ENV: &str = "ALFARS_CH_DATABASE";
/// Default environment variable for local ClickHouse Parquet cache directory.
pub const DEFAULT_CH_CACHE_DIR_ENV: &str = "ALFARS_CH_CACHE_DIR";
/// Default HTTP query timeout in seconds.
pub const DEFAULT_CH_TIMEOUT_SECS: u64 = 120;

const MAX_IDENT_LEN: usize = 128;

/// Native ClickHouse date column storage representation for partition-pruning-safe literals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClickHouseDateFormat {
    /// ClickHouse `Date` / `Date32` -> `toDate('YYYY-MM-DD')`
    Date,
    /// ClickHouse integer `YYYYMMDD` (`Int32`/`Int64`/`UInt32`/`UInt64`) -> `20241231`
    YmdInt,
    /// ClickHouse string `YYYYMMDD` (`String`/`FixedString`) -> `'20241231'`
    YmdStr,
    /// ClickHouse ISO-8601 string `YYYY-MM-DD` (`String`/`FixedString`) -> `'2024-12-31'`
    YmdIso,
    /// ClickHouse `DateTime` / `DateTime64` -> `'YYYY-MM-DD 23:59:59.999999'` / `'YYYY-MM-DD 00:00:00.000000'`
    DateTime,
}

impl ClickHouseDateFormat {
    /// Parse declarative `date_format` string (`"auto"` returns `Ok(None)`).
    pub fn parse_opt(raw: Option<&str>) -> Result<Option<Self>, DataError> {
        let Some(s) = raw else {
            return Ok(None);
        };
        match s.trim() {
            "auto" => Ok(None),
            "date" => Ok(Some(Self::Date)),
            "ymd_int" => Ok(Some(Self::YmdInt)),
            "ymd_str" => Ok(Some(Self::YmdStr)),
            "ymd_iso" => Ok(Some(Self::YmdIso)),
            "datetime" => Ok(Some(Self::DateTime)),
            other => Err(DataError::Contract {
                detail: format!(
                    "unsupported ClickHouseTableSpec.date_format {other:?} \
                     (expected auto|date|ymd_int|ymd_str|ymd_iso|datetime)"
                ),
            }),
        }
    }

    /// Infer [`ClickHouseDateFormat`] from a ClickHouse column type name returned by
    /// `DESCRIBE TABLE` or `toTypeName(...)` (unwrapping `Nullable(...)` and `LowCardinality(...)`).
    pub fn infer_from_ch_type(raw_type: &str) -> Result<Self, DataError> {
        let mut t = raw_type.trim();
        loop {
            if let Some(inner) = t
                .strip_prefix("Nullable(")
                .and_then(|s| s.strip_suffix(')'))
            {
                t = inner.trim();
                continue;
            }
            if let Some(inner) = t
                .strip_prefix("LowCardinality(")
                .and_then(|s| s.strip_suffix(')'))
            {
                t = inner.trim();
                continue;
            }
            break;
        }
        if t == "Date" || t == "Date32" {
            return Ok(Self::Date);
        }
        if t == "DateTime" || t.starts_with("DateTime(") || t.starts_with("DateTime64(") {
            return Ok(Self::DateTime);
        }
        if matches!(
            t,
            "Int32" | "Int64" | "UInt32" | "UInt64" | "Int16" | "UInt16"
        ) {
            return Ok(Self::YmdInt);
        }
        if t == "String" || t.starts_with("FixedString(") {
            return Ok(Self::YmdStr);
        }
        Err(DataError::Contract {
            detail: format!(
                "cannot infer ClickHouse date_format from column type {raw_type:?}; \
                 specify date_format explicitly (date|ymd_int|ymd_str|ymd_iso|datetime)"
            ),
        })
    }

    /// Format a native partition-pruning-safe date bound literal (never wraps `<date_col>` in casts).
    pub fn format_date_literal(self, date: NaiveDate, is_upper_bound: bool) -> String {
        match self {
            Self::Date => format!("toDate('{}')", date.format("%Y-%m-%d")),
            Self::YmdInt => date.format("%Y%m%d").to_string(),
            Self::YmdStr => format!("'{}'", date.format("%Y%m%d")),
            Self::YmdIso => format!("'{}'", date.format("%Y-%m-%d")),
            Self::DateTime => {
                if is_upper_bound {
                    format!("'{} 23:59:59.999999'", date.format("%Y-%m-%d"))
                } else {
                    format!("'{} 00:00:00.000000'", date.format("%Y-%m-%d"))
                }
            }
        }
    }
}

/// Strictly validate a single SQL identifier (`^[A-Za-z_][A-Za-z0-9_]*$`, length `1..=128`).
pub fn validate_ch_ident(ident: &str, context: &str) -> Result<(), DataError> {
    if ident.is_empty() || ident.len() > MAX_IDENT_LEN {
        return Err(DataError::Contract {
            detail: format!(
                "invalid ClickHouse {context} identifier {ident:?}: must be 1..={MAX_IDENT_LEN} ASCII identifier chars"
            ),
        });
    }
    let bytes = ident.as_bytes();
    let Some(&first) = bytes.first() else {
        return Err(DataError::Contract {
            detail: format!(
                "invalid ClickHouse {context} identifier {ident:?}: must be 1..={MAX_IDENT_LEN} ASCII identifier chars"
            ),
        });
    };
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return Err(DataError::Contract {
            detail: format!(
                "invalid ClickHouse {context} identifier {ident:?}: must start with ASCII letter or '_'"
            ),
        });
    }
    if !bytes
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Err(DataError::Contract {
            detail: format!(
                "invalid ClickHouse {context} identifier {ident:?}: contains disallowed characters"
            ),
        });
    }
    Ok(())
}

/// Strictly validate a table identifier (`table` or `database.table`).
pub fn validate_ch_table_ident(table: &str) -> Result<(), DataError> {
    if table.is_empty() {
        return Err(DataError::Contract {
            detail: "ClickHouseTableSpec.table must be non-empty".into(),
        });
    }
    let parts: Vec<&str> = table.split('.').collect();
    if parts.len() > 2 {
        return Err(DataError::Contract {
            detail: format!(
                "invalid ClickHouse table identifier {table:?}: expected 'table' or 'database.table'"
            ),
        });
    }
    for part in parts {
        validate_ch_ident(part, "table")?;
    }
    Ok(())
}

/// Forbidden SQL keywords in declarative `where_clause` predicates (DML/DDL, subqueries,
/// window/lookahead functions, clause escapes, and ClickHouse table functions).
const FORBIDDEN_WHERE_KEYWORDS: &[&str] = &[
    // DML / DDL / Admin
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "CREATE",
    "TRUNCATE",
    "ATTACH",
    "DETACH",
    "RENAME",
    "GRANT",
    "REVOKE",
    "SYSTEM",
    "KILL",
    "OPTIMIZE",
    "REPLACE",
    "SHOW",
    "DESCRIBE",
    "EXPLAIN",
    // Subqueries / set operations / clause escapes
    "SELECT",
    "FROM",
    "JOIN",
    "UNION",
    "INTERSECT",
    "EXCEPT",
    "WITH",
    "INTO",
    "OUTFILE",
    "FORMAT",
    "SETTINGS",
    "LIMIT",
    "OFFSET",
    "ORDER",
    "GROUP",
    "HAVING",
    "PREWHERE",
    "FINAL",
    "SAMPLE",
    "GLOBAL",
    // Window / lookahead functions
    "OVER",
    "WINDOW",
    "LEAD",
    "LAG",
    "FIRST_VALUE",
    "LAST_VALUE",
    "NTH_VALUE",
    "ROW_NUMBER",
    "DENSE_RANK",
    "NEIGHBOR",
    "RUNNINGDIFFERENCE",
    "RUNNINGACCUMULATE",
    // External table / DoS functions
    "REMOTE",
    "URL",
    "FILE",
    "S3",
    "HDFS",
    "JDBC",
    "ODBC",
    "MYSQL",
    "POSTGRESQL",
    "EXECUTABLE",
    "SLEEP",
    "THROWIF",
];

/// Strictly validate an optional declarative `where_clause` row predicate.
///
/// Rejects semicolons, SQL comments (`--`, `/*`, `*/`, `#`), backticks, double quotes,
/// backslash escapes, unbalanced quotes/parentheses, DML/DDL keywords, subqueries (`SELECT`),
/// window/lookahead functions (`OVER`, `LEAD`, `LAG`), `UNION`, `INTO OUTFILE`, `FORMAT`,
/// and `SETTINGS`.
pub fn validate_ch_where_clause(clause: &str) -> Result<(), DataError> {
    let trimmed = clause.trim();
    if trimmed.is_empty() {
        return Err(DataError::Contract {
            detail: "ClickHouseTableSpec.where_clause must be non-empty when specified".into(),
        });
    }
    if trimmed.contains('\0')
        || trimmed.contains(';')
        || trimmed.contains("--")
        || trimmed.contains("/*")
        || trimmed.contains("*/")
        || trimmed.contains('#')
        || trimmed.contains('`')
        || trimmed.contains('"')
        || trimmed.contains('\\')
    {
        return Err(DataError::Contract {
            detail: "ClickHouseTableSpec.where_clause contains forbidden SQL syntax or comment characters".into(),
        });
    }

    let bytes = trimmed.as_bytes();
    let mut i = 0usize;
    let mut paren_depth: i32 = 0;

    while let Some(&b) = bytes.get(i) {
        if b == b'\'' {
            // Single-quoted string literal (supports SQL '' escaping)
            i += 1;
            let mut closed = false;
            while let Some(&ch) = bytes.get(i) {
                if ch == b'\'' {
                    if bytes.get(i + 1) == Some(&b'\'') {
                        i += 2;
                        continue;
                    }
                    i += 1;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                return Err(DataError::Contract {
                    detail: "ClickHouseTableSpec.where_clause has unterminated string literal"
                        .into(),
                });
            }
            continue;
        }
        if b == b'(' {
            paren_depth += 1;
            i += 1;
            continue;
        }
        if b == b')' {
            paren_depth -= 1;
            if paren_depth < 0 {
                return Err(DataError::Contract {
                    detail: "ClickHouseTableSpec.where_clause has unbalanced ')'".into(),
                });
            }
            i += 1;
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while bytes
                .get(i)
                .is_some_and(|&c| c.is_ascii_alphanumeric() || c == b'_')
            {
                i += 1;
            }
            if let Some(word_slice) = trimmed.get(start..i) {
                let word = word_slice.to_ascii_uppercase();
                if FORBIDDEN_WHERE_KEYWORDS.contains(&word.as_str()) {
                    return Err(DataError::Contract {
                        detail: format!(
                            "ClickHouseTableSpec.where_clause contains forbidden SQL keyword {word:?}"
                        ),
                    });
                }
            }
            continue;
        }
        if b.is_ascii_digit()
            || b.is_ascii_whitespace()
            || matches!(
                b,
                b'=' | b'!' | b'<' | b'>' | b'+' | b'-' | b'*' | b'/' | b',' | b'.' | b'%'
            )
        {
            i += 1;
            continue;
        }
        return Err(DataError::Contract {
            detail: format!(
                "ClickHouseTableSpec.where_clause contains disallowed character {:?}",
                b as char
            ),
        });
    }

    if paren_depth != 0 {
        return Err(DataError::Contract {
            detail: "ClickHouseTableSpec.where_clause has unbalanced parentheses".into(),
        });
    }
    Ok(())
}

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
    DEFAULT_CH_URL_ENV.to_string()
}

fn default_ch_user_env() -> String {
    DEFAULT_CH_USER_ENV.to_string()
}

fn default_ch_password_env() -> String {
    DEFAULT_CH_PASSWORD_ENV.to_string()
}

fn default_ch_database_env() -> String {
    DEFAULT_CH_DATABASE_ENV.to_string()
}

fn default_ch_timeout_secs() -> u64 {
    DEFAULT_CH_TIMEOUT_SECS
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
        validate_ch_table_ident(&self.table)?;
        if let Some(ref cols) = self.columns {
            if cols.is_empty() {
                return Err(DataError::Contract {
                    detail: "ClickHouseTableSpec.columns must be non-empty when specified".into(),
                });
            }
            for col in cols {
                validate_ch_ident(col, "column")?;
            }
        }
        if let Some(ref clause) = self.where_clause {
            validate_ch_where_clause(clause)?;
        }
        if let Some(ref ord) = self.dedup_order_by {
            validate_ch_ident(ord, "dedup_order_by")?;
        }
        let _ = ClickHouseDateFormat::parse_opt(self.date_format.as_deref())?;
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
