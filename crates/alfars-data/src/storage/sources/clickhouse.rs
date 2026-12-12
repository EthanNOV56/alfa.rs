//! Declarative, read-only ClickHouse `TableSource` engine for Stage-1 `DataSpec` (AF-147).
//!
//! Security & PIT guarantees:
//! - Zero raw SQL exposed to callers: SQL is assembled exclusively from validated identifiers,
//!   validated safe row predicates, and native partition-pruning date bounds.
//! - Every HTTP request forces `?readonly=1` (stripping any caller-supplied `readonly=` param)
//!   and disables HTTP redirects so credentials never leak across hosts.
//! - Credential-free canonical cache keys & fingerprints: URLs, hosts, ports, env vars, and
//!   credentials are strictly excluded from cache keys and `SourceRef` JSON/fingerprints.
//! - All returned errors pass through [`redact_sensitive`] so URLs, IPs, usernames, and
//!   passwords never appear in error messages or logs.

use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::Duration;

use bytes::Bytes;
use chrono::NaiveDate;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use regex::Regex;
use serde_json::json;

use crate::{DataError, Sha256Hasher};

use crate::panel::dataspec::spec::ClickHouseTableSpec;
use crate::panel::dataspec::table::{
    DataTable, epoch_days_to_naive_date, naive_date_to_epoch_days,
};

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
/// Maximum ClickHouse HTTP response body size in bytes (`256 MiB`).
const MAX_CLICKHOUSE_RESPONSE_BYTES: usize = 256 * 1024 * 1024;
const MAX_CH_ERROR_BODY_BYTES: usize = 64 * 1024;
const MAX_CH_CONNECT_TIMEOUT_SECS: u64 = 30;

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

/// Resolve the qualified `[database.]table` identifier after strict validation.
pub fn resolve_qualified_table(
    spec: &ClickHouseTableSpec,
    database: Option<&str>,
) -> Result<String, DataError> {
    validate_ch_table_ident(&spec.table)?;
    if spec.table.contains('.') {
        return Ok(spec.table.clone());
    }
    if let Some(db) = database.map(str::trim).filter(|s| !s.is_empty()) {
        validate_ch_ident(db, "database")?;
        return Ok(format!("{db}.{}", spec.table));
    }
    Ok(spec.table.clone())
}

/// Build the internal read-only ClickHouse `SELECT ... FORMAT Parquet` SQL query from
/// declarative parameters (zero raw SQL exposed to callers).
pub fn build_clickhouse_select_sql(
    spec: &ClickHouseTableSpec,
    database: Option<&str>,
    key_col: Option<&str>,
    date_col: Option<&str>,
    date_format: Option<ClickHouseDateFormat>,
    cutoff: Option<NaiveDate>,
    start_date: Option<NaiveDate>,
) -> Result<String, DataError> {
    spec.validate()?;
    let qualified_table = resolve_qualified_table(spec, database)?;

    let cols_sql = match &spec.columns {
        Some(cols) => {
            for col in cols {
                validate_ch_ident(col, "column")?;
            }
            cols.join(", ")
        }
        None => "*".to_string(),
    };

    let eff_date_col = date_col.map(str::trim).filter(|s| !s.is_empty());
    if let Some(dc) = eff_date_col {
        validate_ch_ident(dc, "date_col")?;
    }
    let eff_key_col = key_col.map(str::trim).filter(|s| !s.is_empty());
    if let Some(kc) = eff_key_col {
        validate_ch_ident(kc, "key_col")?;
    }

    let mut predicates: Vec<String> = Vec::new();
    if let Some(ref w) = spec.where_clause {
        validate_ch_where_clause(w)?;
        predicates.push(format!("({})", w.trim()));
    }
    if let Some(dc) = eff_date_col
        && (cutoff.is_some() || start_date.is_some())
    {
        let fmt = date_format.ok_or_else(|| DataError::Contract {
            detail: "resolved ClickHouseDateFormat is required when pushing down date bounds"
                .into(),
        })?;
        if let Some(c) = cutoff {
            predicates.push(format!("{dc} <= {}", fmt.format_date_literal(c, true)));
        }
        if let Some(s) = start_date {
            predicates.push(format!("{dc} >= {}", fmt.format_date_literal(s, false)));
        }
    }

    let mut sql = format!("SELECT {cols_sql} FROM {qualified_table}");
    if spec.final_ {
        sql.push_str(" FINAL");
    }
    if !predicates.is_empty() {
        sql.push_str(" WHERE ");
        sql.push_str(&predicates.join(" AND "));
    }
    if let Some(ref ord_col) = spec.dedup_order_by {
        validate_ch_ident(ord_col, "dedup_order_by")?;
        let mut by_cols: Vec<&str> = Vec::new();
        if let Some(kc) = eff_key_col {
            by_cols.push(kc);
        }
        if let Some(dc) = eff_date_col
            && !by_cols.contains(&dc)
        {
            by_cols.push(dc);
        }
        if by_cols.is_empty() {
            return Err(DataError::Contract {
                detail: "ClickHouseTableSpec.dedup_order_by requires a non-empty key or date_col"
                    .into(),
            });
        }
        sql.push_str(&format!(
            " ORDER BY {ord_col} DESC LIMIT 1 BY ({})",
            by_cols.join(", ")
        ));
    }
    if let Some(max_rows) = spec.max_rows {
        sql.push_str(&format!(" LIMIT {max_rows}"));
    }
    sql.push_str(" FORMAT Parquet");
    Ok(sql)
}

/// Compute a deterministic, credential-free 64-hex-char SHA-256 local disk cache key.
///
/// Strictly excludes URL, host, port, env var names/values, username, password, and database env.
/// Includes `key_col` so two `TableSource`s sharing a `ClickHouseTableSpec` with `dedup_order_by`
/// and different `key_col` never collide in disk cache.
pub fn compute_clickhouse_cache_key(
    spec: &ClickHouseTableSpec,
    key_col: Option<&str>,
    date_col: Option<&str>,
    start_date: Option<NaiveDate>,
    cutoff: Option<NaiveDate>,
) -> String {
    let payload = json!({
        "columns": spec.columns,
        "cutoff": cutoff.map(|d| d.format("%Y-%m-%d").to_string()),
        "date_col": date_col.map(str::trim).filter(|s| !s.is_empty()),
        "date_format": spec.date_format,
        "dedup_order_by": spec.dedup_order_by,
        "final": spec.final_,
        "key_col": key_col.map(str::trim).filter(|s| !s.is_empty()),
        "max_rows": spec.max_rows,
        "start_date": start_date.map(|d| d.format("%Y-%m-%d").to_string()),
        "table": spec.table,
        "where_clause": spec.where_clause,
    });
    let raw = serde_json::to_string(&payload).unwrap_or_default();
    Sha256Hasher::digest_hex(raw.as_bytes())
}

/// Redact URLs, hostnames/IPs, query credentials, authorization headers, and explicit
/// secret strings from error messages so connection details never leak.
pub fn redact_sensitive(msg: &str, secrets: &[&str]) -> String {
    static URL_RE: OnceLock<Option<Regex>> = OnceLock::new();
    static CRED_RE: OnceLock<Option<Regex>> = OnceLock::new();
    static IPV4_RE: OnceLock<Option<Regex>> = OnceLock::new();
    static QUERY_SECRET_RE: OnceLock<Option<Regex>> = OnceLock::new();
    static AUTH_HDR_RE: OnceLock<Option<Regex>> = OnceLock::new();

    let mut out = msg.to_string();

    // Sort explicit secrets longest-first so shorter tokens cannot leave partial leaks
    let mut sorted_secrets: Vec<&str> = secrets
        .iter()
        .copied()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    sorted_secrets.sort_by_key(|b| std::cmp::Reverse(b.len()));
    for secret in sorted_secrets {
        if out.contains(secret) {
            out = out.replace(secret, "[REDACTED]");
        }
    }

    if let Some(re) = URL_RE
        .get_or_init(|| Regex::new(r#"https?://[^\s'"()<>]+"#).ok())
        .as_ref()
    {
        out = re.replace_all(&out, "[REDACTED_URL]").into_owned();
    }
    if let Some(re) = CRED_RE
        .get_or_init(|| Regex::new(r#"[A-Za-z0-9_.+-]+:[^@\s'"]+@[^\s'"/]+"#).ok())
        .as_ref()
    {
        out = re.replace_all(&out, "[REDACTED_CRED]").into_owned();
    }
    if let Some(re) = IPV4_RE
        .get_or_init(|| Regex::new(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d{1,5})?\b").ok())
        .as_ref()
    {
        out = re.replace_all(&out, "[REDACTED_HOST]").into_owned();
    }
    if let Some(re) = QUERY_SECRET_RE
        .get_or_init(|| Regex::new(r#"(?i)(?:password|user|token|secret|key)=[^&\s'"]+"#).ok())
        .as_ref()
    {
        out = re.replace_all(&out, "[REDACTED_AUTH]").into_owned();
    }
    if let Some(re) = AUTH_HDR_RE
        .get_or_init(|| Regex::new(r"(?i)authorization\s*:\s*[^\r\n]+").ok())
        .as_ref()
    {
        out = re.replace_all(&out, "[REDACTED_AUTH]").into_owned();
    }

    out
}

/// Ensure `?readonly=1` is forcibly attached to the ClickHouse HTTP URL, stripping any
/// caller-supplied `readonly=` query parameter so read-only enforcement cannot be bypassed.
pub fn ensure_readonly_url(raw_url: &str) -> Result<String, DataError> {
    let trimmed = raw_url.trim();
    if !(trimmed.starts_with("http://") || trimmed.starts_with("https://")) {
        return Err(DataError::Contract {
            detail: "ClickHouse URL must start with http:// or https://".into(),
        });
    }
    let (base, query_opt) = match trimmed.split_once('?') {
        Some((b, q)) => (b.trim_end_matches('/'), Some(q)),
        None => (trimmed.trim_end_matches('/'), None),
    };
    let mut kept_params: Vec<&str> = Vec::new();
    if let Some(q) = query_opt {
        for pair in q.split('&') {
            if pair.is_empty() {
                continue;
            }
            let key = pair.split('=').next().unwrap_or("");
            if key.eq_ignore_ascii_case("readonly") {
                continue;
            }
            kept_params.push(pair);
        }
    }
    kept_params.push("readonly=1");
    Ok(format!("{base}/?{}", kept_params.join("&")))
}

/// Decode raw Parquet payload bytes into a [`DataTable`].
pub fn read_parquet_bytes_to_table(payload: &[u8]) -> Result<DataTable, DataError> {
    if payload.is_empty() {
        return Ok(DataTable::empty());
    }
    let builder = ParquetRecordBatchReaderBuilder::try_new(Bytes::copy_from_slice(payload))
        .map_err(|e| DataError::Storage {
            stage: "dataspec.clickhouse".into(),
            reason: format!("failed to parse Parquet payload from ClickHouse: {e}"),
        })?;
    let reader = builder.build().map_err(|e| DataError::Storage {
        stage: "dataspec.clickhouse".into(),
        reason: format!("failed to build Parquet reader for ClickHouse payload: {e}"),
    })?;
    let mut tables: Vec<DataTable> = Vec::new();
    for batch_res in reader {
        let batch = batch_res.map_err(|e| DataError::Storage {
            stage: "dataspec.clickhouse".into(),
            reason: format!("failed to read Parquet record batch from ClickHouse: {e}"),
        })?;
        if batch.num_rows() > 0 {
            tables.push(DataTable::from_record_batch(&batch)?);
        }
    }
    if tables.is_empty() {
        return Ok(DataTable::empty());
    }
    DataTable::concat_tables(tables)
}

fn run_async_isolated<F, T>(fut: F) -> Result<T, DataError>
where
    F: std::future::Future<Output = Result<T, DataError>> + Send + 'static,
    T: Send + 'static,
{
    let exec = move || -> Result<T, DataError> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| DataError::Storage {
                stage: "dataspec.clickhouse".into(),
                reason: format!("failed to initialize async HTTP runtime: {e}"),
            })?;
        rt.block_on(fut)
    };

    if tokio::runtime::Handle::try_current().is_ok() {
        std::thread::spawn(exec)
            .join()
            .map_err(|_| DataError::Storage {
                stage: "dataspec.clickhouse".into(),
                reason: "ClickHouse HTTP worker thread terminated unexpectedly".into(),
            })?
    } else {
        exec()
    }
}

fn execute_http_post(
    endpoint: String,
    sql: String,
    user: Option<String>,
    password: Option<String>,
    timeout_secs: u64,
    secrets: Vec<String>,
) -> Result<Vec<u8>, DataError> {
    let timeout_secs = timeout_secs.max(1);
    let connect_timeout_secs = timeout_secs.min(MAX_CH_CONNECT_TIMEOUT_SECS);
    run_async_isolated(async move {
        let secret_refs: Vec<&str> = secrets.iter().map(String::as_str).collect();
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(connect_timeout_secs))
            .timeout(Duration::from_secs(timeout_secs))
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|e| DataError::Storage {
                stage: "dataspec.clickhouse".into(),
                reason: redact_sensitive(
                    &format!("failed to build HTTP client: {e}"),
                    &secret_refs,
                ),
            })?;

        let mut req = client.post(&endpoint).body(sql);
        if let Some(ref u) = user
            && !u.is_empty()
        {
            req = req.basic_auth(u, password.as_deref());
        }

        let mut resp = req.send().await.map_err(|e| DataError::Storage {
            stage: "dataspec.clickhouse".into(),
            reason: redact_sensitive(
                &format!("ClickHouse HTTP request failed: {e}"),
                &secret_refs,
            ),
        })?;
        let status = resp.status();
        if !status.is_success() {
            let mut err_body = Vec::new();
            while let Some(chunk) = resp.chunk().await.map_err(|e| DataError::Storage {
                stage: "dataspec.clickhouse".into(),
                reason: redact_sensitive(
                    &format!("failed to read ClickHouse HTTP error body: {e}"),
                    &secret_refs,
                ),
            })? {
                let remaining = MAX_CH_ERROR_BODY_BYTES.saturating_sub(err_body.len());
                if remaining == 0 {
                    break;
                }
                let take = chunk.len().min(remaining);
                err_body.extend_from_slice(&chunk[..take]);
                if err_body.len() >= MAX_CH_ERROR_BODY_BYTES {
                    break;
                }
            }
            let err_snippet = String::from_utf8_lossy(&err_body);
            let truncated: String = err_snippet.chars().take(512).collect();
            return Err(DataError::Storage {
                stage: "dataspec.clickhouse".into(),
                reason: redact_sensitive(
                    &format!("ClickHouse HTTP status {status}: {truncated}"),
                    &secret_refs,
                ),
            });
        }

        if let Some(content_len) = resp.content_length()
            && content_len > MAX_CLICKHOUSE_RESPONSE_BYTES as u64
        {
            return Err(DataError::ResourceLimit {
                detail: format!(
                    "ClickHouse HTTP response Content-Length {content_len} bytes exceeds {MAX_CLICKHOUSE_RESPONSE_BYTES}-byte cap"
                ),
            });
        }
        let mut body = Vec::new();
        while let Some(chunk) = resp.chunk().await.map_err(|e| DataError::Storage {
            stage: "dataspec.clickhouse".into(),
            reason: redact_sensitive(
                &format!("failed to read ClickHouse HTTP response body: {e}"),
                &secret_refs,
            ),
        })? {
            if body.len().saturating_add(chunk.len()) > MAX_CLICKHOUSE_RESPONSE_BYTES {
                return Err(DataError::ResourceLimit {
                    detail: format!(
                        "ClickHouse HTTP response body exceeded {MAX_CLICKHOUSE_RESPONSE_BYTES}-byte cap"
                    ),
                });
            }
            body.extend_from_slice(&chunk);
        }
        Ok(body)
    })
}

fn probe_date_column_format(
    endpoint: &str,
    qualified_table: &str,
    date_col: &str,
    user: Option<&str>,
    password: Option<&str>,
    timeout_secs: u64,
    secrets: &[String],
) -> Result<ClickHouseDateFormat, DataError> {
    validate_ch_table_ident(qualified_table)?;
    validate_ch_ident(date_col, "date_col")?;
    let probe_sql = format!("DESCRIBE TABLE {qualified_table} FORMAT TabSeparated");
    let raw = execute_http_post(
        endpoint.to_string(),
        probe_sql,
        user.map(str::to_string),
        password.map(str::to_string),
        timeout_secs,
        secrets.to_vec(),
    )?;
    let text = String::from_utf8_lossy(&raw);
    for line in text.lines() {
        let mut cols = line.split('\t');
        let Some(name) = cols.next() else {
            continue;
        };
        if name.trim() == date_col
            && let Some(ch_type) = cols.next()
        {
            return ClickHouseDateFormat::infer_from_ch_type(ch_type);
        }
    }
    Err(DataError::Contract {
        detail: format!(
            "ClickHouse DESCRIBE TABLE did not report column {date_col:?} for {qualified_table:?}"
        ),
    })
}

fn extract_host_secret(raw_url: &str) -> Option<String> {
    let after_scheme = raw_url
        .split_once("://")
        .map(|(_, rest)| rest)
        .unwrap_or(raw_url);
    let authority = after_scheme.split(['/', '?', '#']).next()?;
    let host_port = authority
        .rsplit_once('@')
        .map(|(_, hp)| hp)
        .unwrap_or(authority);
    let host = host_port.split(':').next().unwrap_or(host_port).trim();
    (!host.is_empty()).then(|| host.to_string())
}

fn resolve_cache_dir_with_env<F>(spec: &ClickHouseTableSpec, env_lookup: &F) -> Option<PathBuf>
where
    F: Fn(&str) -> Option<String>,
{
    spec.cache_dir.clone().or_else(|| {
        env_lookup(DEFAULT_CH_CACHE_DIR_ENV)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
    })
}

fn write_cache_bytes_atomic(cache_dir: &std::path::Path, cache_key: &str, payload: &[u8]) {
    if payload.is_empty() {
        return;
    }
    let final_path = cache_dir.join(format!("ch_{cache_key}.parquet"));
    let _ = crate::storage::fs_read::write_bytes_atomic(
        &final_path,
        &format!("ch_{cache_key}"),
        payload,
        "dataspec.clickhouse",
    );
}

/// AF-151: Strictly verify that a decoded ClickHouse table contains no rows beyond `cutoff`.
///
/// Fails closed with [`DataError::VisibilityBreach`] if the table is non-empty and either lacks
/// `date_col` or contains any valid date strictly greater than `cutoff`.
fn verify_table_cutoff_strict(
    table: &DataTable,
    date_col: &str,
    cutoff: NaiveDate,
) -> Result<(), DataError> {
    if table.is_empty() {
        return Ok(());
    }
    let Some(col) = table.column(date_col) else {
        return Err(DataError::VisibilityBreach {
            reason: format!(
                "ClickHouse response missing date column {date_col:?}; cannot verify cutoff <= {cutoff}"
            ),
        });
    };
    let (days, valid) = col.to_date32();
    let cutoff_days = naive_date_to_epoch_days(cutoff);
    let mut max_breach_day: Option<i32> = None;
    let mut invalid_date_rows: usize = 0;
    for (&day, &v) in days.iter().zip(valid.iter()) {
        if v == 0 {
            invalid_date_rows += 1;
        } else if day > cutoff_days {
            max_breach_day = Some(max_breach_day.map_or(day, |prev| prev.max(day)));
        }
    }
    if let Some(max_day) = max_breach_day {
        let max_date_str = epoch_days_to_naive_date(max_day)
            .map(|d| d.format("%Y-%m-%d").to_string())
            .unwrap_or_else(|| format!("epoch_days({max_day})"));
        return Err(DataError::VisibilityBreach {
            reason: format!(
                "ClickHouse response violated cutoff {cutoff}: observed post-cutoff date {max_date_str} in column {date_col:?} (refusing to cache or load OOS rows)"
            ),
        });
    }
    if invalid_date_rows > 0 {
        return Err(DataError::VisibilityBreach {
            reason: format!(
                "ClickHouse response contained {invalid_date_rows} NULL/unparseable date row(s) in column {date_col:?}; cannot verify cutoff <= {cutoff} (refusing to cache or load unverifiable rows)"
            ),
        });
    }
    Ok(())
}

fn filter_table_date_bounds_local(
    table: DataTable,
    date_col: &str,
    min_date: Option<NaiveDate>,
    cutoff: Option<NaiveDate>,
) -> DataTable {
    let Some(col) = table.column(date_col) else {
        return table;
    };
    let (days, valid) = col.to_date32();
    let lo = min_date.map(naive_date_to_epoch_days);
    let hi = cutoff.map(naive_date_to_epoch_days);
    let mut keep = Vec::with_capacity(days.len());
    let mut all_keep = true;
    for (&day, &v) in days.iter().zip(valid.iter()) {
        let ok = v != 0 && lo.is_none_or(|m| day >= m) && hi.is_none_or(|c| day <= c);
        if !ok {
            all_keep = false;
        }
        keep.push(ok);
    }
    if all_keep {
        table
    } else {
        table.filter_mask(&keep)
    }
}

/// Load a [`DataTable`] from a declarative read-only [`ClickHouseTableSpec`], enforcing
/// `?readonly=1`, native date bound pushdown, optional local Parquet disk caching, and
/// complete credential/host redaction on errors.
pub fn load_clickhouse_table(
    spec: &ClickHouseTableSpec,
    key_col: &str,
    date_col: Option<&str>,
    cutoff: Option<NaiveDate>,
    min_date: Option<NaiveDate>,
) -> Result<DataTable, DataError> {
    load_clickhouse_table_with_env(spec, key_col, date_col, cutoff, min_date, |k| {
        std::env::var(k).ok()
    })
}

/// Environment-injectable variant of [`load_clickhouse_table`] (enables zero-`unsafe`,
/// thread-safe offline mock-server testing without mutating process-global env vars).
pub fn load_clickhouse_table_with_env<F>(
    spec: &ClickHouseTableSpec,
    key_col: &str,
    date_col: Option<&str>,
    cutoff: Option<NaiveDate>,
    min_date: Option<NaiveDate>,
    env_lookup: F,
) -> Result<DataTable, DataError>
where
    F: Fn(&str) -> Option<String>,
{
    spec.validate()?;
    let eff_date_col = date_col.map(str::trim).filter(|s| !s.is_empty());
    let eff_key_col = (!key_col.trim().is_empty()).then_some(key_col.trim());

    let cache_dir = resolve_cache_dir_with_env(spec, &env_lookup);
    let cache_key = compute_clickhouse_cache_key(spec, eff_key_col, eff_date_col, min_date, cutoff);

    // 1) Local Parquet disk cache lookup (offline-friendly, credential-free cache key)
    if let Some(ref dir) = cache_dir {
        let cached_path = dir.join(format!("ch_{cache_key}.parquet"));
        if let Some(bytes) = crate::storage::fs_read::read_regular_nofollow_opt(
            &cached_path,
            MAX_CLICKHOUSE_RESPONSE_BYTES,
        )? {
            let mut tbl = read_parquet_bytes_to_table(&bytes)?;
            if let (Some(dc), Some(c)) = (eff_date_col, cutoff) {
                verify_table_cutoff_strict(&tbl, dc, c)?;
            }
            if let Some(dc) = eff_date_col
                && min_date.is_some()
                && !tbl.is_empty()
            {
                tbl = filter_table_date_bounds_local(tbl, dc, min_date, cutoff);
            }
            return Ok(tbl);
        }
    }

    // 2) Resolve connection parameters exclusively from environment variables
    let raw_url = env_lookup(&spec.url_env)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| DataError::Contract {
            detail: format!(
                "ClickHouse URL environment variable {:?} is not set or empty",
                spec.url_env
            ),
        })?;
    let user = env_lookup(&spec.user_env)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let password = env_lookup(&spec.password_env);
    let database = env_lookup(&spec.database_env)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let mut secrets: Vec<String> = vec![raw_url.clone()];
    if let Some(host) = extract_host_secret(&raw_url) {
        secrets.push(host);
    }
    if let Some(ref u) = user {
        secrets.push(u.clone());
    }
    if let Some(ref p) = password
        && !p.is_empty()
    {
        secrets.push(p.clone());
    }

    let endpoint = ensure_readonly_url(&raw_url)?;
    let qualified_table = resolve_qualified_table(spec, database.as_deref())?;

    // 3) Resolve native date format (probe via readonly DESCRIBE TABLE when "auto"/None)
    let resolved_date_format = if let Some(dc) = eff_date_col
        && (cutoff.is_some() || min_date.is_some())
    {
        match ClickHouseDateFormat::parse_opt(spec.date_format.as_deref())? {
            Some(fmt) => Some(fmt),
            None => Some(probe_date_column_format(
                &endpoint,
                &qualified_table,
                dc,
                user.as_deref(),
                password.as_deref(),
                spec.timeout_secs,
                &secrets,
            )?),
        }
    } else {
        ClickHouseDateFormat::parse_opt(spec.date_format.as_deref())?
    };

    // 4) Build validated declarative SQL and execute read-only HTTP request
    let sql = build_clickhouse_select_sql(
        spec,
        database.as_deref(),
        eff_key_col,
        eff_date_col,
        resolved_date_format,
        cutoff,
        min_date,
    )?;

    let body = execute_http_post(endpoint, sql, user, password, spec.timeout_secs, secrets)?;

    // 5) Decode Arrow/Parquet directly into DataTable
    let mut table = read_parquet_bytes_to_table(&body)?;

    // 6) AF-151: Strictly verify post-query cutoff BEFORE writing local Parquet cache
    //    so a misconfigured or leaky server can never poison the cache or leak OOS rows.
    if let (Some(dc), Some(c)) = (eff_date_col, cutoff) {
        verify_table_cutoff_strict(&table, dc, c)?;
    }

    // 7) Atomically persist local Parquet cache (temp file + rename)
    if let Some(ref dir) = cache_dir {
        write_cache_bytes_atomic(dir, &cache_key, &body);
    }

    // 8) Local lower-bound defense-in-depth when min_date is specified
    if let Some(dc) = eff_date_col
        && min_date.is_some()
        && !table.is_empty()
    {
        table = filter_table_date_bounds_local(table, dc, min_date, cutoff);
    }

    Ok(table)
}
