//! Read-only ClickHouse batch `DataSource` adapter and bounded `.env` reader (L1).

use crate::schema::types::*;
use alfars_core::time::{Date, DateRange, Timestamp};

// ---------------------------------------------------------------------------
// ClickHouse BatchPull (bars via .env).
// ---------------------------------------------------------------------------

#[cfg(test)]
fn log_clickhouse_error_category(site: &'static str, error: &::clickhouse::error::Error) {
    use ::clickhouse::error::Error;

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

mod ch_row_defs {
    use ::clickhouse;

    /// Typed projection of `stock_1d` (cr-057alpha batch 2): the CH schema
    /// (`DESCRIBE TABLE`, 20 columns) is the authoritative column set; `?fields`
    /// expands this struct, so the wire projection always matches it. Field order
    /// need not match the table (0.14 validation tolerates order mismatch).
    #[derive(Debug, clickhouse::Row, serde::Deserialize)]
    pub(super) struct Stock1dRow {
        pub(super) date: u16,    // CH Date = days since 1970-01-01
        pub(super) code: String, // LowCardinality(String) decodes transparently
        pub(super) open: f64,
        pub(super) high: f64,
        pub(super) low: f64,
        pub(super) close: f64,
        pub(super) adj_factor: f64,
        pub(super) vol: i64,
        pub(super) amount: f64,
        pub(super) pe: f64,
        pub(super) pe_ttm: f64,
        pub(super) pb: f64,
        pub(super) ps: f64,
        pub(super) ps_ttm: f64,
        pub(super) dv_ratio: f64,
        pub(super) dv_ttm: f64,
        pub(super) total_share: i64,
        pub(super) float_share: i64,
        pub(super) free_share: i64,
        #[serde(rename = "_version")] // CH DateTime64(3) = millis since epoch
        pub(super) version: i64,
    }
}
use ch_row_defs::Stock1dRow;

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
                TypedValue::Time(Timestamp::from_micros(
                    u64::try_from(self.version)
                        .unwrap_or(0)
                        .saturating_mul(1_000),
                )),
            ),
        ];
        TypedRawRow { values }
    }
}

pub struct ClickHouseBatchSource {
    id: SourceId,
    client: ::clickhouse::Client,
    // The clickhouse crate is async while the DataSource verbs are sync; no
    // shared runtime exists in the codebase, so the source owns a tokio
    // runtime and bridges with `block_on` (tokio = full, Cargo.toml).
    runtime: tokio::runtime::Runtime,
    pub(super) database: String,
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

impl ClickHouseBatchSource {
    /// Bounded metadata-only reference preflight. No observations or secrets
    /// leave this helper; discovery does not admit a new data source or schema.
    #[cfg(test)]
    pub fn reference_stock_catalog(&self) -> Result<Vec<(String, String, String)>, String> {
        use ::clickhouse;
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
                ::clickhouse::error::Error::Network(_) => "catalog_network_error".to_owned(),
                ::clickhouse::error::Error::TimedOut => "catalog_timeout".to_owned(),
                ::clickhouse::error::Error::SchemaMismatch(_) => {
                    "catalog_schema_mismatch".to_owned()
                }
                ::clickhouse::error::Error::InvalidColumnsHeader(_) => {
                    "catalog_invalid_columns_header".to_owned()
                }
                ::clickhouse::error::Error::BadResponse(message) => {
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
        let table = table.into();
        super::clickhouse::validate_ch_table_ident(&table)?;
        let host = env_or_dotenv("CLICKHOUSE_HOST").unwrap_or_else(|| "127.0.0.1".to_string());
        let port = env_or_dotenv("CLICKHOUSE_PORT").unwrap_or_else(|| "8123".to_string());
        let database =
            env_or_dotenv("CLICKHOUSE_DATABASE").unwrap_or_else(|| "default".to_string());
        let user = env_or_dotenv("CLICKHOUSE_USER").unwrap_or_else(|| "default".to_string());
        let password = env_or_dotenv("CLICKHOUSE_PASSWORD");
        validate_ch_host_port(&host, &port)?;
        super::clickhouse::validate_ch_ident(&database, "database")?;
        let client = build_clickhouse_batch_client(
            &host,
            &port,
            &database,
            &user,
            password.as_deref().unwrap_or_default(),
        );
        let runtime = tokio::runtime::Runtime::new().map_err(|e| DataError::Transport {
            source: id,
            reason: format!("tokio runtime init: {e}"),
        })?;
        Ok(Self {
            id,
            client,
            runtime,
            database,
            table,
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
    ) -> Result<Self, DataError> {
        if host.is_none() && port.is_none() && database.is_none() {
            return Ok(self);
        }
        let host = host.map(str::to_string).unwrap_or_else(|| {
            env_or_dotenv("CLICKHOUSE_HOST").unwrap_or_else(|| "127.0.0.1".to_string())
        });
        let port = port.map(str::to_string).unwrap_or_else(|| {
            env_or_dotenv("CLICKHOUSE_PORT").unwrap_or_else(|| "8123".to_string())
        });
        validate_ch_host_port(&host, &port)?;
        let user = env_or_dotenv("CLICKHOUSE_USER").unwrap_or_else(|| "default".to_string());
        let password = env_or_dotenv("CLICKHOUSE_PASSWORD");
        if let Some(db) = database {
            super::clickhouse::validate_ch_ident(db, "database")?;
            self.database = db.to_string();
        }
        self.client = build_clickhouse_batch_client(
            &host,
            &port,
            &self.database,
            &user,
            password.as_deref().unwrap_or_default(),
        );
        Ok(self)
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
        T: ::clickhouse::RowOwned + ::clickhouse::RowRead,
    {
        let client = self.client.clone();
        let sql = sql.to_string();
        let id = self.id;
        let timeout = std::time::Duration::from_secs(super::clickhouse::DEFAULT_CH_TIMEOUT_SECS);
        self.runtime.block_on(async move {
            tokio::time::timeout(timeout, async move {
                let mut cursor =
                    client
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
            .await
            .map_err(|_| DataError::Transport {
                source: id,
                reason: format!(
                    "ClickHouse query_rows timed out after {}s",
                    super::clickhouse::DEFAULT_CH_TIMEOUT_SECS
                ),
            })?
        })
    }

    fn query(
        &mut self,
        dataset: &DatasetHandle,
        window: Option<DateRange>,
        cursor: Option<&SyncCursor>,
    ) -> Result<RawBatch, DataError> {
        super::clickhouse::validate_ch_ident(&self.database, "database")?;
        super::clickhouse::validate_ch_table_ident(&self.table)?;
        let qualified_table = if self.table.contains('.') {
            self.table.clone()
        } else {
            format!("{}.{}", self.database, self.table)
        };
        let watermark = cursor.and_then(|c| match c.position {
            CursorPosition::TimeWatermark(t) => Some(t.micros()),
            _ => None,
        });
        // `?fields` expands to the Stock1dRow projection (the full stock_1d
        // column set); conditions bind values positionally in textual order.
        let mut sql = format!("SELECT ?fields FROM {qualified_table}");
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
                super::clickhouse::validate_ch_ident(col, "column")?;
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
        let timeout = std::time::Duration::from_secs(super::clickhouse::DEFAULT_CH_TIMEOUT_SECS);
        self.runtime.block_on(async move {
            tokio::time::timeout(timeout, async move {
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
            .await
            .map_err(|_| DataError::Transport {
                source: id,
                reason: format!(
                    "ClickHouse fetch_stock1d timed out after {}s",
                    super::clickhouse::DEFAULT_CH_TIMEOUT_SECS
                ),
            })?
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

    fn ack(&mut self, dataset: &DatasetHandle, cursor: &SyncCursor) -> Result<(), DataError> {
        self.cursors.insert(*dataset, cursor.clone());
        Ok(())
    }
}

const MAX_DOTENV_BYTES: usize = 64 * 1024;

fn validate_ch_host_port(host: &str, port: &str) -> Result<(), DataError> {
    if host.is_empty()
        || host.len() > 255
        || host.bytes().any(|b| {
            b.is_ascii_control()
                || b.is_ascii_whitespace()
                || matches!(b, b'/' | b'@' | b'?' | b'#')
        })
    {
        return Err(DataError::Contract {
            detail: format!("invalid ClickHouse host {host:?}"),
        });
    }
    let parsed_port: u16 = port.parse().map_err(|_| DataError::Contract {
        detail: format!("invalid ClickHouse port {port:?}: expected 1..=65535"),
    })?;
    if parsed_port == 0 {
        return Err(DataError::Contract {
            detail: "invalid ClickHouse port 0: expected 1..=65535".to_string(),
        });
    }
    Ok(())
}

fn build_clickhouse_batch_client(
    host: &str,
    port: &str,
    database: &str,
    user: &str,
    password: &str,
) -> ::clickhouse::Client {
    ::clickhouse::Client::default()
        .with_url(format!("http://{host}:{port}"))
        .with_database(database)
        .with_user(user)
        .with_password(password)
        .with_option("readonly", "1")
        // Explicit wire-format pin (cr-057alpha, review-3 N-14): the 0.14
        // API exposes the format only through this switch (no
        // `with_format` exists) — validation on ⇒
        // RowBinaryWithNamesAndTypes, off ⇒ RowBinary. Pinned explicitly
        // so crate default drift cannot silently change the wire format.
        .with_validation(true)
}

fn env_or_dotenv(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| read_dotenv_var(key))
}

fn read_dotenv_var(key: &str) -> Option<String> {
    let path = std::env::current_dir().ok()?.join(".env");
    let content =
        crate::storage::fs_read::read_regular_nofollow_string(&path, MAX_DOTENV_BYTES).ok()?;
    let prefix = format!("{key}=");
    for raw_line in content.lines() {
        let line = raw_line.trim_start();
        let line = if key == "CLICKHOUSE_PASSWORD" {
            line.strip_prefix("# ").unwrap_or(line)
        } else {
            if line.starts_with('#') {
                continue;
            }
            line
        };
        let line = line.strip_prefix("export ").unwrap_or(line).trim_start();
        if let Some(v) = line.strip_prefix(&prefix) {
            let v = v.trim().trim_matches('"').trim_matches('\'');
            if !v.is_empty() {
                return Some(v.to_string());
            }
        }
    }
    None
}
