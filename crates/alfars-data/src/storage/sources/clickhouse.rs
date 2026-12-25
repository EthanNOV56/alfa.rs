//! Pure-Rust read-only ClickHouse HTTP source adapter for `DataSpec` (L1, AF-147).
//!
//! Thin facade re-exporting declarative specs/validators from [`spec`] and
//! read-only HTTP transport/caching from [`http`].

mod http;
pub mod rollup;
pub(crate) mod spec;

pub use http::{
    build_clickhouse_select_sql, compute_clickhouse_cache_key, ensure_readonly_url,
    load_clickhouse_table, load_clickhouse_table_with_env, read_parquet_bytes_to_table,
    redact_sensitive, resolve_qualified_table,
};
pub use rollup::{
    ClickHouseTimeFormat, compute_clickhouse_rollup_cache_key, split_date_range_by_year,
    try_compile_clickhouse_rollup_sql, try_load_clickhouse_rollup_with_env,
};
pub use spec::{
    ClickHouseDateFormat, ClickHouseTableSpec, DEFAULT_CH_CACHE_DIR_ENV, DEFAULT_CH_DATABASE_ENV,
    DEFAULT_CH_PASSWORD_ENV, DEFAULT_CH_TIMEOUT_SECS, DEFAULT_CH_URL_ENV, DEFAULT_CH_USER_ENV,
    validate_ch_ident, validate_ch_table_ident, validate_ch_where_clause,
};
