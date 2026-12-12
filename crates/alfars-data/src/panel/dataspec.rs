//! Pure-Rust Stage-1 `DataSpec` engine (L1, zero PyO3, zero Polars, zero `unsafe`).
//!
//! Modular architecture (ADR-008):
//! - [`spec`]: Declarative specs (`DataSpec`, `UniverseSpec`, `TableSource`, PIT joins, `ForeignAsset`)
//! - [`table`]: Typed columnar `DataTable` & lossless Arrow `RecordBatch` round-tripping
//! - [`dsl`]: Stage-1 tabular DSL lexer/parser/AST & 45-op evaluator (FROZEN DEBT → L2 `alfars-expr`)
//! - [`assemble`]: Stage-1 primary assembly, causal `adj_factor` sanitization, warmup planning
//! - [`memory_env`]: In-memory `DataSpec` assembly and calendar/sidecar helpers
//! - Physical I/O, ClickHouse transport, and multi-table PIT alignment live in
//!   [`crate::storage::io`], [`crate::storage::sources::clickhouse`], and
//!   [`crate::panel::align`] respectively (explicitly re-exported below for `DataSpec` cohesion).

pub mod assemble;
pub mod dsl;
mod dsl_ops;
mod dsl_ops_window;
pub(in crate::panel) mod dsl_parse;
pub mod memory_env;
pub mod spec;
mod spec_joins;
pub(crate) mod spec_types;
pub mod table;
mod table_arrow;
mod table_types;

pub use crate::panel::align::{execute_joins, parse_contract_expiry_date};
pub use crate::storage::io::{
    FileStatEntry, ResolvedSourceFiles, fingerprint_source, load_calendar_dates, load_table_raw,
    read_table_ipc, read_table_parquet, resolve_source_files, resolve_source_files_with_meta,
    resolve_table_source_files, write_table_ipc, write_table_parquet,
};
pub use crate::storage::sources::clickhouse::{
    ClickHouseDateFormat, DEFAULT_CH_CACHE_DIR_ENV, DEFAULT_CH_DATABASE_ENV,
    DEFAULT_CH_PASSWORD_ENV, DEFAULT_CH_TIMEOUT_SECS, DEFAULT_CH_URL_ENV, DEFAULT_CH_USER_ENV,
    build_clickhouse_select_sql, compute_clickhouse_cache_key, ensure_readonly_url,
    load_clickhouse_table, load_clickhouse_table_with_env, read_parquet_bytes_to_table,
    redact_sensitive, resolve_qualified_table, validate_ch_ident, validate_ch_table_ident,
    validate_ch_where_clause,
};
pub use assemble::{
    AssembledDataSpec, CacheMetadata, Stage1Output, apply_post_derived_and_finalize,
    assemble_no_foreign, assemble_stage1_primary, collect_spec_fingerprints,
    collect_universe_chain_exprs, compute_dataspec_cache_key, compute_foreign_warmup_start,
    compute_lookback_start_date, compute_safe_primary_min_date, foreign_asset_needs_full_market,
    infer_foreign_asset_lookback_td, load_cached_table, read_cached_view, sanitize_adj_factor,
    slim_source_columns, write_cached_view_atomic,
};
pub use dsl::{
    DslAst, DslEvalContext, DslEvalResult, DslValueKind, LitVal, Token, TokenKind, ast_called_ops,
    ast_estimate_lookback_td, ast_max_ts_delay, ast_referenced_cols, estimate_expr_lookback_td,
    eval_dsl, eval_dsl_bool_mask, foreign_asset_output_columns, parse_dsl,
    partition_derived_expressions, tokenize_dsl,
};
pub use memory_env::{
    InMemoryEnvMeta, InMemoryEnvOptions, InMemoryTableSource, assemble_in_memory_env,
    build_bound_calendar_from_dates, fingerprint_data_table, left_join_sidecar_table,
    load_bound_calendar_from_path,
};
pub use spec::{
    AsofJoin, ClickHouseTableSpec, DataSpec, DateAsofJoin, EventAggJoin, EventAggOp,
    EventCountJoin, EventStateJoin, EventStateJoinSpec, EventStateTransition, EventTriggerJoin,
    ForeignAsset, FundamentalAsofJoin, FundamentalAsofJoinSpec, FundamentalDedupMode,
    FuturesRollJoin, FuturesRollJoinSpec, IntervalJoin, IntradayRollupJoin, IntradayRollupJoinSpec,
    JoinSpec, OptionSurfaceJoin, OptionSurfaceJoinSpec, SanitizeAdjFactor, SessionClock, SourceRef,
    StaticJoin, TableJoin, TableSource, UniverseSpec, normalize_fields_spec, normalize_path,
    parse_event_agg_expr, parse_hms_strict, path_to_posix, sha256_hex_prefix,
};
pub use table::{
    ColumnData, ColumnKind, DataTable, epoch_days_to_iso, epoch_days_to_naive_date,
    naive_date_to_epoch_days, naive_date_to_ymd_i64, naive_date_to_ymd_str, parse_date_i64,
    parse_date_literal_str, parse_date_str, unify_column_kinds,
};
