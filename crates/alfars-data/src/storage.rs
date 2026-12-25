//! Domain 2: Read-only physical columnar I/O, physical Parquet truncation filter,
//! uniform read-only source adapters (`parquet`, `csv`, `clickhouse`, `tushare`),
//! immutable event/batch archive, in-memory store placeholder (Frozen Debt),
//! and startup configuration wiring.

pub mod archive;
pub mod config;
pub(crate) mod fs_read;
pub mod io;
pub mod parquet_filter;
pub mod parquet_rg;
pub mod sources;
pub mod store;

pub use archive::{Archive, DerivationDecl, apply_schema_map};
pub use config::{
    AssembledDataEnv, InstrumentSymbol, assemble, configured_tushare_dataset_root,
    credential_like_key, default_contract, from_config, load_config, parse_config,
};
pub use io::{
    FileStatEntry, ResolvedSourceFiles, fingerprint_source, load_calendar_dates, load_table_raw,
    read_table_ipc, read_table_parquet, resolve_source_files, resolve_source_files_with_meta,
    resolve_table_source_files, write_table_ipc, write_table_parquet,
};
pub use parquet_filter::{
    filter_calendar_parquet_physically, filter_parquet_physically,
    filter_parquet_physically_with_options,
};
pub use parquet_rg::{
    KeyedParquetRowGroupWriter, ParquetRowGroupKeyInfo, ParquetRowGroupWriteStats,
    ParquetRowGroupWriterConfig, inspect_parquet_row_group_keys, read_parquet_file_metadata_kv,
    read_parquet_row_groups_by_keys,
};
pub use sources::tushare::CodeChangeCatalog;
pub use store::Store;
