//! Synchronous Arrow/Parquet codecs for artifacts, query-index nodes, batches,
//! commits, and orphan snapshots (zero `tokio`, zero `sha2`).

mod orphan_snapshot;
mod reader;
mod writer;

pub(crate) use orphan_snapshot::{
    OrphanSnapshotWriter, decode_orphan_snapshot_batch, open_orphan_snapshot,
};
pub use reader::WarehouseArtifactReader;
pub(crate) use reader::{
    decode_query_index_storage, open_artifact_reader, read_batch_commit_parquet,
    read_batch_parquet, read_query_index_storage, read_query_leaf_entries,
    validate_artifact_storage, validate_explicit_parquet,
};
pub(crate) use writer::{
    write_artifact_parquet, write_batch_commit_parquet, write_batch_parquet,
    write_query_index_parquet,
};
