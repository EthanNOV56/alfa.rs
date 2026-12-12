//! Immutable, portable Data snapshots for distributed research mining (L1).
//!
//! Thin facade over [`types`] and [`builder`].

mod builder;
mod types;

pub(crate) use builder::MiningSnapshotEnvImpl;
pub use builder::{
    MiningDataMemberReader, MiningPortablePhase, MiningSnapshotMemberSource, MiningTaskDataView,
};
pub use types::{
    MiningDataSnapshotId, MiningDataSnapshotManifest, MiningDataSnapshotMember,
    MiningDataSnapshotRequest, MiningDateImage, MiningDateImageRole, MiningPortableDatasetDecl,
    MiningPortableDatasetDecoder, TUSHARE_HIVE_DAILY_DATASET_SHA256,
    TUSHARE_HIVE_DAILY_MAPPING_SHA256, TUSHARE_HIVE_DAILY_SCHEMA_SHA256,
};
