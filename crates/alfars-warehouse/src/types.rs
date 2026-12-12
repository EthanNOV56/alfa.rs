//! Pure core warehouse contracts, manifests, rows, batches, heads, query DTOs,
//! and the 5 core measurement enums (ADR-018 — pure leaf, zero internal deps).

mod batch;
mod manifests;
mod metrics;
mod query;

pub use batch::{
    NamespaceHeadRecord, PreparedFamilyProjectionDelta, WarehouseBatch, WarehouseBatchCommit,
    WarehouseBatchDraft, WarehouseBatchTrigger,
};
pub use manifests::{
    ArtifactWriteContext, BytesArtifactEncoder, CanonicalArtifactEncoder, FactorWarehouseConfig,
    WarehouseArtifactChunk, WarehouseArtifactManifest, WarehouseCheckpoint,
    WarehouseDependencyEdge, WarehouseEntityKind, WarehousePayloadRef, WarehouseRow,
};
pub(crate) use manifests::{operational_attempt, w2_payload_dispatch};
pub use metrics::{
    ARTIFACT_CHUNK_BYTES, ARTIFACT_STORAGE_FORMAT, AttemptNonEvaluationReason, AttemptPValue,
    FactorValueManifest, FalseDiscoveryRateMethod, MultipleTestingTrigger, OutOfSampleVerdict,
    PerformanceSnapshot, PowerNotEvaluatedReason, PowerStatus, StablePanelVersion,
    WAREHOUSE_FORMAT_VERSION, warehouse_id_error,
};
pub(crate) use metrics::{
    Canonical, QUERY_INDEX_FANOUT, QUERY_INDEX_SPLIT, content_path, fs_error, hex_digest,
    integrity, is_query_index_artifact, namespace_key, path_text,
    refuse_ungranted_execution_artifact, sha256_digest, validate_sha256_hex,
};
pub use query::{
    FamilyQueryIndexCursor, FamilyQueryIndexEntry, FamilyQueryIndexKind, FamilyQueryIndexNode,
    FamilyQueryIndexPage, FamilyQueryIndexValue, WarehouseCursor, WarehouseOrphanAuditPage,
    WarehouseOrphanBatchEntry, WarehouseOrphanBatchState, WarehouseOrphanObjectEntry,
    WarehouseOrphanObjectKind, WarehousePage, WarehouseQuery, WarehouseQueryRoots,
};
pub(crate) use query::{
    FamilyQueryIndexCursorInner, FamilyQueryIndexNodeEncoder, QueryIndexInsertResult,
    StoredQueryIndexNode, WarehouseCursorInner, WarehouseOrphanSnapshotEntry,
    WarehousePublicationGeneration, generic_row_index_entries, reachable_artifact_index_entries,
    validate_query_index_key, validate_query_index_seek_key, validate_query_index_value,
};

#[cfg(test)]
pub(crate) use query::canonical_empty_query_root;
