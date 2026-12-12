//! Durable Factor Warehouse passive research artifact registry plane (L3 Depth-1).
//!
//! Strictly acyclic core module DAG (`types`, `fs_adapter`, `parquet_io`,
//! `query_index`, `store`, `checkpoint`, `promotion`, `retention`, `declarative`) plus
//! policy-quarantined `legacy::{execution_storage, w2_diag}` (`["alfars-lab"]`
//! allowlist only). Zero direct `datafusion`/`tokio`/`reqwest`, zero `sha2`,
//! zero `parking_lot`, physical Research (`ResearchRw`) / Production
//! (`ProductionRo`) isolation.
//!
//! Factor and hypothesis-family lifecycle decision ledgers & deterministic replay
//! are owned by L3 Depth-0 `alfars-audit::factor_decision` (ADR-017).

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

pub mod checkpoint;
pub mod declarative;
pub(crate) mod fs_adapter;
pub mod legacy;
pub(crate) mod parquet_io;
pub mod promotion;
pub(crate) mod query_index;
pub mod retention;
pub mod store;
pub mod types;

pub use alfars_contracts::domain_ids::diag::{
    CohortId, FamilyPolicyId, HypothesisAttemptId, HypothesisFamilyId, MultipleTestingSnapshotId,
    OutOfSampleLedgerEntryId,
};
pub use alfars_contracts::domain_ids::warehouse::{
    CanonicalFactorValueInput, CanonicalMissingReason, FactorValueContentId, FactorValueId,
    PerformanceSnapshotId, WarehouseArtifactId, WarehouseBatchId, WarehouseForeignId,
};
pub use alfars_contracts::governance::artifact_closure::{
    ArtifactClosure, ArtifactClosureId, ArtifactClosureInput, ArtifactKind, ClosureError,
    PromotionBinding, PromotionReceipt, WarehouseMode,
};
pub use checkpoint::{WarehouseCheckpoint, WarehouseCheckpointLease};
pub use declarative::{
    AlphaAttemptRecord, DeclarativeAliasRecord, DeclarativeCandidateInput, DeclarativeDisposition,
    DeclarativeFactorBatchReport, DeclarativeFactorHistory, DeclarativeFactorPage,
    DeclarativeFactorRecord, DeclarativeFactorWarehouse, DeclarativeFamilyPolicy,
    DeclarativeFreshness, DeclarativeLifecycle, DeclarativeOosVerdict, DeclarativePowerStatus,
    DeclarativeReservation, DeclarativeWarehouseConfig, DeclarativeWarehouseError,
    DeclarativeWarehouseState, DeclarativeWarehouseSummary, DistributionSummaryPayload, FactorRole,
    IcDecayHorizonStats, NearestPeerEntry, PersistedCorrMatrixView, PersistedCorrSnapshot,
    QuantileBucketStats, QuantileProfilePayload, YearlyIcStats, compute_fdr_map,
    estimate_power_status, evaluate_alpha_rejections, evaluate_context_rejections,
    has_overlapping_tested_window, transition_lifecycle,
};
pub use parquet_io::WarehouseArtifactReader;
pub use promotion::{
    admit_promoted_closure, closure_persistence_key, open_durable_checkpoint_store,
    open_promotion_audit_engine, promote_closure,
};
pub use retention::{BlobRetentionPolicy, ResearchBlobPin, WarehouseBlobSweepOutcome};
pub use store::{
    FactorWarehouseStore, FactorWarehouseView, PreparedArtifact, PreparedWarehouseBatch,
    WarehouseAuthorityLease, WarehouseOrphanAuditSession,
};
pub use types::{
    ARTIFACT_CHUNK_BYTES, ARTIFACT_STORAGE_FORMAT, ArtifactWriteContext,
    AttemptNonEvaluationReason, AttemptPValue, BytesArtifactEncoder, CanonicalArtifactEncoder,
    FactorValueManifest, FactorWarehouseConfig, FalseDiscoveryRateMethod, FamilyQueryIndexCursor,
    FamilyQueryIndexEntry, FamilyQueryIndexKind, FamilyQueryIndexNode, FamilyQueryIndexPage,
    FamilyQueryIndexValue, MultipleTestingTrigger, NamespaceHeadRecord, OutOfSampleVerdict,
    PerformanceSnapshot, PowerNotEvaluatedReason, PowerStatus, PreparedFamilyProjectionDelta,
    StablePanelVersion, WAREHOUSE_FORMAT_VERSION, WarehouseArtifactChunk,
    WarehouseArtifactManifest, WarehouseBatch, WarehouseBatchCommit, WarehouseBatchDraft,
    WarehouseBatchTrigger, WarehouseCursor, WarehouseDependencyEdge, WarehouseEntityKind,
    WarehouseOrphanAuditPage, WarehouseOrphanBatchEntry, WarehouseOrphanBatchState,
    WarehouseOrphanObjectEntry, WarehouseOrphanObjectKind, WarehousePage, WarehousePayloadRef,
    WarehouseQuery, WarehouseQueryRoots, WarehouseRow, warehouse_id_error,
};
