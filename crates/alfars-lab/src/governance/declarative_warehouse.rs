//! Active Train-only batch runner, OOS/PIT firewall, and catalog renderers for
//! the declarative FactorWarehouse (`AF-107`, `AF-111`, `AF-112`).
//!
//! Passive JSON catalog storage, `WarehouseMode` isolation, SHA-256 identity
//! hashing, alias deduplication, passive policy revision, and all catalog DTOs
//! live in core `alfars_warehouse::declarative` (ADR-018 Stage 2).

mod batch;
mod canonical;

pub use super::warehouse_eval::{format_date_iso, render_catalog_html, render_catalog_markdown};
pub use alfars_warehouse::declarative::{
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
pub use batch::run_declarative_test_batch;
pub use canonical::{
    DeclarativeBatchOptions, corr_matrix_report, derive_canonical_factor_definition_id,
    export_declarative_catalog, export_declarative_catalog_to_path, run_declarative_revise_policy,
};
