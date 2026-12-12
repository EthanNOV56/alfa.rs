//! Passive declarative, asset-agnostic FactorWarehouse JSON catalog registry
//! (ADR-018 Stage 2 — orthogonal core leaf above `types`).
//!
//! Owns durable factor-catalog persistence, canonical SHA-256 identity digests
//! (via L0a `Sha256Sink`), AST synonym alias deduplication, fail-closed
//! `WarehouseMode::{ResearchRw, ProductionRo}` isolation, passive BH/BY-FDR &
//! statistical-power policy revision (via clean core L2 `alfars-diag`), and
//! atomic JSON publication (via clean core L1 `alfars-persistence`).
//!
//! Strictly passive: zero market-data access, zero compute batch runners,
//! zero `chrono`, zero `sha2`, zero `parking_lot`, zero HTML/Markdown UI rendering.

mod eval;
mod queries;
mod store;
mod types;

pub use eval::{
    compute_fdr_map, estimate_power_status, evaluate_alpha_rejections, evaluate_context_rejections,
    has_overlapping_tested_window, transition_lifecycle,
};
pub use store::DeclarativeFactorWarehouse;
pub use types::{
    AlphaAttemptRecord, DeclarativeAliasRecord, DeclarativeCandidateInput, DeclarativeDisposition,
    DeclarativeFactorBatchReport, DeclarativeFactorHistory, DeclarativeFactorPage,
    DeclarativeFactorRecord, DeclarativeFamilyPolicy, DeclarativeFreshness, DeclarativeLifecycle,
    DeclarativeOosVerdict, DeclarativePowerStatus, DeclarativeReservation,
    DeclarativeWarehouseConfig, DeclarativeWarehouseError, DeclarativeWarehouseState,
    DeclarativeWarehouseSummary, DistributionSummaryPayload, FactorRole, IcDecayHorizonStats,
    NearestPeerEntry, PersistedCorrMatrixView, PersistedCorrSnapshot, QuantileBucketStats,
    QuantileProfilePayload, YearlyIcStats,
};
