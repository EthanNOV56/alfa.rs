//! Shared cross-layer contract DTOs so all workspace crates remain strictly acyclic.

pub mod account_snapshot;
pub mod artifact_closure;
pub mod audit_ids;
pub mod corporate_actions;
pub mod data_views;
pub mod decision_facts;
pub mod diag_ids;
pub mod distributed_ids;
pub mod exec;
pub mod exec_decls;
pub mod expr_ids;
pub mod matrix;
pub mod opt_ids;
pub mod portfolio_t4;
pub mod prices;
pub mod risk_exec_facts;
pub mod signal;
pub mod strat_risk_ids;
pub mod warehouse_ids;

pub use account_snapshot::{AccountSnapshotError, PositionTier, TieredAccountSnapshot};
pub use artifact_closure::{
    ARTIFACT_CLOSURE_FORMAT_VERSION, ArtifactClosure, ArtifactClosureId, ArtifactClosureIdInputs,
    ArtifactClosureInput, ArtifactKind, ClosureError, PromotionBinding, PromotionReceipt,
    WarehouseMode,
};
pub use corporate_actions::{
    CorporateActionError, CorporateActionEvent, CorporateActionKind, ShareExchangeTerms,
};
pub use data_views::{
    BenchmarkWeightView, DailyReturnView, DailyStyleInputView, DailyStyleObservationsView,
    DailyStyleProjectionView, DataViewError, EffectiveChannelView, IndustryMembershipView,
    TerminationNoticeView,
};
pub use decision_facts::{
    BreakerVerdictFact, DecisionFact, RelaxCategory, RelaxDecisionFact, RiskInterventionFact,
};
pub use matrix::{AlignedMatrix, MatrixError, MatrixRole, MissingReason, TimeAxis};
pub use prices::PriceView;
pub use signal::{
    InfoSet, MappingShape, SignConvention, Signal, SignalArtifactRef, SignalCtx, SignalError,
    SignalHealth, SignalMapping, SignalValues,
};
