//! Multi-sleeve portfolio book aggregation, alignment, and target position planning.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]

mod align;
mod alloc;
mod deadzone;
mod delta;
mod error;
mod merge;
mod plan;
mod semantics;
mod t4;
mod t4_records;
mod t4_target;
mod target;
mod view;

pub use align::{AlignedBook, AlignmentBasis, align_basis, align_books};
pub use alloc::{
    AllocationRounding, AllocationRule, AttributionCaliber, CapitalBudget, RemainderRule,
    allocate_capital, assert_conservation, round_targets,
};
pub use deadzone::{DeadZoneRule, UnadjustedDecl, filter_deadzone};
pub use delta::{ParentTargetDelta, compute_parent_target_deltas, plan_rebalance_from_snapshot};
pub use error::PortfolioError;
pub use merge::{ConflictAction, MergeMode, MergeRule, NetInstruction, merge_net};
pub use plan::{
    CashEvent, ExecutionStep, OrderSide, RebalancePlan, SettlementTiming, chain_cash,
    plan_rebalance,
};
pub use semantics::{PositionSemantics, PriceTiming, SemanticsKind, normalize_positions};

pub use t4::{
    PortfolioAllocationDecl, PortfolioBookReconstructionDecl, PortfolioCostDecl,
    PortfolioExecutionId, PortfolioFillId, PortfolioMarkPolicy, PortfolioMarketChunkId,
    PortfolioMarketDataDecl, PortfolioMarketReplayId, PortfolioOrderId, PortfolioPreparationId,
    PortfolioPriceSnapshotId, PortfolioReconstructionSegmentDecl, PortfolioRuleSnapshotId,
    PortfolioRunId, PortfolioRunLimits, PortfolioRunRequest, PortfolioSizingSourceDecl,
    PortfolioSleeveInput, PortfolioT4Decl, PortfolioTargetId, PortfolioTargetSnapshot,
};
pub use t4::{
    PortfolioBookAction, PortfolioBookBinding, PortfolioBookBindingInit,
    PortfolioCommittedBookSource, PortfolioDateBinding, PortfolioTargetInputs,
    ResolvedPortfolioBook,
};
pub use t4_records::{
    PortfolioCancelReason, PortfolioDailySnapshot, PortfolioDependencyEdge,
    PortfolioDependencyRole, PortfolioExecutionRecord, PortfolioFillRecord,
    PortfolioOrderDisposition, PortfolioOrderRecord, PortfolioRejectReason, PortfolioResourcePlan,
    PortfolioRunRecord, PreparedPortfolioRun,
};
pub use t4_records::{
    PortfolioLotRecord, PortfolioPreparationRecord, PortfolioResourceInputs,
    PortfolioTargetPositionRecord,
};
pub use t4_target::{build_portfolio_target, project_long_only_weights};
pub use target::TargetPosition;
pub use view::{NetPositionView, aggregate};

#[cfg(test)]
mod tests;
