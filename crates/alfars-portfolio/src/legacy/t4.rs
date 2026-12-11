//! Quarantined CN-LOB T4 portfolio records, drained IDs, and target envelope wrappers.
//!
//! Allowlisted consumers (locked in `tools/policy.toml`):
//! `["alfars-executor", "alfars-lab", "alfars-py"]`.

use alfars_core::ids::InstrumentId;
use serde::{Deserialize, Serialize};

pub use alfars_contracts::legacy::portfolio_t4_dto::{
    PortfolioAllocationDecl, PortfolioBookAction, PortfolioBookBinding, PortfolioBookBindingInit,
    PortfolioBookReconstructionDecl, PortfolioCommittedBookSource, PortfolioCostDecl,
    PortfolioError as T4PortfolioError, PortfolioMarkPolicy, PortfolioMarketDataDecl,
    PortfolioMarketReplayId, PortfolioPriceSnapshotId, PortfolioReconstructionSegmentDecl,
    PortfolioRunLimits, PortfolioRunRequest, PortfolioSizingSourceDecl, PortfolioSleeveInput,
    PortfolioT4Decl, PortfolioTargetId, PortfolioTargetSnapshot,
};

pub mod records;
pub mod target;

pub use records::{
    PortfolioCancelReason, PortfolioDailySnapshot, PortfolioDependencyEdge,
    PortfolioDependencyRole, PortfolioExecutionRecord, PortfolioFillRecord, PortfolioLotRecord,
    PortfolioOrderDisposition, PortfolioOrderRecord, PortfolioPreparationRecord,
    PortfolioRejectReason, PortfolioResourceInputs, PortfolioResourcePlan, PortfolioRunRecord,
    PortfolioTargetPositionRecord, PreparedPortfolioRun,
};
pub use target::{build_portfolio_target, project_long_only_weights};

macro_rules! portfolio_id {
    ($name:ident) => {
        #[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(String);

        impl $name {
            #[must_use]
            pub fn as_str(&self) -> &str {
                &self.0
            }

            #[must_use]
            pub fn from_digest(value: String) -> Self {
                debug_assert!(value.len() == 64);
                Self(value)
            }
        }
    };
}

// Seven zero-`alfars-data` types drained out of `alfars_contracts::legacy::portfolio_t4_dto`.
portfolio_id!(PortfolioPreparationId);
portfolio_id!(PortfolioExecutionId);
portfolio_id!(PortfolioRunId);
portfolio_id!(PortfolioOrderId);
portfolio_id!(PortfolioFillId);
portfolio_id!(PortfolioRuleSnapshotId);

/// Resolved committed single-sleeve optimization book ready for T4 target construction.
#[derive(Debug, Clone)]
pub struct ResolvedPortfolioBook {
    pub binding: PortfolioBookBinding,
    pub instruments: Vec<InstrumentId>,
    pub weights: Vec<f64>,
}

impl ResolvedPortfolioBook {
    #[must_use]
    pub const fn new(
        binding: PortfolioBookBinding,
        instruments: Vec<InstrumentId>,
        weights: Vec<f64>,
    ) -> Self {
        Self {
            binding,
            instruments,
            weights,
        }
    }
}

impl From<crate::error::PortfolioError> for T4PortfolioError {
    fn from(error: crate::error::PortfolioError) -> Self {
        match error {
            crate::error::PortfolioError::InvalidInput { detail } => {
                Self::InvalidRequest { detail }
            }
            crate::error::PortfolioError::DuplicateInstrument { instrument } => {
                Self::MergeConflict { instrument }
            }
            crate::error::PortfolioError::ScheduleMismatch { detail } => {
                Self::SourceMismatch { detail }
            }
            crate::error::PortfolioError::PriceUnavailable { reason } => {
                Self::PriceUnavailable { reason }
            }
            crate::error::PortfolioError::BudgetMismatch { detail } => {
                Self::BudgetMismatch { detail }
            }
            crate::error::PortfolioError::ResourceLimit { detail } => {
                Self::ResourceLimit { detail }
            }
            crate::error::PortfolioError::Internal { reason } => Self::Internal { reason },
        }
    }
}
