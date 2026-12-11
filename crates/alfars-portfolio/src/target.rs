//! Target position and rebalance plan data carriers.

pub use alfars_contracts::trading::exec::OrderSide;

use alfars_core::ids::InstrumentId;
use alfars_core::time::Timestamp;

use crate::error::PortfolioError;
use crate::semantics::PositionSemantics;

/// Target position with encapsulated identity/quantity accessors.
#[derive(Debug, Clone, PartialEq)]
pub struct TargetPosition {
    instrument: InstrumentId,
    quantity: f64,
    pub semantics: PositionSemantics,
    pub at: Timestamp,
    pub value: f64,
}

impl TargetPosition {
    #[must_use]
    pub const fn new(
        instrument: InstrumentId,
        quantity: f64,
        semantics: PositionSemantics,
        at: Timestamp,
        value: f64,
    ) -> Self {
        Self {
            instrument,
            quantity,
            semantics,
            at,
            value,
        }
    }

    #[must_use]
    pub const fn instrument(&self) -> &InstrumentId {
        &self.instrument
    }

    #[must_use]
    pub const fn quantity(&self) -> f64 {
        self.quantity
    }
}

/// Ordered single-instrument parent execution step within a [`RebalancePlan`].
#[derive(Debug, Clone, PartialEq)]
pub struct ExecutionStep {
    pub instrument: InstrumentId,
    pub side: OrderSide,
    pub quantity: f64,
}

/// Settlement availability timing for a [`CashEvent`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettlementTiming {
    T0,
    T1,
}

/// Cash-flow event attached to a [`RebalancePlan`].
#[derive(Debug, Clone, PartialEq)]
pub struct CashEvent {
    pub at: Timestamp,
    pub amount: f64,
    pub available_at: SettlementTiming,
}

/// Validated rebalance plan bundling target positions, execution sequence, and cash chain.
#[derive(Debug, Clone, PartialEq)]
pub struct RebalancePlan {
    targets: Vec<TargetPosition>,
    pub sequence: Vec<ExecutionStep>,
    pub cash_chain: Vec<CashEvent>,
}

impl RebalancePlan {
    /// Wrap non-empty target positions into a rebalance plan with empty `sequence` and `cash_chain`.
    ///
    /// Rejects empty `targets` with [`PortfolioError::InvalidInput`].
    pub fn new(targets: Vec<TargetPosition>) -> Result<Self, PortfolioError> {
        if targets.is_empty() {
            return Err(PortfolioError::InvalidInput {
                detail: "rebalance plan requires at least one target".into(),
            });
        }
        Ok(Self {
            targets,
            sequence: Vec::new(),
            cash_chain: Vec::new(),
        })
    }

    /// Crate-internal constructor used by `planning::plan_rebalance_from_snapshot`
    /// to assemble a cash-checked plan with populated `sequence` and `cash_chain`.
    pub(crate) fn from_parts(
        targets: Vec<TargetPosition>,
        sequence: Vec<ExecutionStep>,
        cash_chain: Vec<CashEvent>,
    ) -> Self {
        Self {
            targets,
            sequence,
            cash_chain,
        }
    }

    #[must_use]
    pub fn targets(&self) -> &[TargetPosition] {
        &self.targets
    }
}
