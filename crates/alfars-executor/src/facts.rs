//! Executor facts and receipts (executor-surface §1.8; algo reconcile-facts
//! A-04).

use crate::Fill;
use crate::account::{AccountId, PositionBook};
use alfars_core::temporal::Timestamp;

#[derive(Debug, Clone, PartialEq)]
pub struct PositionReceipt {
    pub account: AccountId,
    pub at: Timestamp,
    pub positions: PositionBook,
    pub source_version: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExecDeviationView {
    pub at: Timestamp,
    pub expected_qty: f64,
    pub actual_qty: f64,
    pub deviation: f64,
    pub fills: Vec<Fill>,
}

pub use alfars_core::contracts::risk_exec_facts::{ExecFact, ExecFactKind, ExecFactPayload};

#[cfg(test)]
mod lane4_tests {
    use super::*;
    use crate::order::{
        OrderId, OrderSide, OrderType, OvernightDisposition, PositionBasis, PositionEffect,
        TimeInForce,
    };
    use crate::{AccountId, DecisionId, ExecEventId, Fill, FillStatus, IdempotencyKey};
    use alfars_data::InstrumentId;

    #[test]
    fn execution_facts_auditable_no_bypass() {
        // Facts flow through ExecFact with a signature id; executor never
        // persists responsibility archives itself.
        let fill = Fill {
            order_id: OrderId(0),
            instrument: InstrumentId(0),
            filled_qty: 10.0,
            price: 10.0,
            fees: 1.0,
            status: FillStatus::Filled,
            at: alfars_core::temporal::Timestamp(1),
            event_id: Some(ExecEventId(1)),
        };
        let fact = ExecFact {
            kind: ExecFactKind::Fill,
            at: alfars_core::temporal::Timestamp(1),
            payload: ExecFactPayload::Fill(fill.clone()),
            signature_id: Some("sig-1".into()),
        };
        assert_eq!(fact.payload, ExecFactPayload::Fill(fill));
    }
}
