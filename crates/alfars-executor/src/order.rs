//! Order model and order manager (executor-surface §1.2; algo order-state).

use crate::Fill;
use crate::account::AccountId;
use crate::error::ExecError;
use alfars_core::ids::InstrumentId;
use alfars_core::time::{Duration, Timestamp};
use std::collections::HashMap;

pub use alfars_contracts::trading::exec::{OrderId, OrderSide};

pub use alfars_contracts::governance::risk_exec_facts::{
    DeliveryMonthRule, ExpiryRule, LegGroup, LockStatus, LotSource, Order, OrderDisposition,
    OrderInit, OrderStatus, OrderType, OrderVersion, OvernightDisposition, PositionBasis,
    PositionEffect, TimeInForce, TriggerCondition, TriggerSpec, TriggerType,
};

#[derive(Debug, Clone, PartialEq)]
pub struct CancelReplaceRequest {
    pub order: OrderId,
    pub new_qty: Option<f64>,
    pub new_price: Option<f64>,
    pub new_ttl: Option<Duration>,
    pub version: OrderVersion,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct InFlightView {
    pub at: Timestamp,
    pub filled: Vec<Fill>,
    pub in_flight: Vec<Order>,
    pub net_intent: Vec<(InstrumentId, f64)>,
}

pub struct OrderManager {
    orders: HashMap<OrderId, Order>,
    fills: Vec<Fill>,
    next_id: u64,
}

impl OrderManager {
    pub fn new() -> Self {
        Self {
            orders: HashMap::new(),
            fills: Vec::new(),
            next_id: 0,
        }
    }

    pub fn submit(&mut self, order: &Order) -> Result<OrderId, ExecError> {
        let mut o = order.clone();
        o.status = OrderStatus::Submitted;
        o.updated_at = Timestamp(0);
        self.orders.insert(o.id, o);
        Ok(order.id)
    }

    pub fn cancel(&mut self, order: &OrderId, version: OrderVersion) -> Result<(), ExecError> {
        let o = self.orders.get_mut(order).ok_or(ExecError::UnknownOrder)?;
        if o.version != version {
            return Err(ExecError::Internal("version mismatch".into()));
        }
        o.status = OrderStatus::Cancelled;
        o.version.0 += 1;
        Ok(())
    }

    pub fn replace(&mut self, req: &CancelReplaceRequest) -> Result<OrderId, ExecError> {
        let old = self.orders.get(&req.order).ok_or(ExecError::UnknownOrder)?;
        if old.version != req.version {
            return Err(ExecError::Internal("version mismatch".into()));
        }
        let mut o = old.clone();
        o.id = OrderId(self.next_id);
        self.next_id += 1;
        if let Some(q) = req.new_qty {
            o.qty = q;
        }
        if let Some(p) = req.new_price {
            o.limit_price = Some(p);
        }
        o.status = OrderStatus::Submitted;
        o.version.0 += 1;
        self.orders.insert(o.id, o.clone());
        Ok(o.id)
    }

    pub fn on_venue_update(
        &mut self,
        update: &crate::broker::VenueOrderUpdate,
    ) -> Result<(), ExecError> {
        let o = self
            .orders
            .get_mut(&update.order)
            .ok_or(ExecError::UnknownOrder)?;
        o.status = update.status;
        o.version.0 += 1;
        self.fills.extend(update.fills.clone());
        Ok(())
    }

    pub fn order(&self, id: &OrderId) -> Option<&Order> {
        self.orders.get(id)
    }

    pub fn pending(&self) -> Vec<OrderId> {
        self.orders
            .iter()
            .filter(|(_, o)| {
                matches!(
                    o.status,
                    OrderStatus::Submitted
                        | OrderStatus::PartiallyFilled
                        | OrderStatus::PendingSubmit
                )
            })
            .map(|(id, _)| *id)
            .collect()
    }

    pub fn consistent_view(&self) -> InFlightView {
        let mut net: HashMap<InstrumentId, f64> = HashMap::new();
        let mut in_flight = Vec::new();
        for o in self.orders.values() {
            if matches!(
                o.status,
                OrderStatus::Submitted | OrderStatus::PartiallyFilled
            ) {
                *net.entry(o.instrument).or_insert(0.0) += o.signed_qty();
                in_flight.push(o.clone());
            }
        }
        InFlightView {
            at: Timestamp(0),
            filled: self.fills.clone(),
            in_flight,
            net_intent: net.into_iter().collect(),
        }
    }
}

impl Default for OrderManager {
    fn default() -> Self {
        Self::new()
    }
}

/// Atomicity rule for multi-leg orders: atomic=true rejects the whole group
/// when any leg is rejected (I-24).
#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
pub fn atomic_all_or_none(group: &LegGroup, rejected: &[OrderId]) -> bool {
    if !group.atomic {
        return false;
    }
    rejected.iter().any(|r| group.legs.contains(r))
}

#[cfg(test)]
mod lane4_tests {
    use super::*;
    use crate::DecisionId;
    use crate::algo::ScheduleToken;
    use alfars_core::time::Timestamp;

    fn base_order(id: u64) -> Order {
        Order::new(OrderInit {
            id: OrderId(id),
            account: AccountId(1),
            instrument: InstrumentId(0),
            side: OrderSide::Buy,
            effect: PositionEffect::Open,
            position_basis: Some(PositionBasis::Auto),
            qty: 10.0,
            order_type: OrderType::Market,
            time_in_force: TimeInForce::Day,
            delivery_month_rule: None,
            expiry_rule: None,
            overnight_disposition: OvernightDisposition::Carry,
            approval: None,
            leg_group: None,
            decision_id: DecisionId(1),
        })
    }

    #[test]
    fn order_position_basis_explicit() {
        let o = base_order(1);
        // Auto must be an explicit declaration, never a silent default: the
        // field is Option and its presence/absence is observable.
        assert_eq!(o.position_basis, Some(PositionBasis::Auto));
        let explicit = base_order(2);
        let mut explicit2 = explicit.clone();
        explicit2.position_basis = Some(PositionBasis::Today);
        assert_eq!(explicit2.position_basis, Some(PositionBasis::Today));
    }

    #[test]
    fn leg_group_atomic_all_or_none() {
        let g = LegGroup {
            group_id: OrderId(0),
            legs: vec![OrderId(1), OrderId(2)],
            atomic: true,
        };
        assert!(atomic_all_or_none(&g, &[OrderId(2)]));
        assert!(!atomic_all_or_none(&g, &[OrderId(9)]));
        let non_atomic = LegGroup {
            group_id: OrderId(0),
            legs: vec![OrderId(1), OrderId(2)],
            atomic: false,
        };
        assert!(!atomic_all_or_none(&non_atomic, &[OrderId(2)]));
    }

    #[test]
    fn overnight_disposition_explicit() {
        // No silent default: every order carries an explicit disposition.
        let o = base_order(3);
        assert!(matches!(
            o.overnight_disposition,
            OvernightDisposition::Carry
        ));
    }

    #[test]
    fn in_flight_view_consistent_snapshot() {
        let mut om = OrderManager::new();
        let o1 = base_order(1);
        let o2 = base_order(2);
        om.submit(&o1).unwrap();
        om.submit(&o2).unwrap();
        let v = om.consistent_view();
        assert_eq!(v.in_flight.len(), 2);
        assert_eq!(v.net_intent.iter().map(|(_, q)| *q).sum::<f64>(), 20.0);
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FreezeEntry {
    pub id: u64,
    pub account: AccountId,
    pub kind: FreezeKind,
    pub amount: f64,
    pub reason: String,
    pub order_id: Option<OrderId>,
    pub until: Option<Timestamp>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FreezeKind {
    Cash,
    Security,
    Margin,
}
