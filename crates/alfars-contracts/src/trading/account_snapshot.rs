//! Three-tier account snapshot contract (`PositionTier`, `TieredAccountSnapshot`)
//! distinguishing settled inventory, T+1 sellable inventory, and in-flight orders.
//!
//! Lives in L0b (`alfars-contracts`) so `alfars-portfolio` can plan parent-order deltas
//! against an account snapshot without depending on `alfars-executor`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::governance::risk_exec_facts::{
    AccountId, AccountSnapshot, LockStatus, Order, OrderStatus,
};
use crate::trading::exec::OrderSide;
use alfars_core::ids::InstrumentId;
use alfars_core::time::{Date, MarketTz, Timestamp};

/// Validation error on `PositionTier` / `TieredAccountSnapshot`.
#[derive(Debug, Clone, PartialEq)]
pub enum AccountSnapshotError {
    NonFiniteValue {
        field: &'static str,
    },
    NegativePendingQty {
        instrument: InstrumentId,
        field: &'static str,
        value: f64,
    },
    T1SellableExceedsSettled {
        instrument: InstrumentId,
        sellable_qty: f64,
        settled_qty: f64,
    },
    NegativeCash {
        field: &'static str,
        value: f64,
    },
}

impl fmt::Display for AccountSnapshotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteValue { field } => {
                write!(f, "account snapshot field `{field}` must be finite")
            }
            Self::NegativePendingQty {
                instrument,
                field,
                value,
            } => write!(
                f,
                "instrument {} has negative `{field}`: {value}",
                instrument.as_u64()
            ),
            Self::T1SellableExceedsSettled {
                instrument,
                sellable_qty,
                settled_qty,
            } => write!(
                f,
                "instrument {} violates T+1 sellable invariant: sellable_qty={sellable_qty}, settled_qty={settled_qty}",
                instrument.as_u64()
            ),
            Self::NegativeCash { field, value } => {
                write!(
                    f,
                    "account snapshot cash field `{field}` is negative: {value}"
                )
            }
        }
    }
}

impl std::error::Error for AccountSnapshotError {}

/// Three-tier per-instrument position view:
/// 1. `settled_qty`: booked inventory (may include T+0 buys locked under T+1)
/// 2. `sellable_qty`: unlocked, settled inventory legally sellable right now (`0 <= sellable_qty <= settled_qty` when long)
/// 3. `pending_buy_qty` / `pending_sell_qty`: active in-flight order quantities (`>= 0`)
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PositionTier {
    pub instrument: InstrumentId,
    pub settled_qty: f64,
    pub sellable_qty: f64,
    pub pending_buy_qty: f64,
    pub pending_sell_qty: f64,
}

impl PositionTier {
    pub fn new(
        instrument: InstrumentId,
        settled_qty: f64,
        sellable_qty: f64,
        pending_buy_qty: f64,
        pending_sell_qty: f64,
    ) -> Result<Self, AccountSnapshotError> {
        let tier = Self {
            instrument,
            settled_qty,
            sellable_qty,
            pending_buy_qty,
            pending_sell_qty,
        };
        tier.validate()?;
        Ok(tier)
    }

    pub fn validate(&self) -> Result<(), AccountSnapshotError> {
        if !self.settled_qty.is_finite() {
            return Err(AccountSnapshotError::NonFiniteValue {
                field: "settled_qty",
            });
        }
        if !self.sellable_qty.is_finite() {
            return Err(AccountSnapshotError::NonFiniteValue {
                field: "sellable_qty",
            });
        }
        if !self.pending_buy_qty.is_finite() {
            return Err(AccountSnapshotError::NonFiniteValue {
                field: "pending_buy_qty",
            });
        }
        if !self.pending_sell_qty.is_finite() {
            return Err(AccountSnapshotError::NonFiniteValue {
                field: "pending_sell_qty",
            });
        }
        if self.pending_buy_qty < 0.0 {
            return Err(AccountSnapshotError::NegativePendingQty {
                instrument: self.instrument,
                field: "pending_buy_qty",
                value: self.pending_buy_qty,
            });
        }
        if self.pending_sell_qty < 0.0 {
            return Err(AccountSnapshotError::NegativePendingQty {
                instrument: self.instrument,
                field: "pending_sell_qty",
                value: self.pending_sell_qty,
            });
        }
        let max_sellable = self.settled_qty.max(0.0);
        if self.sellable_qty < 0.0 || self.sellable_qty > max_sellable {
            return Err(AccountSnapshotError::T1SellableExceedsSettled {
                instrument: self.instrument,
                sellable_qty: self.sellable_qty,
                settled_qty: self.settled_qty,
            });
        }
        Ok(())
    }

    /// Net projected quantity after active in-flight buys and sells complete:
    /// `settled_qty + pending_buy_qty - pending_sell_qty`.
    #[must_use]
    pub fn net_effective_qty(&self) -> f64 {
        self.settled_qty + self.pending_buy_qty - self.pending_sell_qty
    }

    /// Remaining unlocked T+1 sellable quantity after deducting already-submitted
    /// pending sell orders: `(sellable_qty - pending_sell_qty).max(0.0)`.
    #[must_use]
    pub fn remaining_sellable_qty(&self) -> f64 {
        (self.sellable_qty - self.pending_sell_qty).max(0.0)
    }
}

/// Canonical three-tier account state snapshot shared between `alfars-executor`
/// (producer) and `alfars-portfolio` (consumer).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TieredAccountSnapshot {
    pub account: AccountId,
    pub as_of: Timestamp,
    pub cash_available: f64,
    pub cash_reserved: f64,
    pub positions: BTreeMap<InstrumentId, PositionTier>,
    pub nav: f64,
    pub version: u64,
}

impl TieredAccountSnapshot {
    pub fn new(
        account: AccountId,
        as_of: Timestamp,
        cash_available: f64,
        cash_reserved: f64,
        positions: BTreeMap<InstrumentId, PositionTier>,
        nav: f64,
        version: u64,
    ) -> Result<Self, AccountSnapshotError> {
        let snapshot = Self {
            account,
            as_of,
            cash_available,
            cash_reserved,
            positions,
            nav,
            version,
        };
        snapshot.validate()?;
        Ok(snapshot)
    }

    pub fn validate(&self) -> Result<(), AccountSnapshotError> {
        if !self.cash_available.is_finite() {
            return Err(AccountSnapshotError::NonFiniteValue {
                field: "cash_available",
            });
        }
        if !self.cash_reserved.is_finite() {
            return Err(AccountSnapshotError::NonFiniteValue {
                field: "cash_reserved",
            });
        }
        if !self.nav.is_finite() {
            return Err(AccountSnapshotError::NonFiniteValue { field: "nav" });
        }
        if self.cash_available < 0.0 {
            return Err(AccountSnapshotError::NegativeCash {
                field: "cash_available",
                value: self.cash_available,
            });
        }
        if self.cash_reserved < 0.0 {
            return Err(AccountSnapshotError::NegativeCash {
                field: "cash_reserved",
                value: self.cash_reserved,
            });
        }
        for tier in self.positions.values() {
            tier.validate()?;
        }
        Ok(())
    }

    #[must_use]
    pub fn position(&self, instrument: InstrumentId) -> Option<&PositionTier> {
        self.positions.get(&instrument)
    }

    #[must_use]
    pub fn net_effective_qty(&self, instrument: InstrumentId) -> f64 {
        self.positions
            .get(&instrument)
            .map_or(0.0, PositionTier::net_effective_qty)
    }

    #[must_use]
    pub fn remaining_sellable_qty(&self, instrument: InstrumentId) -> f64 {
        self.positions
            .get(&instrument)
            .map_or(0.0, PositionTier::remaining_sellable_qty)
    }

    #[must_use]
    pub fn total_cash(&self) -> f64 {
        self.cash_available + self.cash_reserved
    }
}

impl AccountSnapshot {
    /// Project an `AccountSnapshot` plus active `in_flight` orders into a validated
    /// three-tier `TieredAccountSnapshot` at timestamp `as_of`.
    ///
    /// Rules:
    /// - `settled_qty` comes from `positions.net_positions` (falling back to lot sums if an
    ///   instrument appears only in `positions.lots`).
    /// - `sellable_qty` sums unlocked lots settled on or before `as_of.date()` (explicit
    ///   `settle_date <= as_of.date()`, or `opened_at.date() <= as_of.date()` when
    ///   `settle_date` is `None`; negative disposal lots always reduce sellable inventory),
    ///   clamped to `[0.0, settled_qty.max(0.0)]`. Instruments with no lot records default
    ///   to `settled_qty.max(0.0)`.
    /// - `pending_buy_qty` / `pending_sell_qty` accumulate active orders for this account
    ///   whose status is `PendingSubmit | Submitted | PartiallyFilled`.
    /// - `cash_available = cash.cash - cash.frozen_cash` and `cash_reserved = cash.frozen_cash`.
    pub fn to_tiered(
        &self,
        as_of: Timestamp,
        in_flight: &[Order],
    ) -> Result<TieredAccountSnapshot, AccountSnapshotError> {
        let as_of_date = as_of.date_in(MarketTz::Utc).unwrap_or_else(|_| {
            Date::from_days(u32::try_from(as_of.micros() / 86_400_000_000).unwrap_or(u32::MAX))
        });

        let mut settled_map: BTreeMap<InstrumentId, f64> = BTreeMap::new();
        for &(inst, qty) in &self.positions.net_positions {
            if !qty.is_finite() {
                return Err(AccountSnapshotError::NonFiniteValue {
                    field: "net_positions.qty",
                });
            }
            *settled_map.entry(inst).or_insert(0.0) += qty;
        }

        let mut lot_totals: BTreeMap<InstrumentId, f64> = BTreeMap::new();
        let mut lot_sellable: BTreeMap<InstrumentId, f64> = BTreeMap::new();
        let mut has_lots: BTreeSet<InstrumentId> = BTreeSet::new();

        for lot in &self.positions.lots {
            if !lot.qty.is_finite() {
                return Err(AccountSnapshotError::NonFiniteValue { field: "lot.qty" });
            }
            has_lots.insert(lot.instrument);
            *lot_totals.entry(lot.instrument).or_insert(0.0) += lot.qty;

            let is_unlocked = match &lot.lock_status {
                LockStatus::Unlocked => true,
                LockStatus::Locked {
                    until: Some(until), ..
                } => as_of >= *until,
                LockStatus::Locked { until: None, .. } => false,
            };
            let is_settled = if lot.qty < 0.0 {
                true
            } else {
                match lot.settle_date {
                    Some(settle_day) => settle_day <= as_of_date,
                    None => {
                        let opened_date =
                            lot.opened_at.date_in(MarketTz::Utc).unwrap_or_else(|_| {
                                Date::from_days(
                                    u32::try_from(lot.opened_at.micros() / 86_400_000_000)
                                        .unwrap_or(u32::MAX),
                                )
                            });
                        opened_date <= as_of_date
                    }
                }
            };
            if (lot.qty < 0.0) || (is_unlocked && is_settled) {
                *lot_sellable.entry(lot.instrument).or_insert(0.0) += lot.qty;
            }
        }

        for (inst, total) in lot_totals {
            settled_map.entry(inst).or_insert(total);
        }

        let mut pending_buy: BTreeMap<InstrumentId, f64> = BTreeMap::new();
        let mut pending_sell: BTreeMap<InstrumentId, f64> = BTreeMap::new();
        for order in in_flight {
            if order.account != self.account {
                continue;
            }
            if !matches!(
                order.status,
                OrderStatus::PendingSubmit | OrderStatus::Submitted | OrderStatus::PartiallyFilled
            ) {
                continue;
            }
            if !order.qty.is_finite() {
                return Err(AccountSnapshotError::NonFiniteValue { field: "order.qty" });
            }
            if order.qty < 0.0 {
                return Err(AccountSnapshotError::NegativePendingQty {
                    instrument: order.instrument,
                    field: "order.qty",
                    value: order.qty,
                });
            }
            match order.side {
                OrderSide::Buy => {
                    *pending_buy.entry(order.instrument).or_insert(0.0) += order.qty;
                }
                OrderSide::Sell => {
                    *pending_sell.entry(order.instrument).or_insert(0.0) += order.qty;
                }
            }
        }

        let mut all_instruments: BTreeSet<InstrumentId> = BTreeSet::new();
        all_instruments.extend(settled_map.keys().copied());
        all_instruments.extend(pending_buy.keys().copied());
        all_instruments.extend(pending_sell.keys().copied());

        let mut positions = BTreeMap::new();
        for inst in all_instruments {
            let settled_qty = settled_map.get(&inst).copied().unwrap_or(0.0);
            let raw_sellable = if has_lots.contains(&inst) {
                lot_sellable.get(&inst).copied().unwrap_or(0.0)
            } else {
                settled_qty.max(0.0)
            };
            let sellable_qty = raw_sellable.clamp(0.0, settled_qty.max(0.0));
            let tier = PositionTier::new(
                inst,
                settled_qty,
                sellable_qty,
                pending_buy.get(&inst).copied().unwrap_or(0.0),
                pending_sell.get(&inst).copied().unwrap_or(0.0),
            )?;
            positions.insert(inst, tier);
        }

        let cash_available = self.cash.cash - self.cash.frozen_cash;
        let cash_reserved = self.cash.frozen_cash;
        TieredAccountSnapshot::new(
            self.account,
            as_of,
            cash_available,
            cash_reserved,
            positions,
            self.nav,
            self.version,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::governance::risk_exec_facts::{
        CashBook, DecisionId, LotSource, OrderInit, OrderType, OvernightDisposition, PositionBook,
        PositionEffect, PositionLot, TimeInForce,
    };
    use crate::trading::exec::OrderId;
    use alfars_core::time::Date;

    fn make_order(
        id: u64,
        account: AccountId,
        instrument: InstrumentId,
        side: OrderSide,
        qty: f64,
        status: OrderStatus,
    ) -> Order {
        let mut order = Order::new(OrderInit {
            id: OrderId(id),
            account,
            instrument,
            side,
            effect: PositionEffect::Open,
            position_basis: None,
            qty,
            order_type: OrderType::Limit,
            time_in_force: TimeInForce::Day,
            delivery_month_rule: None,
            expiry_rule: None,
            overnight_disposition: OvernightDisposition::Cancel,
            approval: None,
            leg_group: None,
            decision_id: DecisionId(1),
        });
        order.status = status;
        order
    }

    #[test]
    fn position_tier_enforces_t1_and_pending_invariants() {
        let inst = InstrumentId::new(1);
        let ok = PositionTier::new(inst, 500.0, 300.0, 100.0, 50.0).unwrap();
        assert_eq!(ok.net_effective_qty(), 550.0);
        assert_eq!(ok.remaining_sellable_qty(), 250.0);

        // sellable_qty > settled_qty must fail closed.
        let err = PositionTier::new(inst, 500.0, 501.0, 0.0, 0.0).unwrap_err();
        assert!(matches!(
            err,
            AccountSnapshotError::T1SellableExceedsSettled { .. }
        ));

        // Negative pending buy/sell must fail closed.
        assert!(matches!(
            PositionTier::new(inst, 100.0, 100.0, -1.0, 0.0),
            Err(AccountSnapshotError::NegativePendingQty { .. })
        ));
        assert!(matches!(
            PositionTier::new(inst, 100.0, 100.0, 0.0, -1.0),
            Err(AccountSnapshotError::NegativePendingQty { .. })
        ));

        // Non-finite value must fail closed.
        assert!(matches!(
            PositionTier::new(inst, f64::NAN, 0.0, 0.0, 0.0),
            Err(AccountSnapshotError::NonFiniteValue { .. })
        ));
    }

    #[test]
    fn account_snapshot_to_tiered_handles_mixed_lots_and_in_flight_orders() {
        let acct = AccountId(7);
        let i1 = InstrumentId::new(101);
        let i2 = InstrumentId::new(102);
        let i3 = InstrumentId::new(103);

        let d0 = Date::from_civil(2024, 3, 4).unwrap();
        let d1 = Date::from_civil(2024, 3, 5).unwrap();
        let d2 = Date::from_civil(2024, 3, 6).unwrap();
        let as_of = Timestamp::from_civil_utc(2024, 3, 5, 2, 0, 0, 0).unwrap();
        let lock_until_later = Timestamp::from_civil_utc(2024, 3, 5, 7, 0, 0, 0).unwrap();

        let snap = AccountSnapshot {
            account: acct,
            at: as_of,
            cash: CashBook {
                account: acct,
                cash: 250_000.0,
                frozen_cash: 50_000.0,
                settlement_in: 0.0,
                settlement_out: 0.0,
                at: as_of,
            },
            positions: PositionBook {
                account: acct,
                lots: vec![
                    // Settled yesterday & unlocked -> sellable (300)
                    PositionLot {
                        lot_id: 1,
                        instrument: i1,
                        qty: 300.0,
                        avg_cost: 10.0,
                        opened_at: Timestamp::from_civil_utc(2024, 3, 4, 2, 0, 0, 0).unwrap(),
                        settle_date: Some(d1),
                        lock_status: LockStatus::Unlocked,
                        source: LotSource::Trade,
                    },
                    // Bought today (T+1 settles tomorrow d2) -> NOT sellable today (200)
                    PositionLot {
                        lot_id: 2,
                        instrument: i1,
                        qty: 200.0,
                        avg_cost: 10.5,
                        opened_at: as_of,
                        settle_date: Some(d2),
                        lock_status: LockStatus::Unlocked,
                        source: LotSource::Trade,
                    },
                    // Settled earlier but explicitly locked until after as_of -> NOT sellable (100)
                    PositionLot {
                        lot_id: 3,
                        instrument: i2,
                        qty: 100.0,
                        avg_cost: 20.0,
                        opened_at: Timestamp::from_civil_utc(2024, 3, 4, 2, 0, 0, 0).unwrap(),
                        settle_date: Some(d0),
                        lock_status: LockStatus::Locked {
                            reason: "share-exchange freeze".into(),
                            until: Some(lock_until_later),
                        },
                        source: LotSource::CorporateAction,
                    },
                ],
                net_positions: vec![(i1, 500.0), (i2, 100.0)],
                at: as_of,
            },
            nav: 257_100.0,
            version: 4,
        };

        let in_flight = vec![
            // Active buy on i1
            make_order(1, acct, i1, OrderSide::Buy, 100.0, OrderStatus::Submitted),
            // Active sell on i1
            make_order(
                2,
                acct,
                i1,
                OrderSide::Sell,
                50.0,
                OrderStatus::PartiallyFilled,
            ),
            // Terminal Filled order must be ignored
            make_order(3, acct, i1, OrderSide::Buy, 999.0, OrderStatus::Filled),
            // Terminal Cancelled order must be ignored
            make_order(4, acct, i1, OrderSide::Sell, 888.0, OrderStatus::Cancelled),
            // New instrument i3 with only a PendingSubmit buy
            make_order(
                5,
                acct,
                i3,
                OrderSide::Buy,
                400.0,
                OrderStatus::PendingSubmit,
            ),
            // Different account's order must be ignored
            make_order(
                6,
                AccountId(99),
                i1,
                OrderSide::Buy,
                777.0,
                OrderStatus::Submitted,
            ),
        ];

        let tiered = snap.to_tiered(as_of, &in_flight).unwrap();
        assert_eq!(tiered.cash_available, 200_000.0);
        assert_eq!(tiered.cash_reserved, 50_000.0);
        assert_eq!(tiered.total_cash(), 250_000.0);

        let t1 = tiered.position(i1).unwrap();
        assert_eq!(t1.settled_qty, 500.0);
        assert_eq!(t1.sellable_qty, 300.0);
        assert_eq!(t1.pending_buy_qty, 100.0);
        assert_eq!(t1.pending_sell_qty, 50.0);
        assert_eq!(t1.net_effective_qty(), 550.0);
        assert_eq!(t1.remaining_sellable_qty(), 250.0);

        let t2 = tiered.position(i2).unwrap();
        assert_eq!(t2.settled_qty, 100.0);
        assert_eq!(t2.sellable_qty, 0.0);
        assert_eq!(t2.remaining_sellable_qty(), 0.0);

        let t3 = tiered.position(i3).unwrap();
        assert_eq!(t3.settled_qty, 0.0);
        assert_eq!(t3.sellable_qty, 0.0);
        assert_eq!(t3.pending_buy_qty, 400.0);
        assert_eq!(t3.net_effective_qty(), 400.0);
    }
}
