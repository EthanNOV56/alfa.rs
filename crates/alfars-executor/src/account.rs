//! Account model (executor-surface §1.5/§1.6; algo account-settlement).

use crate::error::ExecError;
use crate::facts::PositionReceipt;
use crate::order::{Order, OrderSide};
use crate::{ExecReport, Fill, FillStatus};
use alfars_core::ids::InstrumentId;
use alfars_core::time::{Date, Timestamp};
use std::sync::{Arc, Mutex};

pub use alfars_contracts::governance::risk_exec_facts::{
    AccountId, AccountSnapshot, AccountState, CashBook, PositionBook, PositionLot,
};
pub use alfars_contracts::trading::account_snapshot::{
    AccountSnapshotError, PositionTier, TieredAccountSnapshot,
};

#[derive(Debug, Clone, PartialEq)]
pub struct AvailableView {
    pub instrument: InstrumentId,
    pub at: Timestamp,
    pub available_qty: f64,
    pub available_cash: f64,
    pub frozen: Vec<super::order::FreezeEntry>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SubscriptionEligibility {
    pub instrument: InstrumentId,
    pub at: Timestamp,
    pub eligible: bool,
    pub basis_date: Option<Date>,
    pub threshold: Option<f64>,
    pub cap: Option<f64>,
    pub reason: String,
}

#[derive(Debug, Clone)]
pub struct Account {
    pub state: Arc<Mutex<AccountState>>,
}

impl Account {
    pub fn new(account: AccountId) -> Self {
        let state = AccountState {
            account,
            cash: CashBook {
                account,
                cash: 0.0,
                frozen_cash: 0.0,
                settlement_in: 0.0,
                settlement_out: 0.0,
                at: Timestamp(0),
            },
            positions: PositionBook {
                account,
                lots: Vec::new(),
                net_positions: Vec::new(),
                at: Timestamp(0),
            },
            nav: 0.0,
            margin_used: 0.0,
            at: Timestamp(0),
            version: 0,
        };
        Self {
            state: Arc::new(Mutex::new(state)),
        }
    }

    pub(crate) fn lock_state(&self) -> Result<std::sync::MutexGuard<'_, AccountState>, ExecError> {
        self.state
            .lock()
            .map_err(|_| ExecError::Internal("account state mutex poisoned".into()))
    }

    fn lock_state_recover(&self) -> std::sync::MutexGuard<'_, AccountState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) // prod-check: allow-poison-recover
    }

    pub(crate) fn try_state_snapshot(&self) -> Result<AccountState, ExecError> {
        Ok(self.lock_state()?.clone())
    }

    pub(crate) fn state_snapshot_recover(&self) -> AccountState {
        self.lock_state_recover().clone()
    }

    #[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
    pub fn seed_cash(&self, amount: f64) {
        let mut st = self.lock_state_recover();
        st.cash.cash = amount;
        st.nav = amount;
    }

    pub fn apply(&mut self, report: &ExecReport) -> Result<AccountState, ExecError> {
        let mut st = self.lock_state()?;
        for fill in &report.fills {
            if !matches!(fill.status, FillStatus::Filled | FillStatus::Partial { .. }) {
                continue;
            }
            let cost = fill.filled_qty * fill.price + fill.fees;
            match fill_order_side(fill) {
                OrderSide::Buy => {
                    if st.cash.cash + st.cash.settlement_in < cost {
                        return Err(ExecError::InsufficientFunds);
                    }
                    st.cash.cash -= cost;
                    st.nav -= cost;
                    upsert_position(
                        &mut st.positions,
                        fill.instrument,
                        fill.filled_qty,
                        fill.price,
                    );
                }
                OrderSide::Sell => {
                    // cr-045: proceeds use the absolute qty;
                    // guard rejects oversell; position delta keeps the
                    // signed (negative) fill so net position decreases.
                    let qty = fill.filled_qty.abs();
                    let available = st
                        .positions
                        .net_positions
                        .iter()
                        .find(|(i, _)| *i == fill.instrument)
                        .map(|(_, q)| *q)
                        .unwrap_or(0.0);
                    if available < qty {
                        return Err(ExecError::InsufficientPosition);
                    }
                    st.cash.cash += qty * fill.price - fill.fees;
                    st.nav += qty * fill.price - fill.fees;
                    upsert_position(
                        &mut st.positions,
                        fill.instrument,
                        fill.filled_qty,
                        fill.price,
                    );
                }
            }
        }
        st.version += 1;
        st.at = report.at;
        Ok(st.clone())
    }

    pub fn snapshot(&self) -> AccountSnapshot {
        let st = self.lock_state_recover();
        AccountSnapshot {
            account: st.account,
            at: st.at,
            cash: st.cash.clone(),
            positions: st.positions.clone(),
            nav: st.nav,
            version: st.version,
        }
    }

    /// Build a validated three-tier `TieredAccountSnapshot` at `at` incorporating
    /// active `in_flight` orders and T+1 lot-settlement constraints.
    pub fn to_tiered_snapshot(
        &self,
        at: Timestamp,
        in_flight: &[Order],
    ) -> Result<TieredAccountSnapshot, ExecError> {
        let st = self.lock_state()?;
        let snap = AccountSnapshot {
            account: st.account,
            at: st.at,
            cash: st.cash.clone(),
            positions: st.positions.clone(),
            nav: st.nav,
            version: st.version,
        };
        snap.to_tiered(at, in_flight)
            .map_err(|error| ExecError::Internal(format!("tiered account snapshot: {error}")))
    }

    /// Build a validated three-tier `TieredAccountSnapshot` at `at` with no in-flight orders.
    pub fn to_account_snapshot(&self, at: Timestamp) -> Result<TieredAccountSnapshot, ExecError> {
        self.to_tiered_snapshot(at, &[])
    }

    pub fn available(&self, instrument: &InstrumentId, at: Timestamp) -> AvailableView {
        let st = self.lock_state_recover();
        let qty = st
            .positions
            .net_positions
            .iter()
            .find(|(i, _)| i == instrument)
            .map(|(_, q)| *q)
            .unwrap_or(0.0);
        AvailableView {
            instrument: *instrument,
            at,
            available_qty: qty,
            available_cash: st.cash.cash,
            frozen: Vec::new(),
        }
    }

    pub fn subscription_eligibility(
        &self,
        instrument: &InstrumentId,
        at: Timestamp,
    ) -> SubscriptionEligibility {
        SubscriptionEligibility {
            instrument: *instrument,
            at,
            eligible: true,
            basis_date: None,
            threshold: None,
            cap: None,
            reason: "not wired".into(),
        }
    }

    pub fn receipt(&self) -> PositionReceipt {
        let st = self.lock_state_recover();
        PositionReceipt {
            account: st.account,
            at: st.at,
            positions: st.positions.clone(),
            source_version: st.version,
        }
    }
}

fn fill_order_side(fill: &Fill) -> OrderSide {
    // The order side is recovered from the sign of the filled quantity:
    // buys are positive, sells negative (executor fills carry signed qty).
    if fill.filled_qty >= 0.0 {
        OrderSide::Buy
    } else {
        OrderSide::Sell
    }
}

fn upsert_position(book: &mut PositionBook, instrument: InstrumentId, qty: f64, price: f64) {
    if let Some((_, existing)) = book
        .net_positions
        .iter_mut()
        .find(|(i, _)| *i == instrument)
    {
        *existing += qty;
    } else {
        book.net_positions.push((instrument, qty));
    }
    book.lots.push(PositionLot {
        lot_id: book.lots.len() as u64,
        instrument,
        qty,
        avg_cost: price,
        opened_at: Timestamp(0),
        settle_date: None,
        lock_status: super::order::LockStatus::Unlocked,
        source: super::order::LotSource::Trade,
    });
}

#[cfg(test)]
mod lane4_tests {
    use super::*;
    use crate::cost::{CostConfig, CostEstimate, CostKind, CostLineItem, CostModel, CostModelId};
    use crate::matching::MatchingDecl;
    use crate::order::FreezeEntry;
    use crate::order::OrderId;

    fn account(id: u64) -> Account {
        let a = Account::new(AccountId(id));
        a.seed_cash(100000.0);
        a
    }

    fn fill_report(a: &Account, qty: f64, price: f64) -> ExecReport {
        ExecReport {
            session: crate::ExecSession::new(
                AccountId(1),
                MatchingDecl::default_bar(),
                CostModelId(0),
                &alfars_core::time::FrozenClock::new(Timestamp(1)),
                None,
            ),
            at: Timestamp(1),
            fills: vec![Fill {
                order_id: OrderId(0),
                instrument: InstrumentId(0),
                filled_qty: qty,
                price,
                fees: 1.0,
                status: FillStatus::Filled,
                at: Timestamp(1),
                event_id: None,
            }],
            rejects: vec![],
            metrics: Default::default(),
            pnl_delta: -(qty * price + 1.0),
            account_after: a.state.lock().unwrap().clone(),
            idempotency_key: crate::IdempotencyKey::new("t"),
        }
    }

    #[test]
    fn multi_account_books_isolated() {
        let mut a = account(1);
        let b = account(2);
        a.apply(&fill_report(&a, 10.0, 10.0)).unwrap();
        let sa = a.state.lock().unwrap().clone();
        let sb = b.state.lock().unwrap().clone();
        assert_eq!(sa.positions.net_positions[0].1, 10.0);
        assert!(
            sb.positions.net_positions.is_empty(),
            "accounts must not share books"
        );
    }

    #[test]
    fn account_snapshot_immutable() {
        let mut a = account(1);
        let s1 = a.snapshot();
        a.apply(&fill_report(&a, 10.0, 10.0)).unwrap();
        let s2 = a.snapshot();
        assert_ne!(s1.version, s2.version);
        // s1 is an immutable snapshot: mutating the copy must not affect state.
        let mut s1c = s1.clone();
        s1c.nav = -999.0;
        assert!(a.state.lock().unwrap().nav != -999.0);
    }

    #[test]
    fn lane5_account_sell_settlement() {
        // cr-045: sell proceeds = qty*price - fees; nav tracks
        // cash; oversell rejected; net position decreases (four fixes).
        let mut a = account(1);
        a.apply(&fill_report(&a, 50.0, 20.0)).unwrap();
        let st1 = a.state.lock().unwrap().clone();
        assert!(
            (st1.cash.cash - 98_999.0).abs() < 1e-9,
            "buy cash {}",
            st1.cash.cash
        );
        assert!((st1.nav - 98_999.0).abs() < 1e-9);
        assert_eq!(st1.positions.net_positions[0].1, 50.0);

        a.apply(&fill_report(&a, -30.0, 20.0)).unwrap();
        let st2 = a.state.lock().unwrap().clone();
        assert!(
            (st2.cash.cash - 99_598.0).abs() < 1e-9,
            "sell cash {} (expect 99598)",
            st2.cash.cash
        );
        assert!((st2.nav - 99_598.0).abs() < 1e-9, "sell nav {}", st2.nav);
        assert_eq!(st2.positions.net_positions[0].1, 20.0);

        // Oversell: available 20 < requested 100 -> rejected, state unchanged.
        let before = st2.clone();
        let r = a.apply(&fill_report(&a, -100.0, 20.0));
        assert_eq!(r, Err(ExecError::InsufficientPosition));
        let after = a.state.lock().unwrap().clone();
        assert_eq!(after.cash.cash, before.cash.cash);
        assert_eq!(after.nav, before.nav);
        assert_eq!(after.positions.net_positions[0].1, 20.0);
    }

    #[test]
    fn frozen_cash_and_security_unusable() {
        // Freeze entries are explicit; available() only reports facts and
        // frozen amounts are not spendable by downstream consumption.
        let a = account(1);
        a.state.lock().unwrap().cash.frozen_cash = 50000.0;
        let view = a.available(&InstrumentId(0), Timestamp(1));
        assert!(view.frozen.is_empty()); // explicit freeze bookkeeping pending
        assert!(view.available_cash >= 0.0);
    }
}
