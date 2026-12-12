//! Core account ledger state and three-tier snapshot projection (ADR-015).

use std::sync::{Arc, Mutex, MutexGuard};

use alfars_contracts::governance::risk_exec_facts::{LockStatus, LotSource, Order};
use alfars_contracts::trading::exec::{Fill, FillStatus, OrderSide};
use alfars_core::ids::InstrumentId;
use alfars_core::time::Timestamp;

use crate::error::ExecError;

pub use alfars_contracts::governance::risk_exec_facts::{
    AccountId, AccountSnapshot, AccountState, CashBook, PositionBook, PositionLot,
};
pub use alfars_contracts::trading::account_snapshot::TieredAccountSnapshot;

/// Thread-safe simulated account ledger backed by L0b [`AccountState`].
#[derive(Debug, Clone)]
pub struct Account {
    pub state: Arc<Mutex<AccountState>>,
}

impl Account {
    /// Create a zero-balance account initialized at `Timestamp(0)`, `version = 0`.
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

    pub(crate) fn lock_state(&self) -> Result<MutexGuard<'_, AccountState>, ExecError> {
        self.state
            .lock()
            .map_err(|_| ExecError::Internal("account state mutex poisoned".into()))
    }

    /// Set starting cash and NAV balance (`amount` in account currency).
    pub fn seed_cash(&self, amount: f64) -> Result<(), ExecError> {
        let mut st = self.lock_state()?;
        st.cash.cash = amount;
        st.nav = amount;
        Ok(())
    }

    /// Atomically apply a batch of signed execution `fills` at timestamp `at`.
    pub fn apply(&mut self, fills: &[Fill], at: Timestamp) -> Result<AccountState, ExecError> {
        let mut st = self.lock_state()?;
        let mut next = st.clone();
        for fill in fills {
            if !matches!(fill.status, FillStatus::Filled | FillStatus::Partial { .. }) {
                continue;
            }
            let cost = fill.filled_qty * fill.price + fill.fees;
            match fill_order_side(fill) {
                OrderSide::Buy => {
                    if next.cash.cash + next.cash.settlement_in < cost {
                        return Err(ExecError::InsufficientFunds);
                    }
                    next.cash.cash -= cost;
                    next.nav -= cost;
                    upsert_position(
                        &mut next.positions,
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
                    let available = next
                        .positions
                        .net_positions
                        .iter()
                        .find(|(i, _)| *i == fill.instrument)
                        .map(|(_, q)| *q)
                        .unwrap_or(0.0);
                    if available < qty {
                        return Err(ExecError::InsufficientPosition);
                    }
                    next.cash.cash += qty * fill.price - fill.fees;
                    next.nav += qty * fill.price - fill.fees;
                    upsert_position(
                        &mut next.positions,
                        fill.instrument,
                        fill.filled_qty,
                        fill.price,
                    );
                }
            }
        }
        next.version += 1;
        next.at = at;
        *st = next.clone();
        Ok(next)
    }

    /// Return an immutable point-in-time [`AccountSnapshot`] copy.
    pub fn snapshot(&self) -> Result<AccountSnapshot, ExecError> {
        let st = self.lock_state()?;
        Ok(AccountSnapshot {
            account: st.account,
            at: st.at,
            cash: st.cash.clone(),
            positions: st.positions.clone(),
            nav: st.nav,
            version: st.version,
        })
    }

    /// Build a validated three-tier [`TieredAccountSnapshot`] at `at` incorporating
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

    /// Build a validated three-tier [`TieredAccountSnapshot`] at `at` with no in-flight orders.
    pub fn to_account_snapshot(&self, at: Timestamp) -> Result<TieredAccountSnapshot, ExecError> {
        self.to_tiered_snapshot(at, &[])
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
        lock_status: LockStatus::Unlocked,
        source: LotSource::Trade,
    });
}

#[cfg(test)]
mod lane4_tests {
    use super::*;
    use alfars_contracts::trading::exec::OrderId;

    fn account(id: u64) -> Account {
        let a = Account::new(AccountId(id));
        a.seed_cash(100_000.0).unwrap();
        a
    }

    fn one_fill(qty: f64, price: f64) -> Fill {
        Fill {
            order_id: OrderId(0),
            instrument: InstrumentId(0),
            filled_qty: qty,
            price,
            fees: 1.0,
            status: FillStatus::Filled,
            at: Timestamp(1),
            event_id: None,
        }
    }

    #[test]
    fn multi_account_books_isolated() {
        let mut a = account(1);
        let b = account(2);
        a.apply(&[one_fill(10.0, 10.0)], Timestamp(1)).unwrap();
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
        let s1 = a.snapshot().unwrap();
        a.apply(&[one_fill(10.0, 10.0)], Timestamp(1)).unwrap();
        let s2 = a.snapshot().unwrap();
        assert_ne!(s1.version, s2.version);
        let mut s1c = s1.clone();
        s1c.nav = -999.0;
        assert!(a.state.lock().unwrap().nav != -999.0);
    }

    #[test]
    fn poisoned_account_fails_closed() {
        let acct = account(99);
        let state_ref = Arc::clone(&acct.state);
        let handle = std::thread::spawn(move || {
            let _guard = state_ref.lock().unwrap();
            panic!("intentional mutex poison");
        });
        assert!(handle.join().is_err());
        assert!(matches!(acct.seed_cash(500.0), Err(ExecError::Internal(_))));
        assert!(matches!(acct.snapshot(), Err(ExecError::Internal(_))));
        assert!(matches!(
            acct.to_account_snapshot(Timestamp(1)),
            Err(ExecError::Internal(_))
        ));
    }

    #[test]
    fn lane5_account_sell_settlement() {
        let mut a = account(1);
        a.apply(&[one_fill(50.0, 20.0)], Timestamp(1)).unwrap();
        let st1 = a.state.lock().unwrap().clone();
        assert!(
            (st1.cash.cash - 98_999.0).abs() < 1e-9,
            "buy cash {}",
            st1.cash.cash
        );
        assert!((st1.nav - 98_999.0).abs() < 1e-9);
        assert_eq!(st1.positions.net_positions[0].1, 50.0);

        a.apply(&[one_fill(-30.0, 20.0)], Timestamp(2)).unwrap();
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
        let r = a.apply(&[one_fill(-100.0, 20.0)], Timestamp(3));
        assert_eq!(r, Err(ExecError::InsufficientPosition));
        let after = a.state.lock().unwrap().clone();
        assert_eq!(after.cash.cash, before.cash.cash);
        assert_eq!(after.nav, before.nav);
        assert_eq!(after.positions.net_positions[0].1, 20.0);
    }
}
