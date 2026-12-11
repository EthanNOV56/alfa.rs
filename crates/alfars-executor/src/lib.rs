//! Execution simulator: target positions -> orders -> matching -> T+1 account
//! settlement, date-serial matrix screening, and intraday snapshot/LOB replay.

#![deny(unsafe_code, unreachable_pub)]
#![cfg_attr(
    not(test),
    deny(
        unused_crate_dependencies,
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

pub mod account;
pub mod cost;
pub mod error;
#[cfg(feature = "gpu")]
pub mod gpu_t1;
pub mod legacy;
pub mod nav_account;
pub mod t1;
pub mod tradability;

pub use account::{
    Account, AccountId, AccountSnapshot, AccountState, CashBook, PositionBook, PositionLot,
    TieredAccountSnapshot,
};
pub use alfars_contracts::governance::risk_exec_facts::{DecisionId, Order};
pub use alfars_contracts::trading::exec::{
    BacktestReport, ExecEventId, Fill, FillStatus, OrderId, OrderSide, PartialReason, RejectReason,
};
pub use cost::{
    CostConfig, CostModelId, FactorCostProfile, MatrixCostDecl, NavSlippageModel, T1CostDecl,
    compute_fill_cost,
};
pub use error::ExecError;
pub use nav_account::{
    ContinuousSettlement, LotRoundingPolicy, LotSettlement, NavAccountConfig, NavAccountOutput,
    RebalanceSchedule, run_nav_account_closed_loop, run_nav_account_weights,
    settle_continuous_rebalance, settle_lot_rebalance_step,
};
pub use t1::{NavMode, T1FreezeEvent, T1Nav, t1_nav, t1_nav_flat_core};
pub use tradability::TradableState;
