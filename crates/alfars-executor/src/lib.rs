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
pub mod intraday;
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
    CommissionAndExtraRates, CostConfig, CostModelId, FactorCostProfile, FeeSchedule,
    MatrixCostDecl, NavFeeParams, NavSlippageModel, T1CostDecl, cn_ashare_pit_cost,
    cn_ashare_pit_cost_sided, cn_ashare_pit_statutory_rates, cn_cb_pit_cost, cn_cb_pit_cost_sided,
    compute_fill_cost, resolve_commission_and_extra_rates, resolve_daily_costs,
};
pub use error::ExecError;
pub use intraday::{
    BookSide, IntradayDayExecutionRequest, IntradayDayExecutionResult,
    IntradayExecutionAttribution, IntradayMatchIndex, IntradayMatchMode, IntradayReplayConfig,
    IntradayReplayResult, IntradayStepOptions, IntradayTakerConfig, IntradayTakerResult, MboEvent,
    MboEventType, PassiveExecSkewConfig, PassiveExecSkewResult, PriceLevel, SnapshotBookEvent,
    execute_intraday_rebalance_step, execute_intraday_rebalance_step_with_options,
    merge_attribution, run_intraday_replay, simulate_intraday_taker_bars,
    simulate_passive_exec_skew,
};
pub use nav_account::{
    ContinuousSettlement, FixedBooksizeAdditive, LotRoundingPolicy, LotSettlement,
    NavAccountConfig, NavAccountOutput, NoExecutionReason, RebalanceSchedule,
    SerialMatrixGrossNetOutput, SerialMatrixOutput, SignedFactorKernelOutput, T2SizingMode,
    WeightRowState, resolve_limit_rule_for_schedule, run_nav_account_closed_loop,
    run_nav_account_weights, serial_matrix_signed_factor_writeoff_with_schedule_and_skip,
    serial_matrix_signed_general_writeoff, serial_matrix_t2_slice, serial_matrix_t2_slice_gross,
    settle_continuous_rebalance, settle_continuous_rebalance_with_fees, settle_lot_rebalance_step,
    settle_lot_rebalance_step_with_fees, settle_signed_continuous_rebalance,
    settle_signed_lot_rebalance_step,
};
pub use t1::{
    NavMode, T1FreezeEvent, T1Nav, compute_t1_executed_turnover, t1_nav, t1_nav_flat_core,
};
pub use tradability::{
    LimitRule, PanelExecutionPriceKind, PanelTradabilityInput, TradableState,
    bar_availability_states, decode_tradable_state_u8, evaluate_panel_tradability,
    resolve_effective_limit_rule, tradable_state_can_buy, tradable_state_can_sell,
};
