//! Policy-quarantined L2 execution, portfolio pricing, and LOB replay modules
//! (ADR-008 Stage 1c / Stage 3).
//!
//! Allowed external consumers are strictly bounded in `tools/policy.toml`
//! under `[architecture.legacy_quarantine]."alfars_data::legacy::execution"`.

pub mod account_market;
pub mod execution_rules;
/// CR-187: bounded real-corpus reader for the opt-in LOB assumption experiment.
pub mod lob_experiment;
pub mod lob_replay;
pub mod portfolio_pricing;

use alfars_contracts::legacy::portfolio_t4_dto::{
    PortfolioError, PortfolioRunRequest, PortfolioTargetSnapshot,
};
use alfars_core::time::{DateRange, TradingDate, VisibilityCtx};

use crate::{AssembledDataEnv, DataError, InstrumentId};

#[cfg(any(test, feature = "test-support"))]
pub use account_market::real_account_test_owners;
pub use account_market::{
    AccountDailySourceIdentity, AccountExecutionRule, AccountMarketAxes, AccountMarketSnapshot,
    AccountRuleSnapshot, LegacyExecutionMasterExt, PortfolioMarketBoundaryCell,
    SaleProceedsBuyingPower, SecurityResaleAvailability, TradableState, compact_cutoff,
    full_pit_snapshot, observed_at_micros, pit_config,
};

/// Quarantined execution extension trait on [`AssembledDataEnv`] (ADR-008 Stage 3).
///
/// Decouples vertical account-market and LOB-replay methods from the core
/// `AssembledDataEnv` definition so every legacy execution call site is explicit.
pub trait LegacyExecutionEnvExt {
    fn account_daily_source_identity(
        &self,
        market_dataset: &str,
    ) -> Result<AccountDailySourceIdentity, DataError>;

    fn resolve_account_instrument_symbols(
        &self,
        market_dataset: &str,
        visibility: &VisibilityCtx,
        instruments: &[InstrumentId],
        allocation_budget_bytes: usize,
    ) -> Result<Vec<(InstrumentId, String)>, DataError>;

    #[allow(clippy::too_many_arguments)]
    fn account_market_axes(
        &self,
        market_dataset: &str,
        window: DateRange,
        visibility: &VisibilityCtx,
        instruments: &[InstrumentId],
        warmup_span: usize,
        maximum_dates: usize,
        maximum_cells: usize,
    ) -> Result<AccountMarketAxes, DataError>;

    #[allow(clippy::too_many_arguments)]
    fn account_market_snapshot(
        &self,
        market_dataset: &str,
        window: DateRange,
        visibility: &VisibilityCtx,
        instruments: &[InstrumentId],
        warmup_span: usize,
        maximum_dates: usize,
        maximum_cells: usize,
        allocation_budget_bytes: usize,
    ) -> Result<AccountMarketSnapshot, DataError>;

    fn account_rule_snapshot(
        &self,
        rule_catalog: &str,
        visibility: &VisibilityCtx,
        dates: &[TradingDate],
        instruments: &[InstrumentId],
        market_dataset: &str,
        allocation_budget_bytes: usize,
    ) -> Result<AccountRuleSnapshot, DataError>;

    fn capture_portfolio_market_replay(
        &self,
        request: &PortfolioRunRequest,
        target: &PortfolioTargetSnapshot,
        symbols: Vec<(InstrumentId, String)>,
        price_projection: portfolio_pricing::PortfolioSizingPriceProjection,
        chunk_sink: &mut dyn FnMut(
            &lob_replay::PortfolioMarketEventChunk,
        )
            -> Result<lob_replay::PortfolioChunkPublication, PortfolioError>,
    ) -> Result<lob_replay::PortfolioMarketReplayCapture, PortfolioError>;
}

impl LegacyExecutionEnvExt for AssembledDataEnv {
    fn account_daily_source_identity(
        &self,
        market_dataset: &str,
    ) -> Result<AccountDailySourceIdentity, DataError> {
        <Self as account_market::AccountMarketEnvImpl>::account_daily_source_identity_impl(
            self,
            market_dataset,
        )
    }

    fn resolve_account_instrument_symbols(
        &self,
        market_dataset: &str,
        visibility: &VisibilityCtx,
        instruments: &[InstrumentId],
        allocation_budget_bytes: usize,
    ) -> Result<Vec<(InstrumentId, String)>, DataError> {
        <Self as account_market::AccountMarketQueryEnvImpl>::resolve_account_instrument_symbols_impl(
            self,
            market_dataset,
            visibility,
            instruments,
            allocation_budget_bytes,
        )
    }

    fn account_market_axes(
        &self,
        market_dataset: &str,
        window: DateRange,
        visibility: &VisibilityCtx,
        instruments: &[InstrumentId],
        warmup_span: usize,
        maximum_dates: usize,
        maximum_cells: usize,
    ) -> Result<AccountMarketAxes, DataError> {
        <Self as account_market::AccountMarketQueryEnvImpl>::account_market_axes_impl(
            self,
            market_dataset,
            window,
            visibility,
            instruments,
            warmup_span,
            maximum_dates,
            maximum_cells,
        )
    }

    fn account_market_snapshot(
        &self,
        market_dataset: &str,
        window: DateRange,
        visibility: &VisibilityCtx,
        instruments: &[InstrumentId],
        warmup_span: usize,
        maximum_dates: usize,
        maximum_cells: usize,
        allocation_budget_bytes: usize,
    ) -> Result<AccountMarketSnapshot, DataError> {
        <Self as account_market::AccountMarketQueryEnvImpl>::account_market_snapshot_impl(
            self,
            market_dataset,
            window,
            visibility,
            instruments,
            warmup_span,
            maximum_dates,
            maximum_cells,
            allocation_budget_bytes,
        )
    }

    fn account_rule_snapshot(
        &self,
        rule_catalog: &str,
        visibility: &VisibilityCtx,
        dates: &[TradingDate],
        instruments: &[InstrumentId],
        market_dataset: &str,
        allocation_budget_bytes: usize,
    ) -> Result<AccountRuleSnapshot, DataError> {
        <Self as account_market::AccountMarketQueryEnvImpl>::account_rule_snapshot_impl(
            self,
            rule_catalog,
            visibility,
            dates,
            instruments,
            market_dataset,
            allocation_budget_bytes,
        )
    }

    fn capture_portfolio_market_replay(
        &self,
        request: &PortfolioRunRequest,
        target: &PortfolioTargetSnapshot,
        symbols: Vec<(InstrumentId, String)>,
        price_projection: portfolio_pricing::PortfolioSizingPriceProjection,
        chunk_sink: &mut dyn FnMut(
            &lob_replay::PortfolioMarketEventChunk,
        )
            -> Result<lob_replay::PortfolioChunkPublication, PortfolioError>,
    ) -> Result<lob_replay::PortfolioMarketReplayCapture, PortfolioError> {
        <Self as lob_replay::LobReplayEnvImpl>::capture_portfolio_market_replay_impl(
            self,
            request,
            target,
            symbols,
            price_projection,
            chunk_sink,
        )
    }
}
