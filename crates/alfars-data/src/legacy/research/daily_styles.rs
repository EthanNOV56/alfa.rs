//! Stage-1 compatibility shim delegating core style types to
//! `crate::storage::sources::tushare::daily_styles` while retaining legacy-only
//! projection history until ADR-024 Stage 2.

use alfars_core::time::{Timestamp, VisibilityCtx};

use super::universe::UniverseDefinition;
use crate::{AssembledDataEnv, DataError, Pool};

pub use crate::storage::sources::tushare::daily_styles::{
    DailyStyleInput, DailyStyleObservations, DailyStyleSuspensions, EffectiveChannel,
    effective_channel,
};

#[path = "daily_style_history.rs"]
pub(super) mod history;
pub use history::{DailyStyleHistory, ResearchBenchmarkDependencies};
#[path = "daily_style_projection.rs"]
mod projection;
pub use projection::DailyStyleProjection;

fn invalid(detail: impl Into<String>) -> DataError {
    DataError::Contract {
        detail: format!("daily styles: {}", detail.into()),
    }
}

pub(super) trait DailyStylesSuspensionEnvImpl {
    fn daily_style_suspensions_impl(
        &self,
        source: &str,
        dates: &[alfars_core::time::TradingDate],
        symbols: &[String],
        as_of: Timestamp,
        cap: usize,
    ) -> Result<DailyStyleSuspensions, DataError>;

    fn style_suspension_support(
        &self,
        source: &str,
        dates: &[alfars_core::time::TradingDate],
        symbols: &[String],
        as_of: Timestamp,
        cap: usize,
        partial: bool,
    ) -> Result<DailyStyleSuspensions, DataError>;
}

impl DailyStylesSuspensionEnvImpl for AssembledDataEnv {
    fn daily_style_suspensions_impl(
        &self,
        source: &str,
        dates: &[alfars_core::time::TradingDate],
        symbols: &[String],
        as_of: Timestamp,
        cap: usize,
    ) -> Result<DailyStyleSuspensions, DataError> {
        crate::storage::sources::tushare::daily_styles::style_suspension_support(
            self, source, dates, symbols, as_of, cap, false,
        )
    }

    fn style_suspension_support(
        &self,
        source: &str,
        dates: &[alfars_core::time::TradingDate],
        symbols: &[String],
        as_of: Timestamp,
        cap: usize,
        partial: bool,
    ) -> Result<DailyStyleSuspensions, DataError> {
        crate::storage::sources::tushare::daily_styles::style_suspension_support(
            self, source, dates, symbols, as_of, cap, partial,
        )
    }
}

pub(super) trait DailyStylesInputEnvImpl {
    #[allow(
        clippy::too_many_arguments,
        reason = "Stage-1 legacy shim mirrors core AssembledDataEnv::daily_style_input"
    )]
    fn daily_style_input_impl(
        &mut self,
        pool: &Pool,
        visibility: &VisibilityCtx,
        universe: &UniverseDefinition,
        at: Timestamp,
        history_sessions: usize,
        verified_suspensions: bool,
        max_task_allocation_bytes: usize,
    ) -> Result<DailyStyleInput, DataError>;
}

impl DailyStylesInputEnvImpl for AssembledDataEnv {
    fn daily_style_input_impl(
        &mut self,
        pool: &Pool,
        visibility: &VisibilityCtx,
        universe: &UniverseDefinition,
        at: Timestamp,
        history_sessions: usize,
        verified_suspensions: bool,
        max_task_allocation_bytes: usize,
    ) -> Result<DailyStyleInput, DataError> {
        AssembledDataEnv::daily_style_input(
            self,
            pool,
            visibility,
            universe,
            at,
            history_sessions,
            verified_suspensions,
            max_task_allocation_bytes,
        )
    }
}
