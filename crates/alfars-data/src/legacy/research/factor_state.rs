//! Stage-1 compatibility shim delegating to promoted core
//! `crate::storage::sources::tushare::factor_state` (deleted in ADR-024 Stage 2).
pub(crate) use crate::storage::sources::tushare::factor_state::suspension_row_blocks_benchmark;
pub use crate::storage::sources::tushare::factor_state::*;
pub(super) use crate::storage::sources::tushare::factor_state::{
    FactorStateEnvImpl, execution_listing_dates, execution_listing_workspace,
};

use alfars_core::time::Frequency;

use crate::{BoundCalendar, DataError};

/// Quarantined research extension trait on [`BoundCalendar`] (Stage-1 shim; deleted in Stage 2).
pub trait LegacyResearchBoundCalendarExt {
    fn annualization_wire(&self, frequency: &Frequency)
    -> Result<CalendarAnnualization, DataError>;
}

impl LegacyResearchBoundCalendarExt for BoundCalendar {
    fn annualization_wire(
        &self,
        frequency: &Frequency,
    ) -> Result<CalendarAnnualization, DataError> {
        BoundCalendar::annualization_wire(self, frequency)
    }
}
