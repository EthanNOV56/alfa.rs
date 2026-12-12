//! Core zero-legacy daily style precondition checks (ADR-020 Stage 1a-ii).
//!
//! Tushare Barra daily-style loading delegates through `TushareLegacyHooks`
//! installed in `LegacySessionSlots` when a Tushare lake is bound.

use alfars_core::time::{DateRange, ResearchCtx};

use crate::error::LabError;

pub(crate) fn check_daily_styles_preconditions(
    epoch_load_error: Option<&str>,
    prod_window: Option<DateRange>,
    research_ctx: Option<ResearchCtx>,
) -> Result<ResearchCtx, LabError> {
    if let Some(error) = epoch_load_error {
        return Err(LabError::Lookahead {
            detail: format!("cannot load research epoch: {error}"),
        });
    }
    if prod_window.is_some() {
        return Err(LabError::Lookahead {
            detail: "daily styles require Research mode".into(),
        });
    }
    research_ctx.ok_or_else(|| LabError::Lookahead {
        detail: "set an explicit Research cutoff first".into(),
    })
}
