//! Stage-1 compatibility shim delegating to promoted core
//! `crate::storage::sources::tushare::official_industry` (deleted in ADR-024 Stage 2).
#[allow(
    unused_imports,
    reason = "Stage-1 shim retained until Stage 2 legacy deletion"
)]
pub(super) use crate::storage::sources::tushare::official_industry::OfficialHistory;
