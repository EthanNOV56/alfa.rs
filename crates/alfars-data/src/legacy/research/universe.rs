//! Stage-1 compatibility shim delegating to promoted core
//! `crate::storage::sources::tushare::universe` (deleted in ADR-024 Stage 2).
pub(super) use crate::storage::sources::tushare::universe::UniverseEnvImpl;
pub use crate::storage::sources::tushare::universe::*;
