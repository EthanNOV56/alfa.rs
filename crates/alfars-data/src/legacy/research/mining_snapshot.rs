//! Stage-1 compatibility shim delegating to promoted core
//! `crate::storage::sources::tushare::mining_snapshot` (deleted in ADR-024 Stage 2).
pub(super) use crate::storage::sources::tushare::mining_snapshot::MiningSnapshotEnvImpl;
pub use crate::storage::sources::tushare::mining_snapshot::*;
