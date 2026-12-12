//! Stage-1 compatibility shim delegating to promoted core
//! `crate::storage::sources::tushare::backup_listings` (deleted in ADR-024 Stage 2).
pub use crate::storage::sources::tushare::backup_listings::{
    missing_listing_dates, validate_batch,
};
