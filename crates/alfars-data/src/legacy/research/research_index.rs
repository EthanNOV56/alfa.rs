//! Stage-1 compatibility shim delegating to promoted core
//! `crate::storage::sources::tushare::research_index` (deleted in ADR-024 Stage 2).
pub use crate::storage::sources::tushare::research_index::ResearchIndexClose;
pub(super) use crate::storage::sources::tushare::research_index::read_index_close;
