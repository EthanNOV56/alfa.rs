//! Research governance & read-only serving plane: `TrialLedger` multi-testing
//! accounting, active declarative `FactorWarehouse` batch runner/diagnostics,
//! and read-only HTTP/1.1 `FactorBoardServer` (`ADR-020`).

pub mod declarative_warehouse;
pub mod factor_board;
pub mod research_profile;
pub mod trial_ledger;
pub(crate) mod warehouse_diag;
pub(crate) mod warehouse_eval;
