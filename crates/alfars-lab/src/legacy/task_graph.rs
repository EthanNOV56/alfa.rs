//! Policy-quarantined legacy TaskGraph / scheduler / records / Tushare-hooks
//! subtree (`ADR-020` Stage 1a-ii).

#[cfg(test)]
mod datasync_tests;
#[cfg(test)]
mod factor_matrix_parity_tests;
pub mod lab_methods;
#[cfg(test)]
mod lane4_tests;
pub mod records;
pub mod research;
pub(crate) mod research_stage_cache;
pub mod scheduler;
pub mod tushare_hooks;

pub use lab_methods::{DiagReport, LegacyLabTaskGraphExt, Report};
pub use records::{
    BacktestRunRecord, BookRecord, ExecutionReconcileReport, FactorBacktestRecord,
    FactorBacktestSpec, FactorTagStore, FactorValueRecord, MatrixScreenRecord, PortfolioRecord,
    StoredPlanJson, StoredTarget, SyncReport,
};
pub use research::{CancelPolicy, PreemptionPolicy, ResearchBatch};
pub use scheduler::{
    ErrorClass, FactorDataRefs, FactorPoolInput, FactorUniverseMask, FactorUniverseSelection,
    LabDataEnv, PoolRef, RetryPolicy, RunReport, TaskGraph, TaskId, TaskKind, TaskSpec, TaskState,
    materialize_dataset_columns_on_demand,
};
pub use tushare_hooks::LegacyLabDataExt;
