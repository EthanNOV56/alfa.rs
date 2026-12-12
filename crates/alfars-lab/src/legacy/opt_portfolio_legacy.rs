//! Policy-quarantined legacy T2/T4 OptRun & PortfolioRun orchestration plane
//! (`ADR-020` Stage 1a-ii).

use alfars_book::legacy::neutral_qp::OptRunRequest;
use alfars_contracts::domain_ids::opt::OptRunId;
use alfars_diag::OptCmpReport;
use alfars_portfolio::legacy::t4::{
    PortfolioRunId, PortfolioRunRecord, PortfolioRunRequest, PreparedPortfolioRun,
};

use crate::error::LabError;
use crate::session::AlfarsLab;

pub mod opt_run;
pub mod portfolio_run;
#[cfg(all(target_os = "linux", any(test, feature = "test-support")))]
pub mod real_opt_fixture;

pub use opt_run::{CommittedOptAccountProjection, OptPreparation, OptRunRecord};
pub use portfolio_run::{
    ReopenedPortfolioPreparation, ResolvedPortfolioPreparationInputs, portfolio_price_projection,
};

/// Extension trait exposing quarantined legacy OptRun and PortfolioRun verbs
/// on core `AlfarsLab`.
pub trait LegacyLabOptExt {
    fn prepare_opt(&mut self, request: OptRunRequest) -> Result<OptPreparation, LabError>;
    fn complete_opt(&mut self, preparation: &OptPreparation) -> Result<OptRunRecord, LabError>;
    fn get_opt(&self, id: &OptRunId) -> Result<OptRunRecord, LabError>;
    fn committed_opt(
        &self,
        id: &OptRunId,
        max_artifact_bytes: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<OptRunRecord, LabError>;
    fn get_opt_committed_for_account(
        &self,
        id: &OptRunId,
        artifact_cap: usize,
        task_cap: usize,
        retained_baseline_bytes: usize,
    ) -> Result<CommittedOptAccountProjection, LabError>;
    fn get_opt_comparison(&self, fingerprint: &str) -> Result<OptCmpReport, LabError>;
    fn prepare_portfolio(
        &mut self,
        request: PortfolioRunRequest,
    ) -> Result<PreparedPortfolioRun, LabError>;
    fn complete_portfolio(
        &mut self,
        prepared: PreparedPortfolioRun,
    ) -> Result<PortfolioRunRecord, LabError>;
    fn get_portfolio(&self, id: &PortfolioRunId) -> Result<PortfolioRunRecord, LabError>;
}

impl LegacyLabOptExt for AlfarsLab {
    fn prepare_opt(&mut self, request: OptRunRequest) -> Result<OptPreparation, LabError> {
        opt_run::prepare_opt_impl(self, request)
    }

    fn complete_opt(&mut self, preparation: &OptPreparation) -> Result<OptRunRecord, LabError> {
        opt_run::complete_opt_impl(self, preparation)
    }

    fn get_opt(&self, id: &OptRunId) -> Result<OptRunRecord, LabError> {
        opt_run::get_opt_impl(self, id)
    }

    fn committed_opt(
        &self,
        id: &OptRunId,
        max_artifact_bytes: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<OptRunRecord, LabError> {
        opt_run::committed_opt_impl(self, id, max_artifact_bytes, max_task_allocation_bytes)
    }

    fn get_opt_committed_for_account(
        &self,
        id: &OptRunId,
        artifact_cap: usize,
        task_cap: usize,
        retained_baseline_bytes: usize,
    ) -> Result<CommittedOptAccountProjection, LabError> {
        opt_run::get_opt_committed_for_account_impl(
            self,
            id,
            artifact_cap,
            task_cap,
            retained_baseline_bytes,
        )
    }

    fn get_opt_comparison(&self, fingerprint: &str) -> Result<OptCmpReport, LabError> {
        opt_run::get_opt_comparison_impl(self, fingerprint)
    }

    fn prepare_portfolio(
        &mut self,
        request: PortfolioRunRequest,
    ) -> Result<PreparedPortfolioRun, LabError> {
        portfolio_run::prepare_portfolio_impl(self, request)
    }

    fn complete_portfolio(
        &mut self,
        prepared: PreparedPortfolioRun,
    ) -> Result<PortfolioRunRecord, LabError> {
        portfolio_run::complete_portfolio_impl(self, prepared)
    }

    fn get_portfolio(&self, id: &PortfolioRunId) -> Result<PortfolioRunRecord, LabError> {
        portfolio_run::get_portfolio_impl(self, id)
    }
}
