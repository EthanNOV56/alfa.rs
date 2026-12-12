//! Policy-quarantined legacy local mining workflow plane (`ADR-020` Stage 1a-ii).

use std::path::Path;

use crate::error::LabError;
use crate::session::AlfarsLab;

pub mod inputs;
pub mod local_mine;
pub(crate) mod mine_phase;

pub use local_mine::{
    DirectedMineCandidate, MineProviderSelection, MineWorkflowDiscoveryRequest, MineWorkflowId,
    MineWorkflowPreflight, MineWorkflowRequest, MineWorkflowStage, MineWorkflowStatus,
    directed_definition, expand_directed_definitions, insert_directed_definition,
};

/// Extension trait exposing quarantined local mining workflow verbs on core
/// `AlfarsLab`.
pub trait LegacyLabMineExt {
    fn mine_preflight(
        &self,
        request: &MineWorkflowRequest,
    ) -> Result<MineWorkflowPreflight, LabError>;
    fn mine_plan(&mut self, request: MineWorkflowRequest) -> Result<MineWorkflowStatus, LabError>;
    fn mine_status(&self, id: &MineWorkflowId) -> Result<MineWorkflowStatus, LabError>;
    fn mine_discover(
        &mut self,
        id: &MineWorkflowId,
        env_file: Option<&Path>,
    ) -> Result<MineWorkflowStatus, LabError>;
    fn mine_resume(
        &mut self,
        id: &MineWorkflowId,
        env_file: Option<&Path>,
    ) -> Result<MineWorkflowStatus, LabError>;
    fn mine_freeze_and_evaluate(
        &mut self,
        id: &MineWorkflowId,
    ) -> Result<MineWorkflowStatus, LabError>;
}

impl LegacyLabMineExt for AlfarsLab {
    fn mine_preflight(
        &self,
        request: &MineWorkflowRequest,
    ) -> Result<MineWorkflowPreflight, LabError> {
        local_mine::mine_preflight_impl(self, request)
    }

    fn mine_plan(&mut self, request: MineWorkflowRequest) -> Result<MineWorkflowStatus, LabError> {
        local_mine::mine_plan_impl(self, request)
    }

    fn mine_status(&self, id: &MineWorkflowId) -> Result<MineWorkflowStatus, LabError> {
        local_mine::mine_status_impl(self, id)
    }

    fn mine_discover(
        &mut self,
        id: &MineWorkflowId,
        env_file: Option<&Path>,
    ) -> Result<MineWorkflowStatus, LabError> {
        local_mine::mine_discover_impl(self, id, env_file)
    }

    fn mine_resume(
        &mut self,
        id: &MineWorkflowId,
        env_file: Option<&Path>,
    ) -> Result<MineWorkflowStatus, LabError> {
        local_mine::mine_resume_impl(self, id, env_file)
    }

    fn mine_freeze_and_evaluate(
        &mut self,
        id: &MineWorkflowId,
    ) -> Result<MineWorkflowStatus, LabError> {
        local_mine::mine_freeze_and_evaluate_impl(self, id)
    }
}
