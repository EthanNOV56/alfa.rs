//! L3 Depth-2 research session orchestrator: research epoch `cutoff`
//! enforcement, pure declarative `DataSpec` / `PipelineRunner` execution,
//! trial-ledger governance, declarative factor warehouse, and policy-quarantined
//! legacy W1/W2/W3/CR-082/T4 task-graph workflows (`ADR-020` Stage 1a-ii).

#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::panic))]

mod daily_styles;
pub mod dataspec;
pub mod declarative_warehouse;
pub mod ephemeral_eval;
mod error;
pub mod factor_board;
pub mod factor_cache;
pub mod factor_corr;
pub mod factor_library;
pub mod factor_matrix;
pub mod factor_postprocess;
mod gates;
pub mod legacy;
pub mod live_predict;
pub mod ml_bundle;
pub mod modeling;
mod ops;
pub(crate) mod parallel;
pub mod pipeline;
pub mod pipeline_runner;
pub mod pseudo_prod_intraday;
mod release;
pub mod reports;
pub mod research_opt;
mod research_termination;
pub mod session;
pub mod t2_weights;
pub mod tearsheet;
pub mod trial_ledger;

pub use alfars_contracts::domain_ids::distributed::DistributedResearchErrorCode;
pub use dataspec::factor_record::{
    FactorPanelLineage, FactorValueProvenance, FactorValueRecord, LabDataEnv,
};
pub use declarative_warehouse::{
    DeclarativeAliasRecord, DeclarativeBatchOptions, DeclarativeCandidateInput,
    DeclarativeDisposition, DeclarativeFactorBatchReport, DeclarativeFactorHistory,
    DeclarativeFactorPage, DeclarativeFactorRecord, DeclarativeFactorWarehouse,
    DeclarativeFamilyPolicy, DeclarativeFreshness, DeclarativeLifecycle, DeclarativeOosVerdict,
    DeclarativePowerStatus, DeclarativeReservation, DeclarativeWarehouseConfig,
    DeclarativeWarehouseSummary, DistributionSummaryPayload, FactorRole, IcDecayHorizonStats,
    NearestPeerEntry, PersistedCorrMatrixView, QuantileBucketStats, QuantileProfilePayload,
    YearlyIcStats, run_declarative_revise_policy, run_declarative_test_batch,
};
pub use error::{LabError, LabPortfolioErrorKind, ResearchBundleError};
pub use factor_board::{FactorBoardConfig, FactorBoardServer};
pub use factor_corr::{
    FactorCorrMatrixReport, FactorCorrMethod, FactorCorrRequest, compute_factor_corr_matrix,
};
pub use gates::{
    CheckStatus, GateKind, GateReport, GateRequest, GateVerdict, PreflightCheck, PreflightReport,
};
pub use ml_bundle::{
    BundleTransform, DesensitizedExportRequest, DesensitizedExportResult, DesensitizedImportResult,
    export_desensitized_bundle, import_desensitized_predictions,
    import_desensitized_predictions_npy, import_desensitized_predictions_npy_bytes,
    verify_desensitized_bundle_dir,
};
pub use modeling::{
    LabelMissingKind, LabelPanelEvidence, LabelPanelWire, OnlineExpertResearchOptions,
    OnlineExpertResearchResult, ResearchLgbmOptions, ResearchLinearOptions, StratLgbmResearch,
    StratLinearResearch, StratLinearWindow, StratPreview, StratResearchWindow,
};
pub use ops::{ErrorDisposition, IncidentProtocol, TelemetryEvent, TelemetryKind, WatchdogReport};
pub use pseudo_prod_intraday::{
    IntradayDayExecutionRequest, IntradayDayExecutionResult, IntradayExecutionAttribution,
    IntradayMatchIndex, IntradayMatchMode, IntradayReplayConfig, IntradayReplayResult,
    IntradayStepOptions, execute_intraday_rebalance_step,
    execute_intraday_rebalance_step_with_options, load_intraday_match_index, merge_attribution,
};
pub use release::{
    DeploymentRecord, ReleasePlan, ReleaseStep, ReleaseStepKind, RollbackPlan, StepStatus,
};
pub use reports::{ContractMultiplierSpec, resolve_contract_multipliers};
pub use session::{
    AlfarsLab, CachedPostprocessContext, DirectLabBuildResult, DynamicUniverseDef, IndustrySpec,
    SessionCachedMarket, SessionCachedPostprocess, SessionSourceDigestCache,
};
pub use t2_weights::{
    CommissionAndExtraRates, cn_ashare_pit_cost, cn_ashare_pit_statutory_rates, cn_cb_pit_cost,
    resolve_commission_and_extra_rates,
};
pub use trial_ledger::{
    FactorLedgerEntryWithFdr, FactorLedgerSummary, FactorTrialRecord, StrategyLedgerEntryWithDsr,
    StrategyLedgerSummary, StrategyTrialRecord, TestUnsealRecord, TestUnsealSummary, TrialLedger,
    TrialLedgerConfig, TrialLedgerMode, TrialScopeKey, TrialSplitRole,
};

/// Crate-internal streaming SHA-256 wrapper delegating strictly to L0a `Sha256Sink`
/// (ADR-020 Stage 1a: eliminates raw `sha2` dependency from `alfars-lab`).
pub(crate) struct Sha256Hasher(alfars_core::codec::canonical_json::Sha256Sink);

impl Sha256Hasher {
    pub(crate) fn new() -> Self {
        Self(alfars_core::codec::canonical_json::Sha256Sink::new())
    }

    pub(crate) fn update(&mut self, bytes: impl AsRef<[u8]>) {
        let _ = std::io::Write::write_all(&mut self.0, bytes.as_ref());
    }

    pub(crate) fn finalize(self) -> [u8; 32] {
        self.0.finish().1
    }

    pub(crate) fn finalize_hex(self) -> String {
        alfars_core::ids::Sha256Hex::<()>::from_bytes(self.finalize()).into_inner()
    }

    pub(crate) fn digest(bytes: impl AsRef<[u8]>) -> [u8; 32] {
        let mut h = Self::new();
        h.update(bytes);
        h.finalize()
    }

    pub(crate) fn digest_hex(bytes: impl AsRef<[u8]>) -> String {
        alfars_core::ids::Sha256Hex::<()>::from_bytes(Self::digest(bytes)).into_inner()
    }
}
