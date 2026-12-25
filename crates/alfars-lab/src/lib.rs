//! L3 Depth-2 research session orchestrator: research epoch `cutoff`
//! enforcement, pure declarative `DataSpec` / `PipelineRunner` execution,
//! trial-ledger governance, and declarative factor warehouse (`ADR-020` / `ADR-024`).

#![forbid(unsafe_code)]
#![deny(unreachable_pub)]
#![cfg_attr(
    not(test),
    deny(
        unused_crate_dependencies,
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

pub mod data;
mod error;
pub mod execution;
pub mod factors;
pub mod governance;
pub mod intraday_research;
pub mod modeling;
pub(crate) mod parallel;
pub mod pipeline;
pub mod session;

/// Report compile-time optional feature availability for this `alfars-lab` build.
#[must_use]
pub fn compiled_features() -> std::collections::BTreeMap<&'static str, bool> {
    std::collections::BTreeMap::from([
        ("gpu", cfg!(feature = "gpu")),
        ("nn", alfars_learn::nn_feature_enabled()),
        ("nn_wgpu", cfg!(feature = "nn-wgpu")),
        ("nn_cuda", cfg!(feature = "nn-cuda")),
    ])
}

pub use alfars_contracts::domain_ids::distributed::DistributedResearchErrorCode;
pub use data::{FactorPanelLineage, FactorValueProvenance, FactorValueRecord, LabDataEnv};
pub use error::{LabError, LabPortfolioErrorKind, ResearchBundleError};
pub use execution::intraday::{
    IntradayDayExecutionRequest, IntradayDayExecutionResult, IntradayExecutionAttribution,
    IntradayMatchIndex, IntradayMatchMode, IntradayReplayConfig, IntradayReplayResult,
    IntradayStepOptions, execute_intraday_rebalance_step,
    execute_intraday_rebalance_step_with_options, load_intraday_match_index, merge_attribution,
};
pub use execution::reports::{ContractMultiplierSpec, resolve_contract_multipliers};
pub use execution::t2_weights::{
    CommissionAndExtraRates, cn_ashare_pit_cost, cn_ashare_pit_statutory_rates, cn_cb_pit_cost,
    normalize_weighted_benchmark_matrix, resolve_commission_and_extra_rates,
    run_weighted_benchmark,
};
pub use factors::corr::{
    FactorCorrMatrixReport, FactorCorrMethod, FactorCorrRequest, compute_factor_corr_matrix,
};
pub use factors::matrix::{ChunkedFactorEvalOptions, ChunkedFactorEvalOutcome};
pub use factors::orth_ic::{
    BatchOrthIcReport, BatchOrthIcRequest, BatchOrthIcRow, evaluate_batch_orthogonal_ic,
};
pub use governance::declarative_warehouse::{
    DeclarativeAliasRecord, DeclarativeBatchOptions, DeclarativeCandidateInput,
    DeclarativeDisposition, DeclarativeFactorBatchReport, DeclarativeFactorHistory,
    DeclarativeFactorPage, DeclarativeFactorRecord, DeclarativeFactorWarehouse,
    DeclarativeFamilyPolicy, DeclarativeFreshness, DeclarativeLifecycle, DeclarativeOosVerdict,
    DeclarativePowerStatus, DeclarativeReservation, DeclarativeWarehouseConfig,
    DeclarativeWarehouseSummary, DistributionSummaryPayload, FactorRole, IcDecayHorizonStats,
    NearestPeerEntry, PersistedCorrMatrixView, QuantileBucketStats, QuantileProfilePayload,
    YearlyIcStats, derive_canonical_factor_definition_id, run_declarative_revise_policy,
    run_declarative_test_batch,
};
pub use governance::factor_board::{FactorBoardConfig, FactorBoardServer};
pub use governance::research_profile::{
    ChronologicalFold, FactorDateRange, FactorResearchProfile, derive_cn_daily_research_scope_id,
    load_factor_warehouse_config,
};
pub use governance::trial_ledger::{
    FactorBatchTrialOutcome, FactorLedgerEntryWithFdr, FactorLedgerSummary, FactorTrialRecord,
    StrategyBatchTrialInput, StrategyLedgerEntryWithDsr, StrategyLedgerSummary,
    StrategyTrialRecord, TestUnsealRecord, TestUnsealSummary, TrialLedger, TrialLedgerConfig,
    TrialLedgerMode, TrialScopeKey, TrialSplitRole, canonical_expr_hash,
};
pub use intraday_research::{
    CrossImpactResearchReport, IntradayDayOfiReport, IntradayResearchLab, IntradaySymbolOfiReport,
};
pub use modeling::ml_bundle::{
    BundleTransform, DesensitizedExportRequest, DesensitizedExportResult, DesensitizedImportResult,
    LabDesensitizedBundleRequest, export_desensitized_bundle, import_desensitized_predictions,
    import_desensitized_predictions_npy, import_desensitized_predictions_npy_bytes,
    verify_desensitized_bundle_dir,
};
pub use modeling::research_opt::OptTradeRow;
pub use modeling::{
    LabelMissingKind, LabelPanelEvidence, LabelPanelWire, OnlineExpertResearchOptions,
    OnlineExpertResearchResult, ResearchLgbmOptions, ResearchLinearOptions, ResearchNeuralOptions,
    StratLgbmResearch, StratLinearResearch, StratLinearWindow, StratNeuralResearch,
    StratNeuralWindow, StratPreview, StratResearchWindow,
};
pub use session::gates::{
    CheckStatus, GateKind, GateReport, GateRequest, GateVerdict, PreflightCheck, PreflightReport,
};
pub use session::runtime::{
    DeploymentRecord, ErrorDisposition, IncidentProtocol, ReleasePlan, ReleaseStep,
    ReleaseStepKind, RollbackPlan, StepStatus, TelemetryEvent, TelemetryKind, WatchdogReport,
};
pub use session::{
    AlfarsLab, CachedPostprocessContext, DirectLabBuildResult, DynamicUniverseDef,
    InMemoryLabState, IndustrySpec, PitUniverseSummary, SessionCachedMarket,
    SessionCachedPostprocess, SessionSourceDigestCache,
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
