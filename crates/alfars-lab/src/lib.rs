//! Lab orchestrator: research epoch `cutoff` enforcement, task DAG scheduling,
//! persistence-backed state, audit trails, and public factor catalog management.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::panic))]

mod account_backtest;
mod daily_styles;
pub mod dataspec;
#[cfg(test)]
mod datasync_tests;
pub mod declarative_warehouse;
pub mod ephemeral_eval;
mod error;
pub mod factor_board;
pub mod factor_cache;
pub mod factor_corr;
pub mod factor_library;
pub mod factor_matrix;
pub mod factor_onboarding;
pub mod factor_postprocess;
mod factor_research;
#[doc(hidden)]
pub mod factor_warehouse;
mod gates;
pub mod live_predict;
mod local_mine;
mod local_mine_inputs;
pub(crate) mod mine_phase;
pub mod ml_bundle;
mod ops;
mod opt_run;
pub mod package;
pub mod paper;
pub(crate) mod parallel;
pub mod pipeline;
pub mod pipeline_runner;
mod portfolio_run;
pub mod pseudo_prod_intraday;
#[cfg(all(target_os = "linux", any(test, feature = "test-support")))]
#[path = "real_opt_fixture_tests.rs"]
#[doc(hidden)]
pub mod real_opt_fixture;
pub mod records;
mod release;
pub mod reports;
mod research;
mod research_bundle;
#[cfg_attr(
    not(target_os = "linux"),
    path = "research_bundle_transport_unsupported.rs"
)]
mod research_bundle_transport;
pub mod research_opt;
mod research_stage_cache;
mod research_termination;
pub mod scheduler;
mod strat_catalog;
mod strat_catalog_source;
mod strat_feature_columns;
pub mod strat_label;
mod strat_lgbm_research;
mod strat_library;
mod strat_linear_research;
mod strat_online_research;
mod strat_preview;
mod strat_run;
pub mod t2_weights;
pub mod tearsheet;
pub mod trial_ledger;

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
pub use factor_board::{FactorBoardConfig, FactorBoardServer};
pub use ml_bundle::{
    BundleTransform, DesensitizedExportRequest, DesensitizedExportResult, DesensitizedImportResult,
    export_desensitized_bundle, import_desensitized_predictions,
    import_desensitized_predictions_npy, import_desensitized_predictions_npy_bytes,
    verify_desensitized_bundle_dir,
};
pub use pseudo_prod_intraday::{
    IntradayDayExecutionRequest, IntradayDayExecutionResult, IntradayExecutionAttribution,
    IntradayMatchIndex, IntradayMatchMode, IntradayReplayConfig, IntradayReplayResult,
    IntradayStepOptions, execute_intraday_rebalance_step,
    execute_intraday_rebalance_step_with_options, load_intraday_match_index, merge_attribution,
};
pub use reports::{ContractMultiplierSpec, resolve_contract_multipliers};

pub use factor_corr::{
    FactorCorrMatrixReport, FactorCorrMethod, FactorCorrRequest, compute_factor_corr_matrix,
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

pub use strat_catalog::{StratCatalogSelection, StratCatalogSelectionSummary};
pub use strat_catalog_source::StratCatalogPlanSummary;
pub use strat_lgbm_research::{
    ResearchLgbmOptions, StratFactorBenchmark, StratFactorBenchmarks, StratLgbmResearch,
    StratResearchBacktest,
};
pub use strat_library::{StratLibrarySelection, StratLibrarySelectionSummary};
pub use strat_linear_research::{ResearchLinearOptions, StratLinearResearch, StratLinearWindow};
pub use strat_online_research::{OnlineExpertResearchOptions, OnlineExpertResearchResult};
pub use strat_preview::StratPreview;

pub use account_backtest::PreparedAccountBacktest;
pub use opt_run::{OptPreparation, OptRunRecord};
#[cfg(test)]
pub use portfolio_run::portfolio_price_projection;

use std::collections::HashMap;
use std::sync::Mutex;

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

use alfars_audit::exchange::{ExchangeAuditEntry, ExchangeKind};
use alfars_audit::{AuditEngine, AuditEventKind, AuditPayload};
use alfars_contracts::domain_ids::audit::ArchiveId;
use alfars_core::ids::InstrumentId;
use alfars_core::time::{
    Clock, Date, DateRange, ProdCtx, PseudoProdCtx, ResearchCtx, ResearchCutoff, Timestamp,
    TradingDate,
};
use alfars_data::DataPool;
use alfars_data::legacy::research::LegacyResearchEnvExt;
use alfars_data::legacy::research::universe::{UniverseDefinition, UniverseError, UniverseLake};
use alfars_executor::legacy::matching::ExecSessionId;
use alfars_expr::OperatorRegistry;
use alfars_expr::legacy::registry::{
    CoverageDecl, DependencyGraph, FactorContract, FactorRegistry, MarketParams, MarketParamsDecl,
    PremiseDecl,
};
use alfars_persistence::{
    Checkpoint, CheckpointStore, PersistenceError, PersistenceStore,
    ResearchLocalPersistenceConfig, ResearchLocalPersistenceStore,
};

pub use alfars_contracts::domain_ids::distributed::DistributedResearchErrorCode;
pub use error::{LabError, LabPortfolioErrorKind, ResearchBundleError};
pub use factor_research::load_factor_warehouse_config;
pub use factor_research::{
    CandidateDisposition, FactorBatchAllocationBudget, FactorBatchAllocationStage,
    FactorBatchEntry, FactorBatchOperation, FactorBatchReport, FactorBatchResourcePlan,
    FactorBatchSpec, FactorCandidateSpec, FactorHistory, FactorLifecycleUpdate,
    FactorResearchProfile, FactorWarehousePage, FactorWarehouseRecord,
};
pub use factor_research::{
    FactorBatchTaskRequest, FactorBatchTestRequest, FactorPolicyRevisionRequest,
};
pub use gates::{
    CheckStatus, GateKind, GateReport, GateRequest, GateVerdict, PreflightCheck, PreflightReport,
};
pub use local_mine::{
    DirectedMineCandidate, MineProviderSelection, MineWorkflowDiscoveryRequest, MineWorkflowId,
    MineWorkflowPreflight, MineWorkflowRequest, MineWorkflowStage, MineWorkflowStatus,
    directed_definition, expand_directed_definitions, insert_directed_definition,
};
pub use ops::{ErrorDisposition, IncidentProtocol, TelemetryEvent, TelemetryKind, WatchdogReport};
pub use package::{ArtifactMeta, FactorPackageRelease, PackagedAdmissionEvidence, ResearchPackage};
pub use paper::{PaperReport, PaperSession, PlanId};
pub use release::{
    DeploymentRecord, ReleasePlan, ReleaseStep, ReleaseStepKind, RollbackPlan, StepStatus,
};
pub use research::{CancelPolicy, PreemptionPolicy, ResearchBatch};
pub use research_bundle::{
    RESEARCH_BUNDLE_FORMAT, RESEARCH_BUNDLE_FORMAT_VERSION, RESEARCH_BUNDLE_ID_PREFIX,
    RESEARCH_BUNDLE_MEDIA_TYPE, ResearchBundleArchitecture, ResearchBundleCodeHash,
    ResearchBundleCodeHashRole, ResearchBundleComposition, ResearchBundleEdge,
    ResearchBundleEdgeRole, ResearchBundleEdgeTarget, ResearchBundleEndianness,
    ResearchBundleExecutionTarget, ResearchBundleImportReceipt, ResearchBundleLimits,
    ResearchBundleManifest, ResearchBundleOperatingSystem, ResearchBundleOwnerCodec,
    ResearchBundleOwnerDescriptor, ResearchBundleOwnerKind, ResearchBundleProducer,
    ResearchBundleRoot, ResearchBundleRootRecord,
};
#[cfg(test)]
pub use scheduler::retained_mine_performance_fixture;
#[cfg(test)]
pub use scheduler::run_strat;
pub use scheduler::{
    ConcurrencyRule, ErrorClass, RetryPolicy, RunReport, TaskGraph, TaskId, TaskKind, TaskSpec,
    TaskState,
};
pub use scheduler::{encode_portfolio_request_envelope, portfolio_request_from_task};

/// Union of task-artifact reports (lab-surface §1.8, cr-039 B5); B5 grows
/// members stage by stage.
// The MatrixScreen variant carries the layered + long-short family
// (cr-058 v6/v9: Vec<LayerScreenRecord> + nested legs) — by far the largest
// variant. Boxing would touch every `Report` construction/match site for a
// size-only concern; the enum is projected (cloned) at the binding edge,
// never hot-moved. Allowed with the rationale above; cr-060 (Panel family)
// will shrink the record again.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq)]
pub enum Report {
    Reservation(alfars_expr::legacy::registry::FactorReservation),
    Diag(DiagReport),
    Strat(alfars_strat::legacy::factor_warehouse::StratRecord),
    Opt(crate::OptRunRecord),
    Book(crate::records::BookRecord),
    LegacyPortfolio(crate::records::PortfolioRecord),
    Portfolio(alfars_portfolio::legacy::t4::PortfolioRunRecord),
    FactorRun(crate::records::FactorValueRecord),
    Backtest(crate::records::BacktestRunRecord),
    AccountBacktest(alfars_executor::legacy::account_matrix::AccountBacktestRecord),
    MatrixScreen(crate::records::MatrixScreenRecord),
    FactorBacktest(crate::records::FactorBacktestRecord),
    Reconcile(crate::records::ExecutionReconcileReport),
    // cr-057beta §F: the sync receipt is none of the factor/book/portfolio
    // surfaces, and `RunReport` is the task-execution surface (`rerun`'s
    // return), not an artifact projection — hence the small additive
    // variant rather than a reuse.
    Sync(crate::records::SyncReport),
    FactorBatch(FactorBatchReport),
    Mine(alfars_mine::MineRunRecord),
}

#[derive(Debug, Clone, PartialEq)]
pub struct DiagReport {
    pub factor_id: String,
    pub ic: Option<f64>,
    pub icir: Option<f64>,
    /// cr-068: share of IC > 0 days (None when the series has < 2 days).
    pub ic_positive_ratio: Option<f64>,
    /// cr-068 (I-19): per-day cross-sectional Rank IC series as
    /// (trading-day, ic) pairs.
    pub ic_series: Vec<(u64, f64)>,
    pub decay: Option<String>,
    pub sample_size: usize,
    /// cr-068: the T1 screen consumption section, re-materialized from the
    /// artifact wire (None = IC-family-only report, the screen=None form).
    pub screen: Option<alfars_diag::legacy::screen::ScreenSection>,
    /// CR-072a strict report. Legacy fields above remain populated only for
    /// the pre-CR-072 compatibility artifact.
    pub strict: Option<alfars_diag::legacy::factor_evidence::StrictFactorTestReport>,
}

use records::FactorTagStore;
use scheduler::StoredGraph;

/// cr-055: checkpoint key of the persisted research epoch record.
const EPOCH_KEY: &str = "lab.epoch";

/// cr-061: checkpoint key of the persisted named universe definitions —
/// JSON map `name -> UniverseDefinition` (base/excludes + define-time axis
/// and ingredient fingerprints).
const UNIVERSES_KEY: &str = "lab.universes";

/// cr-055 epoch record format: JSON under checkpoint key `lab.epoch` —
/// `{"cutoff": [cutoff_micros, generation] | null, "data_range": {"start": <days>, "end": <days>} | null}`.
/// `cutoff: null` = epoch not yet adjudicated (a first run is normal); the
/// lab adjudicates cutoffs at instants (`set_cutoff(Timestamp)`).
#[derive(serde::Serialize, serde::Deserialize)]
struct LabEpoch {
    cutoff: Option<(u64, u32)>,
    data_range: Option<DateRange>,
}

/// cr-055 (T3): checkpoint key of the persisted pseudo-prod acceptance
/// record (the promotion-chain metadata).
const PP_ACCEPTANCE_KEY: &str = "lab.pp_acceptance";
/// cr-055 (T3) pseudo-prod acceptance record format: JSON under checkpoint
/// key `lab.pp_acceptance` —
/// `{"cutoff_micros": u64, "generation": u32, "data_version": str, "git_hash": str, "eval_start_days": u32, "eval_end_days": u32}`.
/// The artifact binding (cutoff, generation, data_version, git hash)
/// travels with the record (cr-052 I-30 philosophy).
#[derive(serde::Serialize, serde::Deserialize)]
struct PpAcceptance {
    cutoff_micros: u64,
    generation: u32,
    data_version: String,
    git_hash: String,
    eval_start_days: u32,
    eval_end_days: u32,
}

/// Lab orchestration handle: the only control-flow exit (lab-surface §1.1).
/// B4 finalizes the constructor as owned dependencies so the handle is
/// `'static` (PyO3 projection); time configuration stays behind
/// `set_cutoff`/`set_data_range`.
/// Declarative dynamic per-(date, symbol) PIT universe definition (AF-034).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DynamicUniverseDef {
    pub name: String,
    pub expr: String,
    pub parent: Option<String>,
}

pub struct AlfarsLab {
    closed: bool,
    clock: Box<dyn Clock>,
    persistence: LabPersistence,
    audit: AuditEngine,
    cutoff: Option<Timestamp>,
    // cr-055: research epoch generation — first set_cutoff yields 0, every
    // re-set bumps it. The (cutoff, generation) pair persists under the
    // `lab.epoch` checkpoint and reloads at construction (epoch continuity
    // across restarts; a restart must not launder the generation stain
    // chain).
    generation: u32,
    data_range: Option<DateRange>,
    // cr-055: corrupt/unreadable epoch metadata is held here and surfaces as
    // an explicit Err at the first consumption point (fail-closed — never a
    // silent reset to a fresh epoch, never a panic).
    epoch_load_error: Option<String>,
    /// cr-058 v6: query-time universe filter (set_universe) — read-back via
    /// `universe()`; the parsed symbol set lives in the data env.
    universe: Option<String>,
    /// cr-066 fail-closed surfacing: the most recent node error swallowed
    /// by `run_graph` (submit is enqueue-and-run by design) — `result()`
    /// carries it when the graph produced no artifact, so the user sees
    /// the real reason instead of a generic "no report artifact".
    last_node_error: Option<String>,
    next_graph: u64,
    graphs: HashMap<TaskId, StoredGraph>,
    telemetry: Vec<TelemetryEvent>,
    registry: FactorRegistry,
    tags: FactorTagStore,
    // cr-045 (T6 batch 1): production dual-control-plane state.
    data_pool: Option<DataPool>,
    // cr-057beta §B: the from_config-assembled data environment
    // (Feed/Pool/Archive/Registry + the long-lived row-face Pool) retained
    // by the lab — the DataSync/FactorRun stations reach the data face
    // through it. None under from_env construction (no config, no env); the
    // DataSync station is then an explicit Err, never a panic.
    data_env: Option<scheduler::LabDataEnv>,
    research_termination:
        Option<Option<std::sync::Arc<alfars_data::legacy::research::TerminationNoticeSnapshot>>>,
    factor_warehouse: Option<alfars_warehouse::FactorWarehouseStore>,
    factor_research_profile: Option<FactorResearchProfile>,
    onboarding_inputs: Option<(
        String,
        std::sync::Arc<alfars_data::legacy::research::factor_inputs::DailyFactorInputs>,
    )>,
    strat_model_versions: Mutex<
        HashMap<
            alfars_strat::legacy::factor_warehouse::ModelId,
            Vec<alfars_strat::legacy::factor_warehouse::ModelVersion>,
        >,
    >,
    capital: Option<f64>,
    next_plan: u64,
    next_session: u64,
    // cr-046 (T6 batch 2): exchange/deployment identity and state.
    profile: Option<String>,
    role: Option<String>,
    staging_versions: HashMap<String, Vec<String>>,
    approved: HashMap<String, Vec<String>>,
    last_deployed: Option<(String, String, String)>, // (package_id, version, reference_data_version)
    // cr-055 (T1): P-lane replay window (assembly/deployment configuration
    // input; the P/PP mutual-exclusion check lands with T3).
    prod_window: Option<DateRange>,
    scheduler_checkpoint_store: Option<ResearchLocalPersistenceStore>,
    budget_max_bytes: Option<u64>,
    budget_max_threads: Option<usize>,
    participation_cache: Option<CachedParticipationMask>,
    pub market_cache: Option<t2_weights::SessionCachedMarket>,
    pub postprocess_cache: Option<factor_postprocess::SessionCachedPostprocess>,
    pub source_digest_cache: factor_cache::SessionSourceDigestCache,
    /// Dynamic per-(date, symbol) PIT field/expression universe masks registered
    /// via `lab.universe.from_field(name, expr)`.
    /// Dynamic per-(date, symbol) PIT universe specs (`name -> DynamicUniverseDef`)
    /// registered via `lab.universe.from_field(...)` or `lab.universe.register(...)`.
    field_universes: std::collections::BTreeMap<String, DynamicUniverseDef>,
    /// Optional opt-in cross-session asset-scoped 3-ledger trial governance handle (`AF-062`).
    /// Defaults to `None` (`TrialLedgerMode::Off` — zero disk I/O).
    trial_ledger: Option<trial_ledger::TrialLedger>,
    /// Optional declarative asset-agnostic FactorWarehouse for `from_data_spec` labs (`AF-107`).
    declarative_factor_warehouse: Option<declarative_warehouse::DeclarativeFactorWarehouse>,
    /// Optional full static exchange trading calendar (sorted epoch-days, `AF-066`)
    /// retained across cutoff truncation so `cal_trading_days_between` resolves
    /// post-cutoff contract maturity/call dates without leaking future market data.
    static_calendar_days: Option<std::sync::Arc<[i32]>>,
}

struct CachedParticipationMask {
    universe_name: String,
    resolved_base: String,
    sorted_excludes: Vec<String>,
    window_start: Date,
    window_end: Date,
    cutoff: Option<Timestamp>,
    mask: serde_json::Value,
    selection: serde_json::Value,
    axis: Vec<String>,
    bytes: u64,
}

/// The Lab persistence split is intentionally closed: legacy Labs retain the
/// process-local store, while research handoff Labs retain the lifetime-locked
/// durable store.  The durable handle never converts to a `PersistenceStore`.
enum LabPersistence {
    Memory(PersistenceStore),
    ResearchLocal(ResearchLocalPersistenceStore),
}

impl LabPersistence {
    fn checkpoint_store(&self) -> CheckpointStore {
        match self {
            Self::Memory(store) => CheckpointStore::new(store),
            Self::ResearchLocal(store) => CheckpointStore::from_research_local(store),
        }
    }
}

/// Extract the full static exchange trading calendar from a [`BoundCalendar`]
/// as sorted epoch-days (`Arc<[i32]>`) for Expr DSL `cal_trading_days_between`
/// injection (`AF-066`).
pub(crate) fn bound_calendar_epoch_days(
    calendar: &alfars_data::BoundCalendar,
) -> Option<std::sync::Arc<[i32]>> {
    let range = DateRange::new(Date::from_days(0), Date::from_days(u32::MAX))?;
    let days = calendar.semantics().trading_days_in(range);
    if days.is_empty() {
        return None;
    }
    let vec: Vec<i32> = days.iter().map(|d| d.days() as i32).collect();
    Some(std::sync::Arc::from(vec.into_boxed_slice()))
}

impl AlfarsLab {
    pub fn is_closed(&self) -> bool {
        self.closed
    }

    pub fn ensure_open(&self) -> Result<(), LabError> {
        if self.closed {
            Err(LabError::Internal("Lab is closed".into()))
        } else {
            Ok(())
        }
    }

    /// Mutable access is exclusive in Rust. The Python owner additionally
    /// uses try_lock so a concurrent mutation cannot be interrupted by close.
    pub fn close(&mut self) -> Result<(), LabError> {
        if self.closed {
            return Ok(());
        }
        self.onboarding_inputs = None;
        self.data_env = None;
        self.data_pool = None;
        self.factor_warehouse = None;
        self.factor_research_profile = None;
        self.scheduler_checkpoint_store = None;
        self.persistence = LabPersistence::Memory(PersistenceStore::new(
            alfars_core::ids::StorageHandle::new(0),
            "closed".into(),
        ));
        self.strat_model_versions = Mutex::new(HashMap::new());
        self.registry = FactorRegistry::new(&DependencyGraph::new(), &OperatorRegistry::platform());
        self.tags = FactorTagStore::new();
        self.graphs.clear();
        self.telemetry.clear();
        self.staging_versions.clear();
        self.approved.clear();
        self.cutoff = None;
        self.data_range = None;
        self.participation_cache = None;
        self.market_cache = None;
        self.postprocess_cache = None;
        self.source_digest_cache.clear();
        self.field_universes.clear();
        self.trial_ledger = None;
        self.declarative_factor_warehouse = None;
        self.static_calendar_days = None;
        self.epoch_load_error = Some("Lab is closed".into());
        self.closed = true;
        Ok(())
    }

    pub fn new(clock: Box<dyn Clock>, persistence: PersistenceStore, audit: AuditEngine) -> Self {
        // cr-055: reload the persisted research epoch (cutoff, generation,
        // data_range) — epoch continuity across process restarts.
        let (cutoff, generation, data_range, epoch_load_error) = Self::load_epoch(&persistence);
        Self {
            closed: false,
            clock,
            persistence: LabPersistence::Memory(persistence),
            audit,
            cutoff,
            generation,
            data_range,
            epoch_load_error,
            universe: None,
            last_node_error: None,
            next_graph: 1,
            graphs: HashMap::new(),
            telemetry: Vec::new(),
            registry: FactorRegistry::new(
                &DependencyGraph::new(),
                &alfars_expr::OperatorRegistry::platform(),
            ),
            tags: FactorTagStore::new(),
            data_pool: None,
            data_env: None,
            research_termination: None,
            factor_warehouse: None,
            factor_research_profile: None,
            onboarding_inputs: None,
            strat_model_versions: Mutex::new(HashMap::new()),
            capital: None,
            next_plan: 1,
            next_session: 1,
            profile: None,
            role: None,
            staging_versions: HashMap::new(),
            approved: HashMap::new(),
            last_deployed: None,
            prod_window: None,
            scheduler_checkpoint_store: None,
            budget_max_bytes: None,
            budget_max_threads: None,
            participation_cache: None,
            market_cache: None,
            postprocess_cache: None,
            source_digest_cache: factor_cache::SessionSourceDigestCache::default(),
            field_universes: std::collections::BTreeMap::new(),
            trial_ledger: None,
            declarative_factor_warehouse: None,
            static_calendar_days: None,
        }
    }

    /// Construct the persistence-only Lab used by the durable research
    /// handoff.  This deliberately performs no epoch, data, warehouse,
    /// configuration, model, pseudo-production, or production setup.
    pub fn from_research_store(
        clock: Box<dyn Clock>,
        config: &ResearchLocalPersistenceConfig,
        schema: String,
        audit: AuditEngine,
    ) -> Result<Self, LabError> {
        let persistence = ResearchLocalPersistenceStore::open(config, schema)
            .map_err(Self::research_persistence_error)?;
        Ok(Self {
            closed: false,
            clock,
            persistence: LabPersistence::ResearchLocal(persistence),
            audit,
            cutoff: None,
            generation: 0,
            data_range: None,
            epoch_load_error: None,
            universe: None,
            last_node_error: None,
            next_graph: 1,
            graphs: HashMap::new(),
            telemetry: Vec::new(),
            registry: FactorRegistry::new(
                &DependencyGraph::new(),
                &alfars_expr::OperatorRegistry::platform(),
            ),
            tags: FactorTagStore::new(),
            data_pool: None,
            data_env: None,
            research_termination: None,
            factor_warehouse: None,
            factor_research_profile: None,
            onboarding_inputs: None,
            strat_model_versions: Mutex::new(HashMap::new()),
            capital: None,
            next_plan: 1,
            next_session: 1,
            profile: None,
            role: None,
            staging_versions: HashMap::new(),
            approved: HashMap::new(),
            last_deployed: None,
            prod_window: None,
            scheduler_checkpoint_store: None,
            budget_max_bytes: None,
            budget_max_threads: None,
            participation_cache: None,
            market_cache: None,
            postprocess_cache: None,
            source_digest_cache: factor_cache::SessionSourceDigestCache::default(),
            field_universes: std::collections::BTreeMap::new(),
            trial_ledger: None,
            declarative_factor_warehouse: None,
            static_calendar_days: None,
        })
    }

    /// Bytes currently retained in session-level caches (`participation_cache`
    /// + `market_cache` + `postprocess_cache`) outside `data_env.pool`.
    pub fn retained_session_cache_bytes(&self) -> u64 {
        let part = self.participation_cache.as_ref().map_or(0, |c| c.bytes);
        let mkt = self.market_cache.as_ref().map_or(0, |c| c.bytes);
        let pp = self.postprocess_cache.as_ref().map_or(0, |c| c.bytes);
        part.saturating_add(mkt).saturating_add(pp)
    }

    pub fn retained_participation_cache_bytes(&self) -> u64 {
        self.participation_cache.as_ref().map_or(0, |c| c.bytes)
    }

    pub fn evict_market_cache(&mut self) {
        self.market_cache = None;
    }

    pub fn evict_postprocess_cache(&mut self) {
        self.postprocess_cache = None;
    }

    pub fn clear_session_caches(&mut self) {
        self.participation_cache = None;
        self.market_cache = None;
        self.postprocess_cache = None;
        self.source_digest_cache.clear();
    }

    /// Configure session-level CPU/memory budget defaults used by ergonomic
    /// research verbs (`eval_factor`, `backtest_quantiles`, `backtest`, `panel`)
    /// when a per-call override is not passed.
    pub fn set_budget(
        &mut self,
        max_bytes: Option<u64>,
        max_threads: Option<usize>,
    ) -> Result<(), LabError> {
        self.ensure_open()?;
        if let Some(0) = max_bytes {
            return Err(LabError::ResourceLimit {
                detail: "session budget max_bytes must be positive".into(),
            });
        }
        if let Some(0) = max_threads {
            return Err(LabError::ResourceLimit {
                detail: "session budget max_threads must be positive".into(),
            });
        }
        self.budget_max_bytes = max_bytes;
        self.budget_max_threads = max_threads;
        Ok(())
    }

    pub fn budget_max_bytes(&self) -> Option<u64> {
        self.budget_max_bytes
    }

    pub fn budget_max_threads(&self) -> Option<usize> {
        self.budget_max_threads
    }

    /// Bind or clear the optional durable scheduler checkpoint store used by
    /// external coordinators (e.g. `alfars-distributed`).
    pub fn set_scheduler_checkpoint_store(&mut self, store: Option<ResearchLocalPersistenceStore>) {
        self.scheduler_checkpoint_store = store;
    }

    #[doc(hidden)]
    pub fn clock_now(&self) -> Timestamp {
        self.clock.now()
    }

    #[doc(hidden)]
    pub fn epoch_cutoff(&self) -> Option<Timestamp> {
        self.cutoff
    }

    #[doc(hidden)]
    pub fn epoch_generation(&self) -> u32 {
        self.generation
    }

    #[doc(hidden)]
    pub fn audit_engine(&self) -> &AuditEngine {
        &self.audit
    }

    #[doc(hidden)]
    pub fn audit_engine_mut(&mut self) -> &mut AuditEngine {
        &mut self.audit
    }

    #[doc(hidden)]
    pub fn factor_warehouse_store(&self) -> Option<&alfars_warehouse::FactorWarehouseStore> {
        self.factor_warehouse.as_ref()
    }

    #[doc(hidden)]
    pub fn data_env(&self) -> Option<&scheduler::LabDataEnv> {
        self.data_env.as_ref()
    }

    #[doc(hidden)]
    pub fn data_env_mut(&mut self) -> Option<&mut scheduler::LabDataEnv> {
        self.data_env.as_mut()
    }

    /// The only Lab-to-checkpoint bridge.  Domain checkpoint paths work over
    /// either backend without gaining access to any other legacy sub-store.
    pub fn checkpoint_store(&self) -> CheckpointStore {
        if let Some(store) = &self.scheduler_checkpoint_store {
            return CheckpointStore::from_research_local(store);
        }
        self.persistence.checkpoint_store()
    }

    /// Checked access for legacy services whose APIs require the concrete
    /// in-memory store.  Research-only Labs fail closed instead of acquiring a
    /// dummy store or silently changing durability semantics.
    fn memory_persistence(&self, operation: &'static str) -> Result<&PersistenceStore, LabError> {
        self.ensure_open()?;
        match &self.persistence {
            LabPersistence::Memory(store) => Ok(store),
            LabPersistence::ResearchLocal(_) => Err(LabError::ResearchBundle(
                ResearchBundleError::InvalidRequest {
                    detail: format!(
                        "{operation} is unavailable on a persistence-only research Lab"
                    ),
                },
            )),
        }
    }

    /// Checked durable-handle access for import/publication paths that cannot
    /// target the legacy in-memory backend.
    pub fn research_local_persistence(
        &self,
        operation: &'static str,
    ) -> Result<&ResearchLocalPersistenceStore, LabError> {
        match &self.persistence {
            LabPersistence::ResearchLocal(store) => Ok(store),
            LabPersistence::Memory(_) => Err(LabError::ResearchBundle(
                ResearchBundleError::InvalidRequest {
                    detail: format!("{operation} requires a durable research-local Lab"),
                },
            )),
        }
    }

    /// Closed CR-091 mapping from the durable persistence error vocabulary to
    /// the Lab-owned ResearchBundle boundary.
    pub fn research_persistence_error(error: PersistenceError) -> LabError {
        let error = match error {
            PersistenceError::InvalidResearchConfig(detail) => {
                ResearchBundleError::InvalidRequest { detail }
            }
            PersistenceError::ResearchStoreBusy => ResearchBundleError::Conflict {
                detail: "research-local store is busy".into(),
            },
            PersistenceError::ResearchConflict(detail) => ResearchBundleError::Conflict { detail },
            PersistenceError::ResearchUnsupportedFilesystem(found)
            | PersistenceError::ResearchUnsupportedFormat(found) => {
                ResearchBundleError::UnsupportedFormat { found }
            }
            PersistenceError::ResearchIntegrity(detail) => {
                ResearchBundleError::Integrity { detail }
            }
            PersistenceError::ResearchLimitExceeded {
                stage,
                requested,
                limit,
            } => ResearchBundleError::ResourceLimit {
                stage,
                requested,
                limit,
            },
            PersistenceError::ResearchIo(detail) => ResearchBundleError::Io { detail },
            PersistenceError::ResearchRecoveryRequired(detail)
            | PersistenceError::ResearchWriteIndeterminate(detail) => {
                ResearchBundleError::RecoveryRequired { detail }
            }
            other => ResearchBundleError::Integrity {
                detail: format!("unexpected persistence failure: {other}"),
            },
        };
        LabError::ResearchBundle(error)
    }

    /// Preserve every legacy in-memory error mapping while intercepting the
    /// durable research vocabulary at the common Lab boundary.
    pub fn map_persistence_error(
        error: PersistenceError,
        legacy: impl FnOnce(PersistenceError) -> LabError,
    ) -> LabError {
        match error {
            research_error @ (PersistenceError::InvalidResearchConfig(_)
            | PersistenceError::ResearchStoreBusy
            | PersistenceError::ResearchUnsupportedFilesystem(_)
            | PersistenceError::ResearchUnsupportedFormat(_)
            | PersistenceError::ResearchIntegrity(_)
            | PersistenceError::ResearchConflict(_)
            | PersistenceError::ResearchLimitExceeded { .. }
            | PersistenceError::ResearchIo(_)
            | PersistenceError::ResearchRecoveryRequired(_)
            | PersistenceError::ResearchWriteIndeterminate(_)) => {
                Self::research_persistence_error(research_error)
            }
            legacy_error => legacy(legacy_error),
        }
    }

    fn reserve_factor_candidate(
        &mut self,
        candidate: &FactorCandidateSpec,
    ) -> Result<alfars_expr::legacy::registry::FactorReservation, LabError> {
        if candidate.market != "CN" {
            return Err(LabError::Internal(
                "factor candidate market must be exactly CN".to_string(),
            ));
        }
        let operators = OperatorRegistry::platform();
        let expression = alfars_expr::parse_checked_program(&candidate.expression, &operators)
            .map_err(|error| {
                LabError::Internal(format!("factor candidate expression is invalid: {error:?}"))
            })?;
        // CR-201 §3.3 (MVP-B): reserve admits the two executable panel
        // frequencies. Other families stay rejected before any universe or
        // run work (D1 keeps its invariant "cn-equity-daily" version).
        let output_freq = expression.root_frequency();
        let market_params_version = match output_freq {
            alfars_core::time::Frequency::D1 => "cn-equity-daily",
            alfars_core::time::Frequency::Q1 => "cn-equity-q1-v1",
            other => {
                return Err(LabError::Internal(format!(
                    "factor candidate expression frequency {other:?} is not executable \
                     (accepts 1d and 1q)"
                )));
            }
        };
        let definitions = self.load_universes()?;
        let definition =
            definitions
                .get(&candidate.universe)
                .ok_or_else(|| LabError::Universe {
                    detail: format!(
                        "universe {:?} is not defined (lab.universe_define first)",
                        candidate.universe
                    ),
                })?;
        let lake = self.configured_universe_lake()?;
        let resolved = lake
            .resolve_selection(definition)
            .map_err(Self::universe_err)?;
        let universe =
            alfars_expr::legacy::factor_warehouse::UniverseSelectionDecl::from_named_pit(&resolved)
                .map_err(|error| {
                    LabError::Internal(format!("factor universe invalid: {error:?}"))
                })?;
        // The warehouse wire requires AST unique preorder, whereas the checked
        // construction closure is sorted by operator name for its own identity.
        let operator_refs = expression.normalized().operators();
        let contract = FactorContract {
            id: alfars_contracts::domain_ids::expr::FactorId::unassigned(),
            expression: expression.normalized().clone(),
            output_freq,
            market_params: MarketParamsDecl {
                markets: vec![MarketParams {
                    market: candidate.market.clone(),
                    params: Vec::new(),
                    version: market_params_version.to_string(),
                }],
            },
            coverage: CoverageDecl {
                covered_range: None,
                min_coverage: 0.0,
                expected_missing_ratio: 0.0,
                changes_watch: false,
            },
            premise: PremiseDecl {
                premises: Vec::new(),
            },
            dependencies: Vec::new(),
            cs_pipeline: None,
            operator_refs,
        };
        let checked_contract =
            alfars_expr::legacy::registry::CheckedFactorContract::check(contract, &operators)
                .map_err(|error| {
                    LabError::Internal(format!("factor contract invalid: {error:?}"))
                })?;
        let (revision, revision_reason) = match (&candidate.supersedes, &candidate.revision_reason)
        {
            (None, None) => (1, None),
            (Some(predecessor), Some(reason)) => {
                let prior = self.registry.release(predecessor).ok_or_else(|| {
                    LabError::Internal(
                        "factor predecessor is not reserved in this warehouse namespace"
                            .to_string(),
                    )
                })?;
                let reason = match reason.as_str() {
                    "implementation_change" => alfars_expr::RevisionReason::ImplementationChange,
                    "upstream_data_change" => alfars_expr::RevisionReason::UpstreamDataChange,
                    "parameter_change" => alfars_expr::RevisionReason::ParameterChange,
                    "market_reparameterized" => alfars_expr::RevisionReason::MarketReparameterized,
                    _ => {
                        return Err(LabError::Internal(
                            "revision_reason must be implementation_change|upstream_data_change|parameter_change|market_reparameterized".to_string(),
                        ));
                    }
                };
                (
                    prior
                        .revision
                        .checked_add(1)
                        .ok_or_else(|| LabError::Internal("factor revision overflow".into()))?,
                    Some(reason),
                )
            }
            _ => {
                return Err(LabError::Internal(
                    "supersedes and revision_reason must be supplied together".to_string(),
                ));
            }
        };
        let checked_release =
            alfars_expr::legacy::factor_warehouse::CheckedFactorReleaseInput::derive(
                checked_contract,
                universe,
                candidate.direction,
                Vec::new(),
                candidate.evidence.clone(),
                revision,
                candidate.supersedes.clone(),
                revision_reason,
                &operators,
            )
            .map_err(|error| LabError::Internal(format!("factor release invalid: {error:?}")))?;
        let presentation = alfars_expr::legacy::factor_warehouse::FactorCandidate::derive(
            checked_release.release().id.clone(),
            candidate.name.clone(),
            candidate.tags.clone(),
        )
        .map_err(|error| LabError::Internal(format!("factor candidate invalid: {error:?}")))?;
        let reservation =
            alfars_expr::legacy::factor_warehouse::CheckedFactorReservationInput::new(
                checked_release,
                presentation,
                &operators,
            )
            .map_err(|error| LabError::Internal(format!("factor reserve invalid: {error:?}")))?;
        self.registry
            .reserve_checked(reservation)
            .map_err(|error| LabError::Internal(format!("factor reserve rejected: {error:?}")))
    }

    fn run_factor_reserve_task(
        &mut self,
        inputs: &[String],
    ) -> Result<scheduler::TaskOutcome, LabError> {
        if inputs.len() != 1 {
            return Err(LabError::Internal(
                "FactorReserve inputs must contain one FactorCandidate".to_string(),
            ));
        }
        let candidate: FactorCandidateSpec = serde_json::from_str(&inputs[0])
            .map_err(|error| LabError::Internal(format!("factor candidate invalid: {error}")))?;
        let reservation = self.reserve_factor_candidate(&candidate)?;
        let payload = serde_json::to_string(&reservation).map_err(|error| {
            LabError::Internal(format!("factor reservation encode failed: {error}"))
        })?;
        Ok(scheduler::TaskOutcome {
            artifacts: vec![format!("reservation:{payload}")],
            audit_ids: Vec::new(),
        })
    }

    pub fn bind_factor_warehouse(
        &mut self,
        config: alfars_warehouse::FactorWarehouseConfig,
        profile: FactorResearchProfile,
    ) -> Result<(), LabError> {
        let store = alfars_warehouse::FactorWarehouseStore::open(&config)
            .map_err(|error| LabError::Internal(format!("factor warehouse open: {error}")))?;
        store
            .initialize()
            .map_err(|error| LabError::Internal(format!("factor warehouse initialize: {error}")))?;
        self.bind_factor_warehouse_store(store, profile)
    }

    pub fn bind_factor_warehouse_store(
        &mut self,
        store: alfars_warehouse::FactorWarehouseStore,
        profile: FactorResearchProfile,
    ) -> Result<(), LabError> {
        profile.validate()?;
        for input in factor_warehouse::replay_current_release_inputs(&store)? {
            self.registry
                .reserve_stable_checked(input)
                .map_err(|error| {
                    LabError::Internal(format!("factor warehouse restart reserve: {error:?}"))
                })?;
        }
        factor_warehouse::restore_registry_from_committed_w3(&store, &mut self.registry)?;
        self.factor_warehouse = Some(store);
        self.factor_research_profile = Some(profile);
        Ok(())
    }

    fn now(&mut self) -> Timestamp {
        self.clock.now()
    }

    fn append_ritual(&mut self, label: &str, kind: &AuditEventKind) -> Result<(), LabError> {
        self.audit
            .append(kind, "lab", &AuditPayload::Other(label.to_string()))
            .map(|_| ())
            .map_err(|e| LabError::Internal(format!("audit append failed: {e}")))
    }

    /// A-06: rituals that return a durable archive reference append the event
    /// first, then archive the event's calendar day.
    fn append_and_archive(
        &mut self,
        label: &str,
        kind: &AuditEventKind,
        at: Timestamp,
    ) -> Result<ArchiveId, LabError> {
        self.append_ritual(label, kind)?;
        let day = at
            .date_in(alfars_core::time::MarketTz::Utc)
            .map_err(|e| LabError::Internal(format!("invalid archive timestamp: {e}")))?;
        let range = DateRange::new(day, day)
            .ok_or_else(|| LabError::Internal("invalid archive day".into()))?;
        let policy = alfars_audit::RetentionPolicy {
            kind: alfars_audit::RetentionKind::Permanent,
            duration: alfars_core::time::Duration::from_micros(0),
            backup_required: false,
        };
        self.audit
            .archive(&range, &policy)
            .map_err(|e| LabError::Internal(format!("audit archive failed: {e}")))
    }

    fn push_telemetry(&mut self, kind: TelemetryKind, metric: &str, value: f64, at: Timestamp) {
        self.telemetry.push(TelemetryEvent {
            at,
            kind,
            module: "lab".into(),
            metric: metric.into(),
            value,
        });
        if self.telemetry.len() > 1024 {
            self.telemetry.drain(..self.telemetry.len() - 1024);
        }
    }

    fn checkpoint_key(id: &TaskId) -> Checkpoint {
        Checkpoint::new(format!("lab.graph.{}", id.as_str()))
    }

    fn persist_graph(&self, id: &TaskId, graph: &StoredGraph) -> Result<(), LabError> {
        let json = serde_json::to_vec(graph)
            .map_err(|e| LabError::Internal(format!("task state serialize failed: {e}")))?;
        self.checkpoint_store()
            .save(&Self::checkpoint_key(id), &json)
            .map_err(|e| LabError::Internal(format!("task state persist failed: {e}")))
    }

    /// cr-055: the lab-held ResearchCtx (epoch carrier) — present iff a
    /// cutoff has been adjudicated (set or reloaded from `lab.epoch`).
    #[doc(hidden)]
    pub fn research_ctx(&self) -> Option<ResearchCtx> {
        self.cutoff
            .map(|dt| ResearchCtx::new(ResearchCutoff::at(dt), self.generation))
    }

    /// cr-055: load the persisted research epoch at construction. A missing
    /// record = first run (no epoch yet — normal). An unreadable/corrupt
    /// record is NOT silently reset: it is held as `epoch_load_error` and
    /// surfaces as an explicit Err at the first consumption point
    /// (fail-closed).
    fn load_epoch(
        persistence: &PersistenceStore,
    ) -> (Option<Timestamp>, u32, Option<DateRange>, Option<String>) {
        let bytes = match CheckpointStore::new(persistence).load(&Checkpoint::new(EPOCH_KEY)) {
            Ok(bytes) => bytes,
            Err(PersistenceError::NotFound) => return (None, 0, None, None),
            Err(e) => return (None, 0, None, Some(format!("{EPOCH_KEY} unreadable: {e}"))),
        };
        match serde_json::from_slice::<LabEpoch>(&bytes) {
            Ok(epoch) => {
                let (cutoff, generation) = match epoch.cutoff {
                    Some((micros, generation)) => {
                        (Some(Timestamp::from_micros(micros)), generation)
                    }
                    None => (None, 0),
                };
                (cutoff, generation, epoch.data_range, None)
            }
            Err(e) => (None, 0, None, Some(format!("{EPOCH_KEY} corrupt: {e}"))),
        }
    }

    /// cr-055: persist the epoch metadata — (cutoff, generation) plus the
    /// data_range (epoch metadata likewise, per cr-055 §2.2).
    fn persist_epoch(&self) -> Result<(), LabError> {
        let epoch = LabEpoch {
            cutoff: self.cutoff.map(|dt| (dt.micros(), self.generation)),
            data_range: self.data_range,
        };
        let json = serde_json::to_vec(&epoch)
            .map_err(|e| LabError::Internal(format!("epoch serialize failed: {e}")))?;
        self.checkpoint_store()
            .save(&Checkpoint::new(EPOCH_KEY), &json)
            .map_err(|e| LabError::Internal(format!("epoch persist failed: {e}")))
    }

    fn load_graph(&mut self, id: &TaskId) -> Result<StoredGraph, LabError> {
        if let Some(g) = self.graphs.get(id) {
            return Ok(g.clone());
        }
        let bytes = self
            .checkpoint_store()
            .load(&Self::checkpoint_key(id))
            .map_err(|_| LabError::TaskNotFound)?;
        let graph: StoredGraph = serde_json::from_slice(&bytes)
            .map_err(|e| LabError::Internal(format!("task state deserialize failed: {e}")))?;
        self.graphs.insert(id.clone(), graph.clone());
        Ok(graph)
    }

    /// A-01/A-02: validate, gate (unbypassable), register in persistence,
    /// then run synchronously (batch form). Returns the graph id.
    pub fn submit(&mut self, graph: &TaskGraph) -> Result<TaskId, LabError> {
        self.ensure_open()?;
        self.submit_with_task_id(graph, None, true)
    }

    pub fn enqueue_idempotent(
        &mut self,
        graph: &TaskGraph,
        id: TaskId,
    ) -> Result<TaskId, LabError> {
        self.submit_with_task_id(graph, Some(id), false)
    }

    pub fn execute_enqueued(&mut self, id: &TaskId) -> Result<(), LabError> {
        self.run_graph(id)
    }

    fn submit_with_task_id(
        &mut self,
        graph: &TaskGraph,
        requested_id: Option<TaskId>,
        run: bool,
    ) -> Result<TaskId, LabError> {
        let mut graph = graph.clone();
        let strict_ids = graph
            .tasks
            .iter()
            .filter(|task| task.kind == TaskKind::FactorBacktestRun)
            .map(|task| task.id.clone())
            .collect::<Vec<_>>();
        if graph
            .tasks
            .iter()
            .any(|task| task.kind == TaskKind::MatrixScreenRun)
            && !strict_ids.is_empty()
        {
            if strict_ids.len() != 1 {
                return Err(LabError::Internal(
                    "combined T1/T2 graph requires exactly one FactorBacktestRun".into(),
                ));
            }
            let strict_id = strict_ids[0].clone();
            for task in graph
                .tasks
                .iter_mut()
                .filter(|task| task.kind == TaskKind::MatrixScreenRun)
            {
                if !task.depends_on.contains(&strict_id) {
                    task.depends_on.push(strict_id.clone());
                }
            }
        }
        scheduler::validate_graph(&graph)?;
        scheduler::validate_task_windows(&graph.tasks, self.data_range)?;
        if let Some(id) = requested_id.as_ref() {
            match self.load_graph(id) {
                Ok(stored) => {
                    let mut expected = graph.clone();
                    factor_research::checkpoint_factor_batch_tasks(
                        &mut expected.tasks,
                        stored.submitted_at,
                    )?;
                    let specifications_match = stored.nodes.len() == expected.tasks.len()
                        && stored
                            .nodes
                            .iter()
                            .zip(&expected.tasks)
                            .all(|(node, task)| node.spec == *task);
                    if stored.version != expected.version
                        || stored.edges != expected.edges
                        || !specifications_match
                    {
                        return Err(LabError::IdempotencyConflict {
                            task_id: id.as_str().to_string(),
                        });
                    }
                    if run {
                        self.run_graph(id)?;
                    }
                    return Ok(id.clone());
                }
                Err(LabError::TaskNotFound) => {}
                Err(error) => return Err(error),
            }
        }
        let at = self.now();
        factor_research::checkpoint_factor_batch_tasks(&mut graph.tasks, at.micros())?;
        // cr-055: GateRequest carries no manual timestamp — the report time
        // is always `clock.now()` (evaluate never consumed the field).
        // cr-061: DataSync-only submissions skip the data_range gate check.
        let datasync_only = graph.tasks.iter().all(|t| t.kind == TaskKind::DataSync);
        let gate = self.gate_with(
            &GateRequest {
                kind: GateKind::SubmitGate,
                inputs: Vec::new(),
            },
            datasync_only,
        );
        if let GateVerdict::Block { reason } = &gate.verdict {
            self.append_ritual(
                &format!("gate:{:?}:blocked:{reason}", gate.request.kind),
                &AuditEventKind::ParamChange,
            )?;
            return Err(LabError::GateBlocked {
                reason: reason.clone(),
            });
        }
        self.append_ritual(
            &format!("gate:{:?}:pass", gate.request.kind),
            &AuditEventKind::ParamChange,
        )?;
        let id = match requested_id {
            Some(id) => id,
            None => {
                let id = TaskId::new(format!("graph-{}", self.next_graph));
                self.next_graph += 1;
                id
            }
        };
        let stored = StoredGraph::from_graph(&graph, at);
        self.persist_graph(&id, &stored)?;
        self.graphs.insert(id.clone(), stored);
        if run {
            self.run_graph(&id)?;
        }
        Ok(id)
    }

    pub fn cancel(&mut self, task_id: &TaskId) -> Result<(), LabError> {
        self.ensure_open()?;
        let at = self.now();
        let mut graph = self.load_graph(task_id)?;
        let mut touched = false;
        for node in graph.nodes.iter_mut() {
            if matches!(
                node.state,
                TaskState::Queued | TaskState::Blocked | TaskState::Retrying
            ) {
                node.state = TaskState::Cancelled;
                node.finished_at = Some(at.0);
                touched = true;
            }
        }
        self.persist_graph(task_id, &graph)?;
        self.graphs.insert(task_id.clone(), graph);
        self.push_telemetry(
            TelemetryKind::Throughput,
            "cancel",
            if touched { 1.0 } else { 0.0 },
            at,
        );
        Ok(())
    }

    /// A-04: rerun replays the same graph id. Succeeded nodes are skipped
    /// (no duplicate side effects); Failed/Cancelled/Queued nodes re-run.
    pub fn rerun(&mut self, task_id: &TaskId) -> Result<RunReport, LabError> {
        self.ensure_open()?;
        let at = self.now();
        let mut graph = self.load_graph(task_id)?;
        if graph.nodes.iter().any(|n| n.state == TaskState::Running) {
            self.reconcile_running_mine_nodes(task_id, &mut graph)?;
        }
        let started = at;
        let order = scheduler::topo_stored(&graph)?;
        let mut artifacts = Vec::new();
        let mut final_state = TaskState::Succeeded;
        for node_id in order {
            let idx = graph
                .node_index(&node_id)
                .ok_or_else(|| LabError::Internal("node missing from graph".into()))?;
            if graph.nodes[idx].state == TaskState::Succeeded {
                artifacts.extend(graph.nodes[idx].artifacts.clone());
                continue;
            }
            if self.execute_node(task_id, &mut graph, idx).is_err() {
                final_state = TaskState::Failed;
                break;
            }
            artifacts.extend(graph.nodes[idx].artifacts.clone());
        }
        self.graphs.insert(task_id.clone(), graph);
        let finished = self.now();
        let latency = finished.0.saturating_sub(started.0) as f64;
        self.push_telemetry(TelemetryKind::Latency, "rerun", latency, finished);
        Ok(RunReport {
            task_id: task_id.clone(),
            state: final_state,
            started_at: started,
            finished_at: Some(finished),
            artifacts,
            audit_ids: Vec::new(),
        })
    }

    /// CR-081 Mine-only crash recovery. A persisted `Running` state means
    /// the process died after the graph transition was made durable. Mine
    /// may resume because its complete execution input is separately
    /// checkpointed; every other task kind retains the old conflict rule.
    fn reconcile_running_mine_nodes(
        &mut self,
        task_id: &TaskId,
        graph: &mut StoredGraph,
    ) -> Result<(), LabError> {
        let checkpoints = self.checkpoint_store();
        let mut running_mine = Vec::new();
        for (index, node) in graph.nodes.iter().enumerate() {
            if node.state != TaskState::Running {
                continue;
            }
            if node.spec.kind != TaskKind::MineRun {
                return Err(LabError::IdempotencyConflict {
                    task_id: task_id.as_str().into(),
                });
            }
            if node.spec.inputs.len() != 1 {
                return Err(LabError::Internal(
                    "persisted running MineRun has an invalid request roster".into(),
                ));
            }
            let request =
                alfars_mine::MineRunRequest::decode_canonical(node.spec.inputs[0].as_bytes())
                    .map_err(|error| {
                        LabError::Internal(format!(
                            "persisted running MineRun request is invalid: {error}"
                        ))
                    })?;
            let request_fingerprint = request.deterministic_fingerprint().map_err(|error| {
                LabError::Internal(format!(
                    "persisted running MineRun identity failed: {error}"
                ))
            })?;
            let execution_instance_id = scheduler::mine_execution_instance_id(
                task_id,
                graph.submitted_at,
                &node.spec.id,
                &request_fingerprint,
            )?;
            let checkpoint_key = scheduler::mine_input_checkpoint_key(&execution_instance_id);
            match checkpoints.load(&checkpoint_key) {
                Ok(bytes) => {
                    let checkpoint = crate::mine_phase::MineInputCheckpoint::decode_canonical(
                        &bytes,
                    )
                    .map_err(|error| {
                        LabError::Internal(format!(
                            "persisted running MineRun checkpoint is invalid: {error}"
                        ))
                    })?;
                    if checkpoint.execution_instance_id != execution_instance_id
                        || checkpoint.stored_graph_id != task_id.as_str()
                        || checkpoint.stored_node_task_id != node.spec.id.as_str()
                        || checkpoint.graph_submitted_at_micros != graph.submitted_at
                        || checkpoint.request_fingerprint != request_fingerprint
                    {
                        return Err(LabError::Internal(
                            "persisted running MineRun checkpoint belongs to another execution"
                                .into(),
                        ));
                    }
                }
                Err(PersistenceError::NotFound) => {}
                Err(error) => {
                    return Err(LabError::Internal(format!(
                        "persisted running MineRun checkpoint read failed: {error:?}"
                    )));
                }
            }
            running_mine.push(index);
        }
        for index in running_mine {
            graph.nodes[index].state = TaskState::Retrying;
            graph.nodes[index].finished_at = None;
            graph.nodes[index].error = None;
        }
        self.persist_graph(task_id, graph)?;
        self.graphs.insert(task_id.clone(), graph.clone());
        Ok(())
    }

    fn run_graph(&mut self, task_id: &TaskId) -> Result<(), LabError> {
        let at = self.now();
        let mut graph = self.load_graph(task_id)?;
        self.last_node_error = None;
        let order = scheduler::topo_stored(&graph)?;
        for node_id in order {
            let idx = graph
                .node_index(&node_id)
                .ok_or_else(|| LabError::Internal("node missing from graph".into()))?;
            if let Err(err) = self.execute_node(task_id, &mut graph, idx) {
                // cr-066 fail-closed surfacing: the node error is recorded
                // on the node (retry semantics unchanged) — remember the
                // last one so `result()` can surface the real reason
                // instead of a generic "no report artifact".
                self.last_node_error = Some(format!("{err:?}"));
                break;
            }
        }
        self.graphs.insert(task_id.clone(), graph);
        let finished = self.now();
        self.push_telemetry(
            TelemetryKind::Latency,
            "submit",
            finished.0.saturating_sub(at.0) as f64,
            finished,
        );
        Ok(())
    }

    /// cr-058 v6 / cr-066: complete a direction-only FactorRun envelope into
    /// concrete `FactorDataRefs` from lab state + TOML routes. This is the one
    /// place that turns a referenced-field set into route/as-of dataset choices,
    /// the research-clamped window, the named-universe participation mask and
    /// per-instrument pool refs. `run_factor_run` injects one expression's
    /// fields; the research factor-matrix helper injects the union field set so
    /// one panel can serve N expressions (C0).
    fn factor_run_data_refs_for_fields(
        &mut self,
        referenced_fields: &[alfars_data::FieldName],
        output_frequency: alfars_core::time::Frequency,
        universe_ref: Option<&str>,
    ) -> Result<scheduler::FactorDataRefs, LabError> {
        let range = self.data_range.as_ref().ok_or_else(|| {
            LabError::Internal(
                "FactorRun data refs injection requires set_data_range (N-16)".into(),
            )
        })?;
        let env = self.data_env.as_ref().ok_or_else(|| {
            LabError::Internal(
                "FactorRun data refs injection requires a config-assembled data \
                 environment (from_config)"
                    .into(),
            )
        })?;
        // Lead ruling 2026-11-15: `1d:<field>_asof` leaves resolve to the
        // registered derived q1-as-of D1 dataset, while every other leaf
        // keeps the route dataset. The split is exactly the FactorRun
        // station's (stripped field name suffix) so the injected refs and
        // the station's asof/physical panel split cannot disagree; a mixed
        // expression therefore ships one ref group per dataset and the
        // station merges the two ordinary D1 panels.
        let mut base_field_names: Vec<alfars_data::FieldName> = Vec::new();
        let mut asof_columns: Vec<String> = Vec::new();
        let mut saw_symbol_pseudo = false;
        for field in referenced_fields {
            let (_, name) = alfars_expr::ast::split_field(field.as_str());
            if name == "symbol" {
                saw_symbol_pseudo = true;
                continue;
            }
            if name.ends_with("_asof") {
                asof_columns.push(name.to_string());
            } else {
                base_field_names.push(alfars_data::FieldName::new(name));
            }
        }
        if base_field_names.is_empty() && asof_columns.is_empty() && saw_symbol_pseudo {
            let route_key = alfars_data::catalog_frequency_label(output_frequency);
            let anchor = env
                .env
                .routes
                .get(route_key)
                .and_then(|ds_name| env.env.registry.resolve(ds_name).ok())
                .and_then(|handle| env.env.registry.panel_metadata(&handle).ok())
                .and_then(|meta| {
                    meta.contract
                        .fields
                        .iter()
                        .find(|f| f.name.as_str() == "close")
                        .or_else(|| meta.contract.fields.first())
                        .map(|f| f.name.clone())
                })
                .unwrap_or_else(|| alfars_data::FieldName::new("close"));
            base_field_names.push(anchor);
        }
        // CR-201 §3.3: the injected route key is the expression's own
        // output-frequency label, never a literal "1d". A D1 expression
        // keeps reading the "1d" route; a pure-1q expression reads "1q".
        // A pure-as-of expression reads no physical dataset at all, so the
        // route is only resolved when a physical leaf exists.
        let base_dataset = if base_field_names.is_empty() {
            None
        } else {
            let route_key = alfars_data::catalog_frequency_label(output_frequency);
            Some(env.env.routes.get(route_key).cloned().ok_or_else(|| {
                LabError::Internal(format!(
                    "FactorRun data refs injection requires TOML [data.routes] {route_key:?} (N-16)"
                ))
            })?)
        };
        // CR-202: daily (`1d`) FactorRun defaults to `BackwardAdjusted(Cumulative)`
        // when the routed dataset supplies `adj_factor` (equities/funds). Non-equity
        // 1d datasets without split adjustments (e.g. convertible bonds) stay `Raw`
        // rather than forcing a synthetic `adj_factor` column.
        let base_has_adj_factor = output_frequency == alfars_core::time::Frequency::D1
            && base_dataset.as_deref().is_some_and(|ds_name| {
                env.env
                    .registry
                    .resolve(ds_name)
                    .ok()
                    .and_then(|handle| env.env.registry.panel_metadata(&handle).ok())
                    .is_some_and(|meta| {
                        meta.contract
                            .fields
                            .iter()
                            .any(|field| field.name.as_str() == "adj_factor")
                    })
            });
        let base_price_basis = if base_has_adj_factor {
            alfars_data::PanelPriceBasis::BackwardAdjusted {
                anchor: alfars_data::AdjustmentAnchor::Cumulative,
            }
        } else {
            alfars_data::PanelPriceBasis::Raw
        };
        let base_columns: Vec<String> =
            alfars_data::required_physical_input_fields(&base_field_names, base_price_basis)
                .into_iter()
                .map(|field| field.as_str().to_string())
                .collect();
        // The derived dataset is selected by contract coverage, never by
        // a hard-coded name: a config declares its own q1_asof source and
        // dataset (and one source binds exactly one derived dataset).
        let derived_dataset = if asof_columns.is_empty() {
            None
        } else {
            let mut covering: Vec<&str> = Vec::new();
            for handle in env.env.registry.q1_asof_handles() {
                let descriptor = env.env.registry.descriptor(&handle);
                let covers = asof_columns.iter().all(|column| {
                    descriptor
                        .contract
                        .fields
                        .iter()
                        .any(|spec| spec.name.as_str() == column)
                });
                if covers {
                    covering.push(descriptor.name.as_str());
                }
            }
            match covering.as_slice() {
                [name] => Some((*name).to_string()),
                [] => {
                    return Err(LabError::Internal(format!(
                        "FactorRun data refs injection: expression uses 1d:<field>_asof leaves \
                         {asof_columns:?} but no registered q1-as-of dataset covers them \
                         (declare a [data.sources] layout = \"q1_asof\" dataset over those 1q fields)"
                    )));
                }
                names => {
                    return Err(LabError::Internal(format!(
                        "FactorRun data refs injection: expression uses 1d:<field>_asof leaves \
                         {asof_columns:?} covered by more than one registered q1-as-of dataset \
                         {names:?}; one derived dataset must cover the as-of field group"
                    )));
                }
            }
        };
        let fmt_day = |d: &alfars_core::time::Date| {
            chrono::NaiveDate::try_from(*d)
                .map(|nd| nd.format("%Y-%m-%d").to_string())
                .unwrap_or_else(|_| format!("day-{}", d.days()))
        };
        // cr-064: one mixed table, every declared instrument reads it
        // through its own ref — the panel axis is the supply set. The
        // data_range is the R+PP span; RESEARCH verbs see the R side
        // only — clamp the window end to the last day the epoch
        // admits (cutoff − 1µs). The PP tail is paper-verb territory.
        let research_end = self
            .cutoff
            .map(|c| {
                let last = alfars_core::time::Timestamp::from_micros(c.micros().saturating_sub(1));
                alfars_core::time::Date::from_days((last.micros() / 86_400_000_000) as u32)
            })
            .unwrap_or(range.end());
        let window_end = if range.end() > research_end {
            research_end
        } else {
            range.end()
        };
        // cr-066: per-run universe injection — when the envelope names a
        // universe, the ref enumeration domain is that universe's window
        // member UNION (the runtime declaration) and the materialized
        // per-day mask rides the envelope for the station. None keeps
        // the declared-supply path byte-identical (cr-064).
        let universe_ref = universe_ref.map(str::to_string);
        let (universe_mask, universe_selection) = match &universe_ref {
            None => (None, None),
            Some(name) => {
                let defs = self.load_universes()?;
                let def = defs.get(name).ok_or_else(|| LabError::Universe {
                    detail: format!(
                        "universe {name:?} is not defined (lab.universe.define first; \
                         cr-066)"
                    ),
                })?;
                let env = self.data_env.as_ref().ok_or_else(|| {
                    LabError::Internal(
                        "FactorRun data refs injection requires a config-assembled data \
                         environment (from_config)"
                            .into(),
                    )
                })?;
                let declared = env.env.symbols_ordered();
                if !declared.is_empty() {
                    return Err(LabError::Universe {
                        detail: format!(
                            "universe={name:?} requires an EMPTY [instrument] declaration \
                             (whole-table supply); a static subset supply double-pins the \
                             axis (cr-066)"
                        ),
                    });
                }
                // The mask's date axis uses the SAME calendar authority
                // the panel assembly will use (the config-bound one) —
                // the organ's lake root follows the universe-define
                // chain (the definitions were resolved against it).
                let calendar = env.env.bound_calendar().map_err(|e| {
                    LabError::Internal(format!(
                        "universe injection requires the BoundCalendar: {e:?}"
                    ))
                })?;
                let window = alfars_core::time::DateRange::new(range.start(), window_end)
                    .ok_or_else(|| LabError::Internal("injection window start > end".into()))?;
                let days: Vec<alfars_core::time::Date> = calendar
                    .semantics()
                    .trading_days_in(window)
                    .iter()
                    .map(|day| {
                        alfars_core::time::Date::try_from(*day)
                            .map_err(|e| LabError::Internal(format!("invalid trading date: {e}")))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let lake = self.configured_universe_lake()?;
                let selection = lake.resolve_selection(def).map_err(Self::universe_err)?;
                // Reuse the session-level participation cache when universe,
                // resolved selection, window, and cutoff all match exactly.
                let cache_hit = self.participation_cache.as_ref().is_some_and(|c| {
                    c.universe_name == *name
                        && c.resolved_base == selection.resolved_base()
                        && c.sorted_excludes == selection.sorted_excludes()
                        && c.window_start == range.start()
                        && c.window_end == window_end
                        && c.cutoff == self.cutoff
                });
                if cache_hit {
                    let cached = self
                        .participation_cache
                        .as_ref()
                        .expect("cache_hit just verified");
                    let mask = cached.mask.clone();
                    let sel = cached.selection.clone();
                    let axis = cached.axis.clone();
                    let env_mut = self.data_env.as_mut().expect("env checked out above");
                    for symbol in &axis {
                        let id = alfars_data::storage::sources::stable_instrument_id(symbol);
                        env_mut
                            .env
                            .symbol_ids
                            .entry(id.as_u64())
                            .or_insert_with(|| symbol.clone());
                    }
                    (Some(mask), Some(sel))
                } else {
                    // The Data-issued resolved selection is the sole source
                    // for both membership and its fingerprint.  In
                    // particular, exclusions are canonical-sorted here;
                    // hashing the caller's display order would make the
                    // injected mask disagree with the stable release scope.
                    let mask_rows = lake
                        .participation_bounded(
                            selection.resolved_base(),
                            selection.sorted_excludes(),
                            &days,
                            self.budget_max_threads,
                        )
                        .map_err(Self::universe_err)?;
                    let fingerprint =
                        alfars_data::legacy::research::universe::UniverseLake::participation_fingerprint(
                            selection.resolved_base(),
                            selection.sorted_excludes(),
                            &mask_rows,
                        );
                    // Union axis (axis order) + per-day bit rows.
                    let mut union = std::collections::BTreeSet::new();
                    for (_, members) in &mask_rows {
                        union.extend(members.iter().cloned());
                    }
                    // Authority extension (cr-066 F-1/M-3): the union joins
                    // the id→symbol authority map — same construction as the
                    // TOML assembly, session-persistent and idempotent; the
                    // declared `instruments` list stays untouched so the
                    // universe=None enumeration path is unchanged.
                    let env_mut = self.data_env.as_mut().expect("env checked out above");
                    for symbol in &union {
                        let id = alfars_data::storage::sources::stable_instrument_id(symbol);
                        env_mut
                            .env
                            .symbol_ids
                            .entry(id.as_u64())
                            .or_insert_with(|| symbol.clone());
                    }
                    let axis: Vec<String> = union.into_iter().collect();
                    let member_bits: Vec<String> = mask_rows
                        .iter()
                        .map(|(_, members)| {
                            axis.iter()
                                .map(|s| if members.contains(s) { '1' } else { '0' })
                                .collect()
                        })
                        .collect();
                    let mask_days: Vec<String> =
                        mask_rows.iter().map(|(day, _)| fmt_day(day)).collect();
                    let est_bytes = (axis.iter().map(|s| s.len() + 24).sum::<usize>()
                        + member_bits.iter().map(|s| s.len() + 24).sum::<usize>()
                        + mask_days.iter().map(|s| s.len() + 24).sum::<usize>()
                        + fingerprint.len()) as u64;
                    let mask = serde_json::json!({
                        "fingerprint": fingerprint,
                        "days": mask_days,
                        "axis": axis,
                        "members": member_bits,
                    });
                    let selection_json = serde_json::json!({
                        "resolved_base": selection.resolved_base(),
                        "sorted_excludes": selection.sorted_excludes(),
                        "semantics": "published-membership-minus-named-excludes",
                    });
                    self.participation_cache = Some(CachedParticipationMask {
                        universe_name: name.clone(),
                        resolved_base: selection.resolved_base().to_string(),
                        sorted_excludes: selection.sorted_excludes().to_vec(),
                        window_start: range.start(),
                        window_end,
                        cutoff: self.cutoff,
                        mask: mask.clone(),
                        selection: selection_json.clone(),
                        axis,
                        bytes: est_bytes,
                    });
                    (Some(mask), Some(selection_json))
                }
            }
        };
        // For the universe path the enumeration domain is the mask axis
        // (the just-materialized union); otherwise the declared supply
        // (cr-064 path, unchanged).
        let enumeration: Vec<String> = match &universe_mask {
            Some(mask) => mask["axis"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|s| s.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default(),
            None => self
                .data_env
                .as_ref()
                .map(|env| env.env.symbols_ordered())
                .unwrap_or_default(),
        };
        let mut inputs: Vec<serde_json::Value> = Vec::new();
        for instrument in enumeration {
            // Same order as the Rust E2E's hand-built mixed refs
            // (derived group first, then physical) so the two faces
            // exercise one shape.
            if let Some(dataset) = &derived_dataset {
                inputs.push(serde_json::json!({
                    "pool": {
                        "dataset": dataset,
                        "instrument": instrument,
                        "window": [fmt_day(&range.start()), fmt_day(&window_end)],
                        "columns": asof_columns,
                    }
                }));
            }
            if let Some(dataset) = &base_dataset {
                inputs.push(serde_json::json!({
                    "pool": {
                        "dataset": dataset,
                        "instrument": instrument,
                        "window": [fmt_day(&range.start()), fmt_day(&window_end)],
                        "columns": base_columns,
                    }
                }));
            }
        }
        if inputs.is_empty() {
            return Err(LabError::Internal(
                "FactorRun data refs injection requires a non-empty instrument supply \
                 (declared [instrument] symbols or a non-empty universe union; cr-064/066)"
                    .into(),
            ));
        }
        let inputs = inputs
            .into_iter()
            .map(|input| {
                serde_json::from_value::<scheduler::FactorPoolInput>(input).map_err(|error| {
                    LabError::Internal(format!(
                        "FactorRun data refs injection: pool input encode failed: {error}"
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mask = universe_mask
            .map(|mask| {
                serde_json::from_value::<scheduler::FactorUniverseMask>(mask).map_err(|error| {
                    LabError::Internal(format!(
                        "FactorRun data refs injection: universe mask encode failed: {error}"
                    ))
                })
            })
            .transpose()?;
        let selection = universe_selection
            .map(|selection| {
                serde_json::from_value::<scheduler::FactorUniverseSelection>(selection).map_err(
                    |error| {
                        LabError::Internal(format!(
                            "FactorRun data refs injection: universe selection encode failed: {error}"
                        ))
                    },
                )
            })
            .transpose()?;
        Ok(scheduler::FactorDataRefs {
            direction: None,
            universe: universe_ref,
            mask,
            selection,
            max_task_allocation_bytes: None,
            inputs,
        })
    }

    /// A-05: one node execution with the retry loop. Retryable errors retry
    /// up to `retry.max_attempts`; NonRetryable fails immediately; Escalate
    /// fails and records an audit incident event. In B4 no workstation error
    /// is classified Retryable, so the branch is structurally present but
    /// unreachable until B5 wiring introduces transient errors.
    fn execute_node(
        &mut self,
        task_id: &TaskId,
        graph: &mut StoredGraph,
        idx: usize,
    ) -> Result<(), LabError> {
        let persistence = self.memory_persistence("task execution")?.clone();
        // cr-058 v6: FactorRun data_refs injection — the binding emits a
        // direction-only envelope (`{"direction": ...}`); lab state + TOML
        // routes complete the pool-ref JSON here (N-16 fail-closed: missing
        // data_range / "1d" route / unparseable expression = explicit Err).
        if graph.nodes[idx].spec.kind == scheduler::TaskKind::FactorRun
            && graph.nodes[idx].spec.inputs.len() == 4
            && let Ok(v) =
                serde_json::from_str::<serde_json::Value>(&graph.nodes[idx].spec.inputs[3])
            && v.as_object().is_some_and(|o| !o.contains_key("inputs"))
        {
            let direction = v["direction"].as_str().unwrap_or("long").to_string();
            let expression = alfars_expr::parse_checked_program(
                &graph.nodes[idx].spec.inputs[1],
                &alfars_expr::OperatorRegistry::platform(),
            )
            .map_err(|e| {
                LabError::Internal(format!(
                    "FactorRun data refs injection: expression parse failed: {e:?}"
                ))
            })?;
            let universe_ref = v
                .get("universe")
                .and_then(|u| u.as_str())
                .map(str::to_string);
            let mut refs = self.factor_run_data_refs_for_fields(
                expression.referenced_fields(),
                expression.root_frequency(),
                universe_ref.as_deref(),
            )?;
            refs.direction = Some(direction);
            let current_id = graph.nodes[idx].spec.id.clone();
            // Pass the dependent strict backtest's allocation cap into the
            // FactorRun envelope. The FactorRun Data stage runs before the
            // backtest and would otherwise be uncapped; the station uses this
            // to bound the on-demand materialization (retained Pool + chunk
            // transient) under the same 8 GB cap that later covers Data +
            // executor. Multiple dependents use the tightest cap (fail
            // closed); a standalone FactorRun stays uncapped.
            let mut dependent_caps = Vec::new();
            for node in graph
                .nodes
                .iter()
                .filter(|node| node.spec.kind == scheduler::TaskKind::FactorBacktestRun)
                .filter(|node| {
                    node.spec.depends_on.contains(&current_id)
                        || graph
                            .edges
                            .iter()
                            .any(|(from, to)| *to == node.spec.id && *from == current_id)
                })
            {
                // A dependent backtest's cap must bound this FactorRun's Data
                // stage too. A malformed dependent spec is an explicit Err,
                // never a silent uncapped fallback (fail closed).
                let input = node.spec.inputs.first().ok_or_else(|| {
                    LabError::Internal(
                        "dependent FactorBacktestRun has no factor-backtest-spec.v1 input".into(),
                    )
                })?;
                let spec = serde_json::from_str::<crate::records::FactorBacktestSpec>(input)
                    .map_err(|error| {
                        LabError::Internal(format!(
                            "dependent FactorBacktestRun spec invalid: {error}"
                        ))
                    })?;
                dependent_caps.push(spec.max_task_allocation_bytes);
            }
            refs.max_task_allocation_bytes = dependent_caps.into_iter().min();
            graph.nodes[idx].spec.inputs[3] = serde_json::to_string(&refs).map_err(|error| {
                LabError::Internal(format!(
                    "FactorRun data refs injection: envelope encode failed: {error}"
                ))
            })?;
        }
        if graph.nodes[idx].spec.kind == scheduler::TaskKind::MineRun {
            if graph.nodes[idx].spec.inputs.len() != 1 {
                return Err(LabError::Internal(
                    "MineRun requires exactly one canonical request input".into(),
                ));
            }
            let request = alfars_mine::MineRunRequest::decode_canonical(
                graph.nodes[idx].spec.inputs[0].as_bytes(),
            )
            .map_err(|error| LabError::Internal(format!("MineRun request invalid: {error}")))?;
            let fingerprint = request.deterministic_fingerprint().map_err(|error| {
                LabError::Internal(format!("MineRun request identity failed: {error}"))
            })?;
            if graph.nodes[idx].spec.id.as_str() != format!("mine-{fingerprint}")
                || graph.nodes[idx].spec.outputs != [fingerprint]
            {
                return Err(LabError::IdempotencyConflict {
                    task_id: graph.nodes[idx].spec.id.as_str().into(),
                });
            }
        }
        let max_attempts = graph.nodes[idx].spec.retry.max_attempts;
        // Dependency-consuming stations resolve immutable predecessor
        // artifacts from the same depends_on/edge relation used by the
        // topological scheduler. A combined MatrixScreenRun consumes the
        // strict backtest's exact FactorWeightMatrix; standalone T1 has no
        // such predecessor and performs its own one-off conversion.
        let dep_artifacts: Vec<String> = if matches!(
            graph.nodes[idx].spec.kind,
            scheduler::TaskKind::DiagRun
                | scheduler::TaskKind::FactorBacktestRun
                | scheduler::TaskKind::MatrixScreenRun
        ) {
            let mut predecessors: Vec<TaskId> = graph.nodes[idx].spec.depends_on.clone();
            for (a, b) in &graph.edges {
                if *b == graph.nodes[idx].spec.id {
                    predecessors.push(a.clone());
                }
            }
            let mut artifacts = Vec::new();
            for pred in predecessors {
                if let Some(pred_idx) = graph.node_index(&pred) {
                    artifacts.extend(graph.nodes[pred_idx].artifacts.clone());
                }
            }
            artifacts
        } else {
            Vec::new()
        };
        let recovered_mine_attempts = graph.nodes[idx].spec.kind == TaskKind::MineRun
            && graph.nodes[idx].state == TaskState::Retrying
            && graph.nodes[idx].attempts > 0
            && graph.nodes[idx].error.is_none();
        let mut attempts = if recovered_mine_attempts {
            graph.nodes[idx].attempts
        } else {
            0
        };
        loop {
            attempts += 1;
            graph.nodes[idx].attempts = attempts;
            let node_started = self.now();
            graph.nodes[idx].state = TaskState::Running;
            graph.nodes[idx].started_at = node_started.0;
            self.persist_graph(task_id, graph)?;
            if graph.storage_schema != "lab-graph.v1" {
                return Err(LabError::Internal(format!(
                    "unsupported task graph schema {:?}; resubmit the task",
                    graph.storage_schema
                )));
            }
            let research_ctx = self
                .cutoff
                .map(|cutoff| ResearchCtx::new(ResearchCutoff::Instant(cutoff), self.generation));
            let task_kind = graph.nodes[idx].spec.kind;
            let task_spec = graph.nodes[idx].spec.clone();
            let task_inputs = graph.nodes[idx].spec.inputs.clone();
            let task_outputs = graph.nodes[idx].spec.outputs.clone();
            let node_id = graph.nodes[idx].spec.id.clone();
            let outcome = match task_kind {
                TaskKind::FactorReserve => self.run_factor_reserve_task(&task_inputs),
                TaskKind::FactorBatchRun => self.run_factor_batch_task(&task_inputs),
                TaskKind::BookRun if node_id.as_str().starts_with("opt-") => {
                    self.run_opt_task(&node_id, &task_inputs, &task_outputs)
                }
                TaskKind::BacktestRun if node_id.as_str().starts_with("account-backtest-") => {
                    self.run_account_backtest_task(&node_id, &task_inputs, &task_outputs)
                }
                TaskKind::PortfolioRun => (|| {
                    let request = scheduler::portfolio_request_from_task(&task_spec)?;
                    let prepared = self.prepare_portfolio(request)?;
                    let run = self.complete_portfolio(prepared)?;
                    Ok(scheduler::TaskOutcome {
                        artifacts: vec![format!("portfolio-run:{}", run.id().as_str())],
                        audit_ids: Vec::new(),
                    })
                })(),
                _ => scheduler::run_node(
                    &task_kind,
                    task_id,
                    &graph.nodes[idx].spec.id,
                    graph.submitted_at,
                    &task_inputs,
                    &dep_artifacts,
                    &mut self.audit,
                    &mut self.registry,
                    self.clock.as_ref(),
                    research_ctx,
                    &mut self.tags,
                    self.data_env.as_mut(),
                    &persistence,
                ),
            };
            match outcome {
                Ok(out) => {
                    // cr-045: BookRun/Portfolio artifacts auto-persisted (refresh consumption channel).
                    for artifact in &out.artifacts {
                        if let Some(json) = artifact.strip_prefix("book:")
                            && let Ok(v) = serde_json::from_str::<serde_json::Value>(json)
                            && let Some(fp) = v["fingerprint"].as_str()
                        {
                            let _ = self
                                .checkpoint_store()
                                .save(&Checkpoint::new(format!("lab.book.{fp}")), json.as_bytes());
                        } else if let Some(json) = artifact.strip_prefix("portfolio:")
                            && let Ok(rec) =
                                serde_json::from_str::<crate::records::PortfolioRecord>(json)
                        {
                            let _ = self.checkpoint_store().save(
                                &Checkpoint::new(format!("lab.portfolio.{}", rec.book_fingerprint)),
                                json.as_bytes(),
                            );
                        }
                    }
                    graph.nodes[idx].state = TaskState::Succeeded;
                    graph.nodes[idx].finished_at = Some(self.now().0);
                    graph.nodes[idx].artifacts = out.artifacts;
                    graph.nodes[idx].audit_ids = out.audit_ids;
                    graph.nodes[idx].error = None;
                    self.persist_graph(task_id, graph)?;
                    return Ok(());
                }
                Err(e) => {
                    graph.nodes[idx].error = Some(format!("{e:?}"));
                    let class = scheduler::error_class(&e);
                    if class == ErrorClass::Escalate {
                        let _ = self.append_ritual(
                            &format!("task:{:?}:escalated", graph.nodes[idx].spec.kind),
                            &AuditEventKind::IncidentReview,
                        );
                    }
                    if class == ErrorClass::Retryable && attempts < max_attempts {
                        graph.nodes[idx].state = TaskState::Retrying;
                        self.persist_graph(task_id, graph)?;
                        continue;
                    }
                    graph.nodes[idx].state = TaskState::Failed;
                    graph.nodes[idx].finished_at = Some(self.now().0);
                    self.persist_graph(task_id, graph)?;
                    return Err(e);
                }
            }
        }
    }

    pub fn preflight(&self, batch: &ResearchBatch) -> PreflightReport {
        let inputs: Vec<String> = batch.tasks.iter().flat_map(|t| t.inputs.clone()).collect();
        let report = self.gate(&GateRequest {
            kind: GateKind::PreFlight,
            inputs,
        });
        PreflightReport {
            ok: matches!(report.verdict, GateVerdict::Pass),
            checks: report.checks,
            at: report.at,
        }
    }

    pub fn gate(&self, request: &GateRequest) -> GateReport {
        self.gate_with(request, false)
    }

    /// cr-061: gate evaluation with the DataSync-only derivation — a
    /// submission whose tasks are all DataSync is exempt from the
    /// data_range check (ingest windows belong to the dataset); the
    /// conservative default (`gate`) never exempts.
    fn gate_with(&self, request: &GateRequest, datasync_only: bool) -> GateReport {
        let persistence = match self.memory_persistence("legacy gate evaluation") {
            Ok(store) => store,
            Err(error) => {
                let reason = error.to_string();
                return GateReport {
                    request: request.clone(),
                    verdict: GateVerdict::Block {
                        reason: reason.clone(),
                    },
                    checks: vec![PreflightCheck {
                        name: "persistence.backend".into(),
                        status: CheckStatus::Fail,
                        detail: reason,
                    }],
                    at: self.clock.now(),
                };
            }
        };
        let ctx = gates::GateCtx {
            research_ctx: self.research_ctx(),
            data_range: self.data_range,
            datasync_only,
            persistence,
            at: self.clock.now(),
            epoch_error: self.epoch_load_error.as_deref(),
        };
        gates::evaluate(request, &ctx)
    }

    pub fn deploy(&mut self, plan: &ReleasePlan) -> Result<DeploymentRecord, LabError> {
        self.ensure_open()?;
        let at = self.now();
        let audit_id = self.append_and_archive(
            &format!("release:{}:{}", plan.release_id, plan.target),
            &AuditEventKind::ParamChange,
            at,
        )?;
        let record = DeploymentRecord {
            release_id: plan.release_id.clone(),
            version: plan.version.clone(),
            config_version: plan.config_version.clone(),
            env_diff: None,
            at,
            audit_id,
        };
        self.store_release(&plan.release_id, &record)?;
        self.push_telemetry(TelemetryKind::Throughput, "deploy", 1.0, at);
        Ok(record)
    }

    pub fn rollback(&mut self, release_id: &str) -> Result<DeploymentRecord, LabError> {
        self.ensure_open()?;
        let at = self.now();
        // cr-046 I-39: rollback = stop new orders + position reconciliation +
        // restore the last approved Book; already-filled orders are irrevocable
        // (audit facts are retained).
        self.append_ritual(
            &format!("rollback:stop-new-orders:{release_id}"),
            &AuditEventKind::IncidentReview,
        )?;
        let deployed = self.load_release(release_id)?;
        let audit_id = self.append_and_archive(
            &format!("rollback:{}:{}", release_id, deployed.version),
            &AuditEventKind::ParamChange,
            at,
        )?;
        let record = DeploymentRecord {
            release_id: release_id.to_string(),
            version: "rollback".to_string(),
            config_version: deployed.config_version,
            env_diff: None,
            at,
            audit_id,
        };
        self.store_release(release_id, &record)?;
        self.push_telemetry(TelemetryKind::Throughput, "rollback", 1.0, at);
        Ok(record)
    }

    fn store_release(&self, release_id: &str, record: &DeploymentRecord) -> Result<(), LabError> {
        let json = serde_json::to_vec(record)
            .map_err(|e| LabError::Internal(format!("deployment record serialize failed: {e}")))?;
        self.checkpoint_store()
            .save(&Checkpoint::new(format!("lab.release.{release_id}")), &json)
            .map_err(|e| LabError::Internal(format!("deployment record persist failed: {e}")))
    }

    fn load_release(&self, release_id: &str) -> Result<DeploymentRecord, LabError> {
        let bytes = self
            .checkpoint_store()
            .load(&Checkpoint::new(format!("lab.release.{release_id}")))
            .map_err(|_| LabError::TaskNotFound)?;
        serde_json::from_slice(&bytes)
            .map_err(|e| LabError::Internal(format!("deployment record deserialize failed: {e}")))
    }

    /// cr-039 B5: task-artifact report access (lab-surface §1.8). Loads by
    /// task id from persistence and parses the artifact
    /// (factor:<id> -> RegisterReport, sync:<json> -> SyncReport (cr-057beta
    /// §F), ...); no report artifact -> Internal.
    pub fn result(&self, task_id: &TaskId) -> Result<Report, LabError> {
        self.ensure_open()?;
        let bytes = self
            .checkpoint_store()
            .load(&Self::checkpoint_key(task_id))
            .map_err(|_| LabError::TaskNotFound)?;
        let graph: StoredGraph = serde_json::from_slice(&bytes)
            .map_err(|e| LabError::Internal(format!("task state deserialize failed: {e}")))?;
        if let Some(node) = graph
            .nodes
            .iter()
            .find(|node| node.state == TaskState::Failed)
        {
            return Err(LabError::Internal(format!(
                "task '{}' failed: {}",
                node.spec.id.as_str(),
                node.error.as_deref().unwrap_or("unknown task failure")
            )));
        }
        for node in &graph.nodes {
            if node.spec.kind == TaskKind::MineRun {
                let registry = &self
                    .data_env
                    .as_ref()
                    .ok_or_else(|| {
                        LabError::Internal(
                            "MineRun replay requires the config-assembled Data registry".into(),
                        )
                    })?
                    .env
                    .registry;
                return scheduler::replay_mine_artifacts(&node.artifacts, &node.spec.id, registry)
                    .map(Report::Mine);
            }
            for artifact in &node.artifacts {
                if let Some(json) = artifact.strip_prefix("reservation:") {
                    let reservation = serde_json::from_str(json).map_err(|error| {
                        LabError::Internal(format!("factor reservation artifact invalid: {error}"))
                    })?;
                    return Ok(Report::Reservation(reservation));
                }
                if let Some(value) = artifact.strip_prefix("factorbatch:") {
                    let batch_id =
                        alfars_warehouse::WarehouseBatchId::parse(value).map_err(|error| {
                            LabError::Internal(format!(
                                "factor batch artifact identity invalid: {error}"
                            ))
                        })?;
                    let store = self.factor_warehouse.as_ref().ok_or_else(|| {
                        LabError::DependencyFailed {
                            task: "FactorWarehouse".to_string(),
                            reason: "not configured".to_string(),
                        }
                    })?;
                    return factor_warehouse::reconstruct_factor_batch_report(
                        store,
                        &self.registry,
                        &batch_id,
                    )
                    .map(Report::FactorBatch);
                }
                if artifact.starts_with("factor:") {
                    return Err(LabError::Internal(
                        "legacy factor registration artifact is retired; use FactorReserve"
                            .to_string(),
                    ));
                }
                if let Some(json) = artifact.strip_prefix("book:") {
                    let rec: crate::records::BookRecord = serde_json::from_str(json)
                        .map_err(|e| LabError::Internal(format!("book artifact invalid: {e}")))?;
                    return Ok(Report::Book(rec));
                }
                if let Some(json) = artifact.strip_prefix("portfolio:") {
                    let rec: crate::records::PortfolioRecord =
                        serde_json::from_str(json).map_err(|e| {
                            LabError::Internal(format!("portfolio artifact invalid: {e}"))
                        })?;
                    return Ok(Report::LegacyPortfolio(rec));
                }
                if let Some(value) = artifact.strip_prefix("portfolio-run:") {
                    if value.len() != 64
                        || !value
                            .as_bytes()
                            .iter()
                            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
                    {
                        return Err(LabError::Portfolio {
                            kind: LabPortfolioErrorKind::UnsupportedFormat,
                            detail: "invalid PortfolioRunId artifact".into(),
                        });
                    }
                    let id = alfars_portfolio::legacy::t4::PortfolioRunId::from_digest(
                        value.to_string(),
                    );
                    return self.get_portfolio(&id).map(Report::Portfolio);
                }
                if let Some(value) = artifact.strip_prefix("opt:") {
                    let id = alfars_contracts::domain_ids::opt::OptRunId::parse(value).map_err(
                        |error| {
                            LabError::Internal(format!("OptRun artifact identity invalid: {error}"))
                        },
                    )?;
                    return self.get_opt(&id).map(Report::Opt);
                }
                if artifact.starts_with("factorset:") {
                    return Err(LabError::Internal(
                        "legacy FactorSet artifact is retired; use FactorResearch.list".to_string(),
                    ));
                }
                if let Some(json) = artifact.strip_prefix("strat:") {
                    let rec: alfars_strat::legacy::factor_warehouse::StratRecord =
                        serde_json::from_str(json).map_err(|e| {
                            LabError::Internal(format!("strat artifact invalid: {e}"))
                        })?;
                    return Ok(Report::Strat(rec));
                }
                if let Some(json) = artifact.strip_prefix("diag:") {
                    let v: serde_json::Value = serde_json::from_str(json)
                        .map_err(|e| LabError::Internal(format!("diag artifact invalid: {e}")))?;
                    if v.get("report").is_some() && v.get("binding").is_some() {
                        let output =
                            alfars_diag::legacy::factor_evidence::StrictFactorTestOutput::decode(
                                json,
                            )
                            .map_err(|error| {
                                LabError::Internal(format!("strict diag output invalid: {error:?}"))
                            })?;
                        let strict = output.report;
                        return Ok(Report::Diag(DiagReport {
                            factor_id: strict.factor_id.as_u64().to_string(),
                            ic: None,
                            icir: None,
                            ic_positive_ratio: None,
                            ic_series: Vec::new(),
                            decay: None,
                            sample_size: 0,
                            screen: None,
                            strict: Some(strict),
                        }));
                    }
                    if v.get("format_version").and_then(serde_json::Value::as_u64) == Some(1)
                        && v.get("semantics").and_then(serde_json::Value::as_str)
                            == Some("strict-signed-factor-test")
                    {
                        let strict =
                            alfars_diag::legacy::factor_evidence::StrictFactorTestReport::decode(
                                json,
                            )
                            .map_err(|error| {
                                LabError::Internal(format!(
                                    "strict diag artifact invalid: {error:?}"
                                ))
                            })?;
                        return Ok(Report::Diag(DiagReport {
                            factor_id: strict.factor_id.as_u64().to_string(),
                            ic: None,
                            icir: None,
                            ic_positive_ratio: None,
                            ic_series: Vec::new(),
                            decay: None,
                            sample_size: 0,
                            screen: None,
                            strict: Some(strict),
                        }));
                    }
                    // cr-068: the screen section rides the artifact as a full
                    // wire payload (absent/null = the IC-family-only form).
                    let screen = match v.get("screen") {
                        Some(section) if !section.is_null() => Some(
                            alfars_diag::legacy::screen::screen_section_from_wire(section)
                                .map_err(|reason| {
                                    LabError::Internal(format!(
                                        "diag artifact screen section invalid: {reason}"
                                    ))
                                })?,
                        ),
                        _ => None,
                    };
                    return Ok(Report::Diag(DiagReport {
                        factor_id: v["factor"].as_u64().unwrap_or(0).to_string(),
                        ic: v["ic"].as_f64(),
                        icir: v["icir"].as_f64(),
                        ic_positive_ratio: v["ic_positive_ratio"].as_f64(),
                        ic_series: v["ic_series"]
                            .as_array()
                            .map(|rows| {
                                rows.iter()
                                    .filter_map(|row| {
                                        let pair = row.as_array()?;
                                        Some((pair.first()?.as_u64()?, pair.get(1)?.as_f64()?))
                                    })
                                    .collect()
                            })
                            .unwrap_or_default(),
                        decay: v["decay"].as_str().map(|s| s.to_string()),
                        sample_size: v["sample_size"].as_u64().unwrap_or(0) as usize,
                        screen,
                        strict: None,
                    }));
                }
                if let Some(json) = artifact.strip_prefix("factorvalue:") {
                    let rec = crate::records::FactorValueRecord::decode(
                        json,
                        self.data_env.as_ref().map(|env| &env.env.registry),
                    )
                    .map_err(|e| {
                        LabError::Internal(format!("factorvalue artifact invalid: {e:?}"))
                    })?;
                    return Ok(Report::FactorRun(rec));
                }
                if let Some(json) = artifact.strip_prefix("backtest:") {
                    let rec: crate::records::BacktestRunRecord = serde_json::from_str(json)
                        .map_err(|e| {
                            LabError::Internal(format!("backtest artifact invalid: {e}"))
                        })?;
                    return Ok(Report::Backtest(rec));
                }
                if let Some(value) = artifact.strip_prefix("account-backtest:") {
                    let id =
                        alfars_executor::legacy::account_matrix::AccountBacktestId::parse(value)
                            .map_err(|error| {
                                LabError::Internal(format!(
                                    "account backtest artifact id invalid: {error}"
                                ))
                            })?;
                    return self.get_account_backtest(&id).map(Report::AccountBacktest);
                }
                if let Some(json) = artifact.strip_prefix("matrixscreen:") {
                    let rec = crate::records::MatrixScreenRecord::decode(
                        json,
                        self.data_env.as_ref().map(|env| &env.env.registry),
                    )
                    .map_err(|error| {
                        LabError::Internal(format!("matrixscreen artifact invalid: {error:?}"))
                    })?;
                    return Ok(Report::MatrixScreen(rec));
                }
                if let Some(json) = artifact.strip_prefix("factorbacktest:") {
                    let rec =
                        crate::records::FactorBacktestRecord::decode(json).map_err(|error| {
                            LabError::Internal(format!(
                                "factorbacktest artifact invalid: {error:?}"
                            ))
                        })?;
                    return Ok(Report::FactorBacktest(rec));
                }
                if let Some(json) = artifact.strip_prefix("reconcile:") {
                    let rec: crate::records::ExecutionReconcileReport = serde_json::from_str(json)
                        .map_err(|e| {
                            LabError::Internal(format!("reconcile artifact invalid: {e}"))
                        })?;
                    return Ok(Report::Reconcile(rec));
                }
                // cr-057beta §F: the DataSync station's `sync:<receipt
                // json>` artifact surfaces as Report::Sync (batch-4 leftover
                // d1 — without this branch a successful DataSync read as
                // "task has no report artifact").
                if let Some(json) = artifact.strip_prefix("sync:") {
                    let rec: crate::records::SyncReport = serde_json::from_str(json)
                        .map_err(|e| LabError::Internal(format!("sync artifact invalid: {e}")))?;
                    return Ok(Report::Sync(rec));
                }
            }
        }
        Err(LabError::Internal(match &self.last_node_error {
            // cr-066: surface the swallowed node error — the real reason
            // beats a generic "no report artifact" for failed graphs.
            Some(reason) => {
                format!("task has no report artifact (node failed: {reason})")
            }
            None => "task has no report artifact".to_string(),
        }))
    }

    /// Return every recognized report-bearing node in stored task order.
    /// This is deliberately separate from `result`, whose first-report
    /// behavior is retained for compatibility.
    pub fn results(&self, graph_id: &TaskId) -> Result<Vec<(TaskId, Report)>, LabError> {
        self.ensure_open()?;
        let bytes = self
            .checkpoint_store()
            .load(&Self::checkpoint_key(graph_id))
            .map_err(|_| LabError::TaskNotFound)?;
        let graph: StoredGraph = serde_json::from_slice(&bytes)
            .map_err(|e| LabError::Internal(format!("task state deserialize failed: {e}")))?;
        let mut seen = std::collections::HashSet::new();
        let mut reports = Vec::new();
        for node in &graph.nodes {
            if !seen.insert(node.spec.id.as_str().to_string()) {
                return Err(LabError::Internal(format!(
                    "duplicate task id '{}' in stored graph",
                    node.spec.id.as_str()
                )));
            }
            if node.state != TaskState::Succeeded {
                return Err(LabError::Internal(format!(
                    "task '{}' is not successfully complete ({:?}): {}",
                    node.spec.id.as_str(),
                    node.state,
                    node.error.as_deref().unwrap_or("no error detail")
                )));
            }
            if node.spec.kind == TaskKind::MineRun {
                let registry = &self
                    .data_env
                    .as_ref()
                    .ok_or_else(|| {
                        LabError::Internal(
                            "MineRun replay requires the config-assembled Data registry".into(),
                        )
                    })?
                    .env
                    .registry;
                let record =
                    scheduler::replay_mine_artifacts(&node.artifacts, &node.spec.id, registry)?;
                reports.push((node.spec.id.clone(), Report::Mine(record)));
                continue;
            }
            let mut node_report = None;
            for artifact in &node.artifacts {
                let Some(report) = self.decode_report_artifact(artifact)? else {
                    if artifact.starts_with("mine-input:") || artifact.starts_with("mine-source:") {
                        continue;
                    }
                    return Err(LabError::Internal(format!(
                        "task '{}' produced an unknown report artifact prefix",
                        node.spec.id.as_str()
                    )));
                };
                if node_report.replace(report).is_some() {
                    return Err(LabError::Internal(format!(
                        "task '{}' produced more than one recognized report artifact",
                        node.spec.id.as_str()
                    )));
                }
            }
            if let Some(report) = node_report {
                reports.push((node.spec.id.clone(), report));
            }
        }
        Ok(reports)
    }

    fn decode_report_artifact(&self, artifact: &str) -> Result<Option<Report>, LabError> {
        if let Some(json) = artifact.strip_prefix("reservation:") {
            return serde_json::from_str(json)
                .map(Report::Reservation)
                .map(Some)
                .map_err(|error| {
                    LabError::Internal(format!("factor reservation artifact invalid: {error}"))
                });
        }
        if let Some(value) = artifact.strip_prefix("factorbatch:") {
            let batch_id = alfars_warehouse::WarehouseBatchId::parse(value).map_err(|error| {
                LabError::Internal(format!("factor batch artifact identity invalid: {error}"))
            })?;
            let store =
                self.factor_warehouse
                    .as_ref()
                    .ok_or_else(|| LabError::DependencyFailed {
                        task: "FactorWarehouse".to_string(),
                        reason: "not configured".to_string(),
                    })?;
            return factor_warehouse::reconstruct_factor_batch_report(
                store,
                &self.registry,
                &batch_id,
            )
            .map(Report::FactorBatch)
            .map(Some);
        }
        if artifact.starts_with("factor:") {
            return Err(LabError::Internal(
                "legacy factor registration artifact is retired; use FactorReserve".to_string(),
            ));
        }
        if let Some(json) = artifact.strip_prefix("book:") {
            return serde_json::from_str(json)
                .map(Report::Book)
                .map(Some)
                .map_err(|e| LabError::Internal(format!("book artifact invalid: {e}")));
        }
        if let Some(json) = artifact.strip_prefix("portfolio:") {
            return serde_json::from_str(json)
                .map(Report::LegacyPortfolio)
                .map(Some)
                .map_err(|e| LabError::Internal(format!("portfolio artifact invalid: {e}")));
        }
        if let Some(value) = artifact.strip_prefix("portfolio-run:") {
            if value.len() != 64
                || !value
                    .as_bytes()
                    .iter()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
            {
                return Err(LabError::Portfolio {
                    kind: LabPortfolioErrorKind::UnsupportedFormat,
                    detail: "invalid PortfolioRunId artifact".into(),
                });
            }
            let id = alfars_portfolio::legacy::t4::PortfolioRunId::from_digest(value.to_string());
            return self.get_portfolio(&id).map(Report::Portfolio).map(Some);
        }
        if artifact.starts_with("factorset:") {
            return Err(LabError::Internal(
                "legacy FactorSet artifact is retired; use FactorResearch.list".to_string(),
            ));
        }
        if let Some(json) = artifact.strip_prefix("strat:") {
            return serde_json::from_str(json)
                .map(Report::Strat)
                .map(Some)
                .map_err(|e| LabError::Internal(format!("strat artifact invalid: {e}")));
        }
        if artifact.starts_with("mine:") {
            return Err(LabError::Internal(
                "MineRun must be decoded with its sibling phase/source owners".into(),
            ));
        }
        if artifact.starts_with("mine-input:") || artifact.starts_with("mine-source:") {
            return Ok(None);
        }
        if let Some(json) = artifact.strip_prefix("factorvalue:") {
            return crate::records::FactorValueRecord::decode(
                json,
                self.data_env.as_ref().map(|env| &env.env.registry),
            )
            .map(Report::FactorRun)
            .map(Some)
            .map_err(|e| LabError::Internal(format!("factorvalue artifact invalid: {e:?}")));
        }
        if let Some(json) = artifact.strip_prefix("backtest:") {
            return serde_json::from_str(json)
                .map(Report::Backtest)
                .map(Some)
                .map_err(|e| LabError::Internal(format!("backtest artifact invalid: {e}")));
        }
        if let Some(value) = artifact.strip_prefix("account-backtest:") {
            let id = alfars_executor::legacy::account_matrix::AccountBacktestId::parse(value)
                .map_err(|error| {
                    LabError::Internal(format!("account backtest artifact id invalid: {error}"))
                })?;
            return self
                .get_account_backtest(&id)
                .map(Report::AccountBacktest)
                .map(Some);
        }
        if let Some(json) = artifact.strip_prefix("matrixscreen:") {
            return crate::records::MatrixScreenRecord::decode(
                json,
                self.data_env.as_ref().map(|env| &env.env.registry),
            )
            .map(Report::MatrixScreen)
            .map(Some)
            .map_err(|e| LabError::Internal(format!("matrixscreen artifact invalid: {e:?}")));
        }
        if let Some(json) = artifact.strip_prefix("factorbacktest:") {
            return crate::records::FactorBacktestRecord::decode(json)
                .map(Report::FactorBacktest)
                .map(Some)
                .map_err(|e| {
                    LabError::Internal(format!("factorbacktest artifact invalid: {e:?}"))
                });
        }
        if let Some(json) = artifact.strip_prefix("reconcile:") {
            return serde_json::from_str(json)
                .map(Report::Reconcile)
                .map(Some)
                .map_err(|e| LabError::Internal(format!("reconcile artifact invalid: {e}")));
        }
        if let Some(json) = artifact.strip_prefix("sync:") {
            return serde_json::from_str(json)
                .map(Report::Sync)
                .map(Some)
                .map_err(|e| LabError::Internal(format!("sync artifact invalid: {e}")));
        }
        if let Some(json) = artifact.strip_prefix("diag:") {
            let value: serde_json::Value = serde_json::from_str(json)
                .map_err(|e| LabError::Internal(format!("diag artifact invalid: {e}")))?;
            if value.get("report").is_some() && value.get("binding").is_some() {
                let output =
                    alfars_diag::legacy::factor_evidence::StrictFactorTestOutput::decode(json)
                        .map_err(|error| {
                            LabError::Internal(format!("strict diag output invalid: {error:?}"))
                        })?;
                let strict = output.report;
                return Ok(Some(Report::Diag(DiagReport {
                    factor_id: strict.factor_id.as_u64().to_string(),
                    ic: None,
                    icir: None,
                    ic_positive_ratio: None,
                    ic_series: Vec::new(),
                    decay: None,
                    sample_size: 0,
                    screen: None,
                    strict: Some(strict),
                })));
            }
            if value
                .get("format_version")
                .and_then(serde_json::Value::as_u64)
                == Some(1)
            {
                let strict =
                    alfars_diag::legacy::factor_evidence::StrictFactorTestReport::decode(json)
                        .map_err(|error| {
                            LabError::Internal(format!("strict diag artifact invalid: {error:?}"))
                        })?;
                return Ok(Some(Report::Diag(DiagReport {
                    factor_id: strict.factor_id.as_u64().to_string(),
                    ic: None,
                    icir: None,
                    ic_positive_ratio: None,
                    ic_series: Vec::new(),
                    decay: None,
                    sample_size: 0,
                    screen: None,
                    strict: Some(strict),
                })));
            }
            let screen = match value.get("screen") {
                Some(section) if !section.is_null() => Some(
                    alfars_diag::legacy::screen::screen_section_from_wire(section).map_err(
                        |reason| {
                            LabError::Internal(format!("diag artifact screen invalid: {reason}"))
                        },
                    )?,
                ),
                _ => None,
            };
            return Ok(Some(Report::Diag(DiagReport {
                factor_id: value["factor"].as_u64().unwrap_or(0).to_string(),
                ic: value["ic"].as_f64(),
                icir: value["icir"].as_f64(),
                ic_positive_ratio: value["ic_positive_ratio"].as_f64(),
                ic_series: value["ic_series"]
                    .as_array()
                    .map(|rows| {
                        rows.iter()
                            .filter_map(|row| {
                                let pair = row.as_array()?;
                                Some((pair.first()?.as_u64()?, pair.get(1)?.as_f64()?))
                            })
                            .collect()
                    })
                    .unwrap_or_default(),
                decay: value["decay"].as_str().map(str::to_string),
                sample_size: value["sample_size"].as_u64().unwrap_or(0) as usize,
                screen,
                strict: None,
            })));
        }
        Ok(None)
    }

    // ------------------------------------------------------------------
    // cr-045 (T6 batch 1): production dual control plane (lab-surface §1.8/§1.9; algo A-15)
    // ------------------------------------------------------------------

    /// Binds the price-query handle (cr-045 R3-F2): the pseudo-prod harness
    /// reads real ticks and injects them via DataPool::insert; production
    /// ingestion (Feed->Archive->Pool) belongs to DEBT-032. Consumers =
    /// cr-045 paper tests + cr-046 lib from_env.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn bind_data_pool(&mut self, pool: DataPool) {
        self.data_pool = Some(pool);
    }

    /// cr-057beta §B: retain the from_config-assembled data environment —
    /// the spec §3.1 DataSync station note's "lab holds the data
    /// environment" landing point (previously assembled and discarded, only
    /// a placeholder DataPool bound). The DataSync/FactorRun stations reach
    /// the data face (Feed/Pool/Archive/Registry) through this hold.
    /// Consumer = cr-057beta lib `from_config`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn bind_data_env(&mut self, data_env: alfars_data::AssembledDataEnv) {
        self.onboarding_inputs = None;
        self.data_env = Some(scheduler::LabDataEnv::new(data_env));
    }

    /// Streaming decision-face supply (cr-052 A-19; cr-055 T2 signature
    /// migration): replay the dataset's event archive under the pseudo-prod
    /// lane ctx, aggregate prints (last price per instrument+day — quotes do
    /// not contribute, declared), drop events after the ctx water level (lab
    /// I-42 watermark = `ctx.water()`; replay order is non-decreasing so the
    /// first over-watermark event ends the scan), and return the pool plus
    /// the archive version (single source, N-2). The bare `cutoff: Timestamp`
    /// parameter form is abolished — the water is only expressible through a
    /// lane-entry `PseudoProdCtx`. Prices normalize from raw ticks to CNY at
    /// this single boundary (executor I-42; engine tick scale — DEBT-059
    /// channel pending). Empty result = explicit Err (fail-closed, no
    /// fabricated reference price). (Research supply does not flow through
    /// this verb — the research pool is assembled via `bind_data_pool`.)
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn ingest_replay_to_pool(
        &self,
        feed: &alfars_data::Feed,
        dataset: &alfars_core::ids::DatasetHandle,
        window: DateRange,
        ctx: &alfars_core::time::PseudoProdCtx,
    ) -> Result<(DataPool, alfars_core::ids::DataVersion), LabError> {
        let version = feed.archive_current_version(dataset).ok_or_else(|| {
            LabError::Internal(format!("no event archive for {dataset:?} (sync first)"))
        })?;
        let stream = feed
            .replay(
                &alfars_core::time::VisibilityCtx::PseudoProd(*ctx),
                dataset,
                window,
            )
            .map_err(|e| LabError::Internal(format!("replay failed: {e:?}")))?;
        let pool = DataPool::new(version.clone());
        let mut any = false;
        while let Some(ev) = stream.pop() {
            let alfars_data::FeedEvent::Trade { tick, .. } = ev else {
                continue;
            };
            if tick.at.micros() > ctx.water().micros() {
                break; // archive order is non-decreasing (cr-050)
            }
            let day_civil = tick
                .at
                .date_in(alfars_core::time::MarketTz::Utc)
                .map_err(|e| LabError::Internal(format!("invalid trade timestamp: {e}")))?;
            let day = alfars_core::time::TradingDate::from(day_civil);
            pool.insert(
                tick.instrument,
                day,
                tick.price / alfars_executor::legacy::matching::TICK_SCALE as f64,
            )
            .map_err(|e| LabError::Internal(format!("data pool insert failed: {e:?}")))?;
            any = true;
        }
        if !any {
            return Err(LabError::Internal(
                "empty stream: no prints within the water level (fail-closed)".into(),
            ));
        }
        Ok((pool, version))
    }

    /// Production-scale config (capital basis for the refresh target amount;
    /// refresh is rejected when unset). Consumers = cr-045 paper tests +
    /// cr-046 lib bindings.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn set_capital(&mut self, capital: f64) {
        self.capital = Some(capital);
    }

    /// cr-046 I-34/I-36: bind production identity (profile + role);
    /// production must declare exactly one role; the role selects the exposed
    /// verb set.
    pub fn bind_profile(&mut self, profile: &str, role: Option<&str>) {
        self.profile = Some(profile.to_string());
        self.role = role.map(|r| r.to_string());
    }

    fn ensure_role(&self, allowed: &str) -> Result<(), LabError> {
        match &self.profile {
            Some(p) if p == "production" => {
                let r = self.role.as_deref().ok_or_else(|| {
                    LabError::Internal("production profile requires exactly one role (I-34)".into())
                })?;
                if r != allowed {
                    return Err(LabError::Internal(format!(
                        "role={r} profile has no {allowed} (I-36)"
                    )));
                }
                Ok(())
            }
            _ => Ok(()), // research profile: no role constraint
        }
    }

    fn writer_role(&self) -> String {
        self.role
            .clone()
            .or_else(|| self.profile.clone())
            .unwrap_or_else(|| "research".to_string())
    }

    /// Decision plane (cr-039/045): gate -> load Portfolio/Book -> reference
    /// price -> persist RebalancePlan -> plan_id. Any step failure produces no
    /// new plan (I-29, no partial artifacts).
    pub fn refresh(&mut self, portfolio_id: &str, window: DateRange) -> Result<PlanId, LabError> {
        self.ensure_open()?;
        self.ensure_role("refresh")?;
        // cr-046 I-38: production data version pinned — revalidate the last
        // deployed package's reference-data version before refresh.
        if let Some((_pid, _ver, ref_version)) = &self.last_deployed
            && let Some(pool) = &self.data_pool
            && pool.version().fingerprint != *ref_version
        {
            return Err(LabError::Internal(format!(
                "production data version {} != package reference {} (I-38, data change requires new package deploy)",
                pool.version().fingerprint,
                ref_version
            )));
        }
        let gate = self.gate(&GateRequest {
            kind: GateKind::SubmitGate,
            inputs: vec![portfolio_id.to_string()],
        });
        if let GateVerdict::Block { reason } = &gate.verdict {
            return Err(LabError::GateBlocked {
                reason: reason.clone(),
            });
        }
        let Some(dr) = self.data_range else {
            return Err(LabError::Internal(
                "data_range not configured (set_data_range before refresh)".into(),
            ));
        };
        if window.start() < dr.start() || window.end() > dr.end() {
            return Err(LabError::Internal(
                "refresh window outside data_range (lab I-21)".into(),
            ));
        }
        let pool = self.data_pool.as_ref().ok_or_else(|| {
            LabError::Internal("data pool not bound (bind_data_pool before refresh)".into())
        })?;
        let capital = self.capital.ok_or_else(|| {
            LabError::Internal("capital not configured (set_capital before refresh)".into())
        })?;
        // Load the Portfolio record -> Book artifact (with weights).
        let pf_bytes = self
            .checkpoint_store()
            .load(&Checkpoint::new(format!("lab.portfolio.{portfolio_id}")))
            .map_err(|_| LabError::TaskNotFound)?;
        let pf: crate::records::PortfolioRecord = serde_json::from_slice(&pf_bytes)
            .map_err(|e| LabError::Internal(format!("portfolio record invalid: {e}")))?;
        let book_bytes = self
            .checkpoint_store()
            .load(&Checkpoint::new(format!(
                "lab.book.{}",
                pf.book_fingerprint
            )))
            .map_err(|_| LabError::TaskNotFound)?;
        let book: serde_json::Value = serde_json::from_slice(&book_bytes)
            .map_err(|e| LabError::Internal(format!("book artifact invalid: {e}")))?;
        let assets: Vec<u64> = book["assets"]
            .as_array()
            .map(|a| a.iter().filter_map(|v| v.as_u64()).collect())
            .ok_or_else(|| LabError::Internal("book assets missing".into()))?;
        let weights: Vec<Vec<f64>> = serde_json::from_value(book["weights"].clone())
            .map_err(|e| LabError::Internal(format!("book weights invalid: {e}")))?;
        let rebalance_dates: Vec<u64> = book["rebalance_dates"]
            .as_array()
            .map(|a| a.iter().filter_map(|v| v.as_u64()).collect())
            .ok_or_else(|| LabError::Internal("book rebalance_dates missing".into()))?;
        if assets.is_empty() || weights.is_empty() || rebalance_dates.is_empty() {
            return Err(LabError::Internal(
                "book must carry assets/weights/rebalance_dates".into(),
            ));
        }
        let instruments: Vec<InstrumentId> = assets.iter().map(|a| InstrumentId::new(*a)).collect();
        // cr-055: refresh is the production decision plane — the bound pool
        // is scope-bound and its supply is watermark-filtered at ingestion
        // (`ingest_replay_to_pool` / harness insert), so the query carries
        // ProdCtx (no research boundary; pointwise equivalent to the
        // pre-cr-055 behavior).
        let price_view = pool
            .prices(
                &alfars_core::time::VisibilityCtx::Prod(alfars_core::time::ProdCtx),
                &instruments,
                window,
            )
            .map_err(|e| LabError::Internal(format!("reference price unavailable: {e:?}")))?;
        let row = &weights[0];
        let at_micros = u64::from(window.start().days()) * 86_400_000_000;
        let prices = price_view
            .prices
            .get(..instruments.len())
            .ok_or_else(|| LabError::Internal("missing reference price column".into()))?;
        let row_weights: Vec<f64> = (0..instruments.len())
            .map(|j| row.get(j).copied().unwrap_or(0.0))
            .collect();
        let planned_targets = alfars_portfolio::weights_to_target_positions(
            &instruments,
            &row_weights,
            prices,
            capital,
            Timestamp::from_micros(at_micros),
            alfars_portfolio::PositionSemantics {
                kind: alfars_portfolio::SemanticsKind::Amount,
                price_timing: alfars_portfolio::PriceTiming::Latest,
            },
        )
        .map_err(|e| LabError::Internal(format!("refresh target planning failed: {e}")))?;
        let targets: Vec<crate::records::StoredTarget> = planned_targets
            .into_iter()
            .map(|t| crate::records::StoredTarget {
                instrument: t.instrument().as_u64(),
                quantity: t.quantity(),
                at: t.at.0,
                value: t.value,
            })
            .collect();
        let plan_id = PlanId(format!("plan-{}", self.next_plan));
        self.next_plan += 1;
        let stored = crate::records::StoredPlanJson {
            plan_id: plan_id.as_str().to_string(),
            format_version: "v1".into(),
            source: Default::default(),
            data_version: price_view.data_version.fingerprint,
            targets,
            at: at_micros,
        };
        let json = serde_json::to_vec(&stored)
            .map_err(|e| LabError::Internal(format!("plan serialize failed: {e}")))?;
        self.checkpoint_store()
            .save(
                &Checkpoint::new(format!("lab.plan.{}", plan_id.as_str())),
                &json,
            )
            .map_err(|e| LabError::Internal(format!("plan persist failed: {e}")))?;
        self.append_ritual(
            &format!("refresh:ok:{}:{}", portfolio_id, plan_id.as_str()),
            &AuditEventKind::ParamChange,
        )?;
        Ok(plan_id)
    }

    /// Execution plane: load the persisted plan -> PaperSession (bars are
    /// injected by the caller via inject_bars).
    pub fn paper_session(
        &mut self,
        plan_id: &str,
        window: DateRange,
    ) -> Result<PaperSession, LabError> {
        self.ensure_open()?;
        self.ensure_role("trade")?;
        let capital = self.capital.ok_or_else(|| {
            LabError::Internal("capital not configured (set_capital before paper_session)".into())
        })?;
        let bytes = self
            .checkpoint_store()
            .load(&Checkpoint::new(format!("lab.plan.{plan_id}")))
            .map_err(|_| LabError::TaskNotFound)?;
        let plan: crate::records::StoredPlanJson = serde_json::from_slice(&bytes)
            .map_err(|e| LabError::Internal(format!("plan artifact invalid: {e}")))?;
        plan.validate_source_version()
            .map_err(|reason| LabError::Internal(format!("plan artifact invalid: {reason}")))?;
        let session_id = ExecSessionId(self.next_session);
        self.next_session += 1;
        Ok(PaperSession::new(
            session_id,
            PlanId(plan_id.to_string()),
            plan,
            window,
            capital,
            alfars_audit::AuditSinkHandle::from_engine(&self.audit),
        ))
    }

    /// cr-046 I-32/I-37/I-41: research-side publish (decision/research planes
    /// have no role constraint) — package validation (content fingerprint /
    /// zero references / closure / evidence) -> staging namespace (monotonic
    /// versions + superseded trail) -> ExchangeAuditEntry(Publish).
    pub fn publish(&mut self, pkg: ResearchPackage) -> Result<String, LabError> {
        self.ensure_open()?;
        self.ensure_role("refresh")?;
        package::validate_package(&pkg)?;
        let warehouse =
            self.factor_warehouse
                .as_ref()
                .ok_or_else(|| LabError::DependencyFailed {
                    task: "FactorWarehouse".to_string(),
                    reason: "local factor package publication requires a warehouse".to_string(),
                })?;
        for packaged in &pkg.factor_releases {
            let expected = factor_warehouse::packaged_admission_evidence(
                warehouse,
                &self.registry,
                &packaged.input,
            )?;
            if expected != packaged.source_admission {
                return Err(LabError::Internal(
                    "package source admission differs from the current local Registered + Valid owner"
                        .to_string(),
                ));
            }
        }
        self.publish_validated_package(pkg)
    }

    #[cfg(test)]
    pub fn publish_package_exchange_test(
        &mut self,
        pkg: ResearchPackage,
    ) -> Result<String, LabError> {
        self.ensure_role("refresh")?;
        package::validate_package(&pkg)?;
        self.publish_validated_package(pkg)
    }

    fn publish_validated_package(&mut self, pkg: ResearchPackage) -> Result<String, LabError> {
        const EXCHANGE_STAGING_PREFIX: &str = "lab.exchange.staging.";
        let persistence = self
            .memory_persistence("package exchange publication")?
            .clone();
        let versions = self
            .staging_versions
            .entry(pkg.package_id.clone())
            .or_default();
        if let Some(last) = versions.last()
            && pkg.version.as_str() <= last.as_str()
        {
            return Err(LabError::Internal(
                "staging version not monotonic (I-32)".into(),
            ));
        }
        if pkg.version.as_str() <= "0" {
            return Err(LabError::Internal(
                "staging write failed: checkpoint key is invalid".into(),
            ));
        }
        versions.push(pkg.version.clone());
        let json = serde_json::to_vec(&pkg)
            .map_err(|e| LabError::Internal(format!("package serialize: {e}")))?;
        CheckpointStore::new(&persistence)
            .save(
                &Checkpoint::new(format!(
                    "{EXCHANGE_STAGING_PREFIX}{}.{}",
                    pkg.package_id, pkg.version
                )),
                &json,
            )
            .map_err(|e| LabError::Internal(format!("staging write failed: {e}")))?;
        ExchangeAuditEntry {
            kind: ExchangeKind::Publish,
            artifact_ref: format!("{}.{}", pkg.package_id, pkg.version),
            writer_role: self.writer_role(),
            actor: None,
            evidence: None,
            at: self.now().0,
        }
        .record(&persistence, &pkg.package_id)
        .map_err(|e| LabError::Internal(format!("exchange audit failed: {e}")))?;
        Ok(pkg.package_id)
    }

    /// cr-046 I-33: manual approval (R2) — evidence JSON four fields +
    /// approver/at consistency check; rejection without evidence takes effect
    /// and leaves a trail.
    pub fn approve(
        &mut self,
        package_id: &str,
        version: &str,
        actor: &str,
        evidence: &str,
    ) -> Result<(), LabError> {
        self.ensure_open()?;
        self.ensure_role("refresh")?;
        let persistence = self.memory_persistence("package approval")?.clone();
        let entry = ExchangeAuditEntry {
            kind: ExchangeKind::Approval,
            artifact_ref: format!("{package_id}.{version}"),
            writer_role: self.writer_role(),
            actor: Some(actor.to_string()),
            evidence: Some(evidence.to_string()),
            at: self.now().0,
        };
        if !entry.approval_evidence_ok() {
            // Rejections also leave a trail (I-33).
            let _ = entry.record(&persistence, package_id);
            return Err(LabError::Internal(
                "approval evidence missing/invalid (I-33)".into(),
            ));
        }
        entry
            .record(&persistence, package_id)
            .map_err(|e| LabError::Internal(format!("exchange audit failed: {e}")))?;
        self.approved
            .entry(package_id.to_string())
            .or_default()
            .push(version.to_string());
        Ok(())
    }

    /// cr-046 I-32/I-38: production deploy (decision plane role=refresh) —
    /// approved staging version -> package validation + reference-data version
    /// comparison -> production namespace + Pull audit. B4
    /// `deploy(ReleasePlan)` is retained (release ceremony); this method
    /// carries the package-exchange semantics.
    pub fn deploy_package(
        &mut self,
        package_id: &str,
        version: &str,
    ) -> Result<DeploymentRecord, LabError> {
        self.ensure_open()?;
        self.ensure_role("refresh")?;
        const EXCHANGE_STAGING_PREFIX: &str = "lab.exchange.staging.";
        const EXCHANGE_PRODUCTION_PREFIX: &str = "lab.exchange.production.";
        let persistence = self.memory_persistence("production deployment")?.clone();
        // I-32 idempotency: already deployed (release_id, version) -> return
        // the existing record, zero repeated actions.
        if CheckpointStore::new(&persistence)
            .load(&Checkpoint::new(format!(
                "{EXCHANGE_PRODUCTION_PREFIX}{package_id}.{version}"
            )))
            .is_ok()
        {
            return self.load_release(package_id).or_else(|_| {
                Ok(DeploymentRecord {
                    release_id: package_id.to_string(),
                    version: version.to_string(),
                    config_version: "v1".into(),
                    env_diff: None,
                    at: self.now(),
                    audit_id: ArchiveId(0),
                })
            });
        }
        let approved = self.approved.get(package_id).cloned().unwrap_or_default();
        if !approved.iter().any(|v| v == version) {
            return Err(LabError::Internal(format!(
                "package {package_id}.{version} not approved (I-33)"
            )));
        }
        // The production side first fetches over HTTP + import_package to a
        // local copy (lab.package.imported.<id>), then deploys: fall back to
        // the imported copy when staging is unreadable (cr-047 e2e transfer
        // chain).
        let payload = CheckpointStore::new(&persistence)
            .load(&Checkpoint::new(format!(
                "{EXCHANGE_STAGING_PREFIX}{package_id}.{version}"
            )))
            .or_else(|_| {
                self.checkpoint_store().load(&Checkpoint::new(format!(
                    "lab.package.imported.{package_id}"
                )))
            })
            .map_err(|_| LabError::TaskNotFound)?;
        let pkg: ResearchPackage = serde_json::from_slice(&payload)
            .map_err(|e| LabError::Internal(format!("staging package invalid: {e}")))?;
        package::validate_package(&pkg)?;
        if let Some(pool) = &self.data_pool
            && pool.version().fingerprint != pkg.reference_data_version
        {
            return Err(LabError::Internal(format!(
                "production data version {} != package reference {} (deploy rejected, I-38)",
                pool.version().fingerprint,
                pkg.reference_data_version
            )));
        }
        CheckpointStore::new(&persistence)
            .save(
                &Checkpoint::new(format!(
                    "{EXCHANGE_PRODUCTION_PREFIX}{package_id}.{version}"
                )),
                &payload,
            )
            .map_err(|e| LabError::Internal(format!("production write failed: {e}")))?;
        ExchangeAuditEntry {
            kind: ExchangeKind::Pull,
            artifact_ref: format!("{package_id}.{version}"),
            writer_role: self.writer_role(),
            actor: None,
            evidence: None,
            at: self.now().0,
        }
        .record(&persistence, package_id)
        .map_err(|e| LabError::Internal(format!("exchange audit failed: {e}")))?;
        let record = DeploymentRecord {
            release_id: package_id.to_string(),
            version: version.to_string(),
            config_version: pkg.metadata.format_version.clone(),
            env_diff: None,
            at: self.now(),
            audit_id: ArchiveId(0),
        };
        self.last_deployed = Some((
            package_id.to_string(),
            version.to_string(),
            pkg.reference_data_version.clone(),
        ));
        self.store_release(package_id, &record)?;
        Ok(record)
    }

    /// cr-046 I-35/I-37/I-41: package import (production receiver) — validate
    /// -> B23 idempotent registration (six evidence items re-verified via
    /// register) -> dependency-closure/evidence gate passes -> package_id.
    /// Factor-value alignment (cross-machine bit-exact) is covered by the
    /// cr-047 e2e (same package/version, both instances refresh identically).
    pub fn import_package(&mut self, pkg: ResearchPackage) -> Result<String, LabError> {
        self.ensure_open()?;
        self.ensure_role("refresh")?;
        package::validate_package(&pkg)?;
        for packaged in &pkg.factor_releases {
            self.registry
                .reserve_stable_checked(packaged.input.clone())
                .map_err(|error| {
                    LabError::Internal(format!(
                        "package factor '{}' reservation rejected: {error:?}",
                        packaged.input.release().id.as_str()
                    ))
                })?;
        }
        // Release path: register the package (staging is published by the
        // research side; the import side records the package metadata key) +
        // persist the in-package portfolio (production refresh consumption
        // channel, single-book identity, cr-047).
        let json = serde_json::to_vec(&pkg)
            .map_err(|e| LabError::Internal(format!("package serialize: {e}")))?;
        self.checkpoint_store()
            .save(
                &Checkpoint::new(format!("lab.package.imported.{}", pkg.package_id)),
                &json,
            )
            .map_err(|e| LabError::Internal(format!("package import persist: {e}")))?;
        let pf_json = serde_json::to_vec(&pkg.portfolio)
            .map_err(|e| LabError::Internal(format!("portfolio serialize: {e}")))?;
        self.checkpoint_store()
            .save(
                &Checkpoint::new(format!("lab.portfolio.{}", pkg.portfolio.book_fingerprint)),
                &pf_json,
            )
            .map_err(|e| LabError::Internal(format!("portfolio persist: {e}")))?;
        Ok(pkg.package_id)
    }

    pub fn telemetry(&self, at: Timestamp) -> Vec<TelemetryEvent> {
        self.telemetry
            .iter()
            .filter(|e| e.at <= at)
            .cloned()
            .collect()
    }

    pub fn watchdog(&self) -> WatchdogReport {
        let at = self.clock.now();
        let persistence_ok = self
            .memory_persistence("watchdog persistence probe")
            .is_ok_and(|persistence| {
                matches!(
                    CheckpointStore::new(persistence).load(&Checkpoint::new("lab.watchdog.probe")),
                    Ok(_) | Err(PersistenceError::NotFound)
                )
            });
        let clock_ok = at.0 > 0;
        let checks = ops::watchdog_checks(
            persistence_ok,
            "event log readable".into(),
            clock_ok,
            "clock at non-zero epoch".into(),
        );
        WatchdogReport {
            self_ok: persistence_ok && clock_ok,
            checks,
            at,
        }
    }

    pub fn incident(&mut self, protocol: &IncidentProtocol) -> Result<ArchiveId, LabError> {
        self.ensure_open()?;
        let at = self.now();
        self.append_and_archive(
            &format!(
                "incident:{}:{:?}",
                protocol.protocol_id, protocol.disposition
            ),
            &AuditEventKind::IncidentReview,
            at,
        )
    }

    /// cr-055: epoch adjudication (operator role, not a researcher
    /// workstation parameter) — the first call yields a generation=0
    /// ResearchCtx; re-setting is not forbidden (the ruling belongs to the
    /// process) but bumps generation, appends an audit event (append-only),
    /// and stains prior research artifacts (T3). The (cutoff, generation)
    /// pair persists under `lab.epoch` and reloads at construction — epoch
    /// continuity across restarts. Corrupt epoch metadata fails closed:
    /// explicit Err, no silent reset.
    pub fn set_cutoff(&mut self, dt: Timestamp) -> Result<ResearchCtx, LabError> {
        self.ensure_open()?;
        if let Some(e) = &self.epoch_load_error {
            return Err(LabError::Internal(format!(
                "research epoch metadata corrupt: {e}"
            )));
        }
        // cr-061: same-value re-set is IDEMPOTENT — no generation bump, no
        // epoch rewrite (a notebook cell re-run must not stain the epoch;
        // the idempotent re-entry still leaves an audit trace).
        if self.cutoff == Some(dt) {
            self.append_ritual(
                &format!("set_cutoff_same:{}:gen{}", dt.0, self.generation),
                &AuditEventKind::ParamChange,
            )?;
            return Ok(self.research_ctx().expect("cutoff just checked as present"));
        }
        // cr-061 epoch mutual validation (the set_cutoff direction): the
        // new boundary day must still cover the persisted data_range start
        // — moving the cutoff past the window start would disjoint the
        // research window from the data window (same silent-starvation
        // failure as the set_data_range direction; the range must be reset
        // first). The end stays unconstrained (PP/P tail legitimacy).
        if let Some(range) = self.data_range {
            let cutoff_day = dt
                .date_in(alfars_core::time::MarketTz::Utc)
                .map_err(|e| LabError::Internal(format!("invalid cutoff timestamp: {e}")))?;
            if cutoff_day < range.start() {
                return Err(LabError::Internal(format!(
                    "cutoff day {} lies before the persisted data_range start {} \
                     (epoch mutual validation, cr-061): reset the data_range first",
                    cutoff_day.0,
                    range.start().0
                )));
            }
        }
        if self.cutoff.is_some() {
            self.generation = self.generation.saturating_add(1);
        }
        self.cutoff = Some(dt);
        self.clear_session_caches();
        self.persist_epoch()?;
        self.append_ritual(
            &format!("set_cutoff:{}:gen{}", dt.0, self.generation),
            &AuditEventKind::ParamChange,
        )?;
        Ok(ResearchCtx::new(ResearchCutoff::at(dt), self.generation))
    }

    /// cr-055: data_range is epoch metadata likewise — persisted together
    /// with (cutoff, generation) under `lab.epoch`; corrupt epoch metadata
    /// fails closed (explicit Err, no silent reset).
    pub fn set_data_range(&mut self, range: DateRange) -> Result<(), LabError> {
        self.ensure_open()?;
        if let Some(e) = &self.epoch_load_error {
            return Err(LabError::Internal(format!(
                "research epoch metadata corrupt: {e}"
            )));
        }
        // cr-061 epoch mutual validation: the data window must not START
        // after the epoch boundary day — a window disjoint from the
        // research period would silently starve every research verb (the
        // ctx filter produces empty results, not an error). The END is
        // unconstrained: the PP/P tail beyond the cutoff legitimately
        // lives in the same window (paper lane reserve; the boundary is
        // enforced per query by the visibility ctx, not by this window).
        if let Some(cutoff) = self.cutoff {
            let cutoff_day = cutoff
                .date_in(alfars_core::time::MarketTz::Utc)
                .map_err(|e| LabError::Internal(format!("invalid cutoff timestamp: {e}")))?;
            if cutoff_day < range.start() {
                return Err(LabError::Internal(format!(
                    "data_range starts {} after the epoch boundary day {} \
                     (epoch mutual validation, cr-061): the research window would \
                     be disjoint from the data window — set the cutoff to cover \
                     the range start, or move the range",
                    range.start().0,
                    cutoff_day.0
                )));
            }
        }
        if self.data_range != Some(range) {
            self.clear_session_caches();
        }
        self.data_range = Some(range);
        self.persist_epoch()?;
        self.append_ritual(
            &format!(
                "set_data_range:{}:{}",
                range.start().days(),
                range.end().days()
            ),
            &AuditEventKind::ParamChange,
        )
    }

    /// cr-058 v6: query-time universe (set_universe) — symbol/code/asset_class
    /// filter vocabulary; parse failure = explicit Err; the symbol set
    /// syncs into the lab-held data env (pruning applies at pool-ref
    /// consumption). `None` clears the universe. Labs without a
    /// config-assembled data env still validate the filter syntax
    /// (fail-closed on parse), with an empty symbol supply.
    pub fn set_universe(&mut self, filter: Option<String>) -> Result<(), LabError> {
        self.ensure_open()?;
        self.universe = filter.clone();
        match self.data_env.as_mut() {
            Some(env) => env.set_universe(filter.clone())?,
            None => {
                if let Some(f) = filter.clone() {
                    scheduler::parse_universe_filter(&f, &[])?;
                }
            }
        }
        self.append_ritual(
            &format!("set_universe:{:?}", filter),
            &AuditEventKind::ParamChange,
        )
    }

    /// cr-058 v6: read back the declared universe filter.
    pub fn universe(&self) -> Option<String> {
        self.universe.clone()
    }

    /// cr-061: epoch observation face — (cutoff, generation) or None before
    /// the first adjudication. Read-only; re-adjudication goes through
    /// `set_cutoff`.
    pub fn epoch_snapshot(&self) -> Option<(Timestamp, u32)> {
        self.cutoff.map(|dt| (dt, self.generation))
    }

    /// Inclusive panel `as_of` timestamp corresponding to the current research
    /// cutoff (`research_panel_query`), or `None` if no cutoff is set.
    pub fn research_as_of(&self) -> Result<Option<Timestamp>, LabError> {
        self.research_ctx()
            .map(scheduler::research_panel_query)
            .transpose()
            .map(|opt| opt.map(|(as_of, _)| as_of))
    }

    fn configured_universe_lake(&self) -> Result<UniverseLake, LabError> {
        let as_of = self
            .research_ctx()
            .map(scheduler::research_panel_query)
            .transpose()?
            .map(|(as_of, _)| as_of);
        match &self.data_env {
            Some(env) => env.env.universe_lake_as_of(as_of).map_err(|error| {
                LabError::Internal(format!("configured universe lake: {error:?}"))
            }),
            None => UniverseLake::from_config_root().map_err(Self::universe_err),
        }
    }

    #[doc(hidden)]
    pub fn universe_err(e: UniverseError) -> LabError {
        LabError::Universe {
            detail: e.to_string(),
        }
    }

    #[doc(hidden)]
    pub fn load_universes(
        &self,
    ) -> Result<std::collections::BTreeMap<String, UniverseDefinition>, LabError> {
        match self
            .checkpoint_store()
            .load(&Checkpoint::new(UNIVERSES_KEY))
        {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .map_err(|e| LabError::Internal(format!("universe definitions corrupt: {e}"))),
            Err(PersistenceError::NotFound) => Ok(Default::default()),
            Err(e) => Err(LabError::Internal(format!(
                "universe definitions unreadable: {e}"
            ))),
        }
    }

    fn save_universes(
        &self,
        defs: &std::collections::BTreeMap<String, UniverseDefinition>,
    ) -> Result<(), LabError> {
        let json = serde_json::to_vec(defs)
            .map_err(|e| LabError::Internal(format!("universe definitions serialize: {e}")))?;
        self.checkpoint_store()
            .save(&Checkpoint::new(UNIVERSES_KEY), &json)
            .map_err(|e| LabError::Internal(format!("universe definitions persist: {e}")))
    }

    /// cr-061: define a named PIT universe (README §1 · E0 A3). The
    /// definition resolves over the real Tushare lake, snapshots the total
    /// symbol axis fingerprint and per-ingredient provenance, persists
    /// under `lab.universes` and audits. Closed vocabulary: unknown
    /// excludes are explicit Errs; `liquidity` is NOT implemented in this
    /// batch (deferred to the expr consumption wiring — an explicit Err,
    /// never accepted-and-ignored). Idempotent re-define with an identical
    /// definition; a same-name/different-definition redefine is an explicit
    /// Err (definitions are named anchors).
    pub fn universe_define(
        &mut self,
        name: &str,
        base_alias: &str,
        excludes: Vec<String>,
        liquidity: Option<String>,
    ) -> Result<UniverseDefinition, LabError> {
        self.ensure_open()?;
        if let Some(lq) = liquidity {
            // DEBT-079: liquidity filtering is a time-series cross-section
            // computation (expr consumption side), due before a production
            // liquidity-filter consumer — explicit Err, never silently ignored.
            return Err(LabError::Universe {
                detail: format!(
                    "liquidity filters are not implemented (DEBT-079: deferred to a \
                     production liquidity-filter batch — amount_20d is a time-series \
                     cross-section computation, not a membership table): {lq:?}"
                ),
            });
        }
        if name.trim().is_empty() {
            return Err(LabError::Universe {
                detail: "universe name must be non-empty".into(),
            });
        }
        for e in &excludes {
            if !alfars_data::legacy::research::universe::exclude_is_valid(e) {
                return Err(LabError::Universe {
                    detail: format!(
                        "unknown exclude {e:?}: closed vocabulary [\"st\", \"suspended\", \
                         \"bse\", \"listed_lt:<N>y\" (cr-065), \"prev_close_lt:<P>\" (cr-204)] \
                         (extension is a CR action)"
                    ),
                });
            }
        }
        let lake = self.configured_universe_lake()?;
        let base = lake.resolve_base(base_alias).map_err(Self::universe_err)?;
        let axis_fingerprint = lake.axis_fingerprint().map_err(Self::universe_err)?;
        let ingredients = lake
            .ingredient_fingerprints(&base)
            .map_err(Self::universe_err)?;
        let def = UniverseDefinition {
            name: name.to_string(),
            base_alias: base_alias.to_string(),
            base,
            excludes,
            axis_fingerprint,
            ingredients,
        };
        let _ = lake.resolve_selection(&def).map_err(Self::universe_err)?;
        let mut defs = self.load_universes()?;
        match defs.get(name) {
            Some(existing) if *existing == def => { /* idempotent re-define */ }
            Some(existing) => {
                return Err(LabError::Universe {
                    detail: format!(
                        "universe {name:?} already defined differently (base {}, \
                         excludes {:?}, axis {}); definitions are named anchors — \
                         use a new name or extend via CR",
                        existing.base, existing.excludes, existing.axis_fingerprint
                    ),
                });
            }
            None => {
                defs.insert(name.to_string(), def.clone());
                self.save_universes(&defs)?;
                self.participation_cache = None;
            }
        }
        self.append_ritual(
            &format!("universe_define:{name}:{}", def.base),
            &AuditEventKind::ParamChange,
        )?;
        Ok(def)
    }

    /// cr-061: PIT membership of a named universe at `day` — pure query
    /// over the current lake, guarded by the research epoch (the day must
    /// be admitted by the cutoff; zero manual time points). Beyond-cutoff
    /// days are explicit `Lookahead` Errs, never clamped; non-trading days
    /// and coverage gaps are explicit Errs from the organ.
    pub fn universe_members(&self, name: &str, day: Date) -> Result<Vec<String>, LabError> {
        self.ensure_open()?;
        let defs = self.load_universes()?;
        let def = defs.get(name).ok_or_else(|| LabError::Universe {
            detail: format!(
                "universe {name:?} not defined (known: {:?})",
                defs.keys().collect::<Vec<_>>()
            ),
        })?;
        let ctx = self.research_ctx().ok_or_else(|| LabError::Lookahead {
            detail: "set_cutoff required before universe membership queries".into(),
        })?;
        let td = TradingDate::from_days(day.0 as u64);
        if !ctx.cutoff().admits_research_date(td) {
            let cutoff = self
                .cutoff
                .map(|c| c.0.to_string())
                .unwrap_or_else(|| "?".into());
            return Err(LabError::Lookahead {
                detail: format!(
                    "membership day {} is beyond the research cutoff {cutoff} \
                     (fail-closed, no clamp)",
                    day.0
                ),
            });
        }
        let lake = self.configured_universe_lake()?;
        let selection = lake.resolve_selection(def).map_err(Self::universe_err)?;
        let lake = if selection.resolved_base() == "free_cap_top(4000)"
            && !selection.sorted_excludes().is_empty()
            && selection
                .sorted_excludes()
                .iter()
                .all(|e| e.starts_with("listed_lt:"))
        {
            lake.with_listing_cutoff(scheduler::research_panel_query(ctx)?.0, 512 * 1024 * 1024)
                .map_err(Self::universe_err)?
        } else {
            lake
        };
        lake.members(&def.base, &def.excludes, day)
            .map_err(Self::universe_err)
    }

    /// Define a dynamic per-(date, symbol) PIT universe mask backed by a panel
    /// field or Expr DSL predicate (e.g. `"u1_hard"`, `"u2_q85"`,
    /// `"and(u1_hard, gt(cb_amount, 0))"`). Works on Parquet, DataFrame, and
    /// Tushare labs without dropping rows or breaking rolling time-series windows.
    pub fn define_field_universe(&mut self, name: &str, mask_expr: &str) -> Result<(), LabError> {
        self.define_universe_spec(name, mask_expr, None)
    }

    /// Define a declarative cascading Rust `UniverseSpec` with an optional
    /// `parent` universe whose active cross-section scopes all `cs_*` operators
    /// inside `mask_expr` while keeping `ts_*` on full continuous history (AF-034).
    pub fn define_universe_spec(
        &mut self,
        name: &str,
        mask_expr: &str,
        parent: Option<&str>,
    ) -> Result<(), LabError> {
        self.ensure_open()?;
        let name_trimmed = name.trim();
        if name_trimmed.is_empty() {
            return Err(LabError::Universe {
                detail: "universe name must be non-empty".into(),
            });
        }
        if mask_expr.trim().is_empty() {
            return Err(LabError::Universe {
                detail: "universe mask expression must be non-empty".into(),
            });
        }
        let operators = alfars_expr::OperatorRegistry::platform();
        let checked = alfars_expr::parse_checked_program(mask_expr, &operators).map_err(|e| {
            LabError::Universe {
                detail: format!("invalid universe mask expression {mask_expr:?}: {e:?}"),
            }
        })?;
        if checked.referenced_fields().is_empty() {
            return Err(LabError::Universe {
                detail: format!(
                    "universe mask expression {mask_expr:?} must reference at least one panel field"
                ),
            });
        }
        let parent_clean = parent.map(str::trim).filter(|p| !p.is_empty());
        if let Some(p) = parent_clean {
            if p == name_trimmed {
                return Err(LabError::Universe {
                    detail: format!("universe {name_trimmed:?} cannot be its own parent"),
                });
            }
            if !self.field_universes.contains_key(p) {
                return Err(LabError::Universe {
                    detail: format!("parent universe {p:?} for {name_trimmed:?} is not registered"),
                });
            }
            let mut cursor = Some(p);
            let mut hops = 0usize;
            while let Some(cur) = cursor {
                if cur == name_trimmed {
                    return Err(LabError::Universe {
                        detail: format!(
                            "cyclic universe parent chain involving {name_trimmed:?} -> {p:?}"
                        ),
                    });
                }
                hops += 1;
                if hops > self.field_universes.len() + 1 {
                    return Err(LabError::Universe {
                        detail: format!("cyclic universe parent chain detected at {cur:?}"),
                    });
                }
                cursor = self
                    .field_universes
                    .get(cur)
                    .and_then(|d| d.parent.as_deref());
            }
        }
        self.field_universes.insert(
            name_trimmed.to_string(),
            DynamicUniverseDef {
                name: name_trimmed.to_string(),
                expr: mask_expr.to_string(),
                parent: parent_clean.map(str::to_string),
            },
        );
        Ok(())
    }

    /// Return the full `DynamicUniverseDef` for a dynamic universe if defined.
    pub fn field_universe_def(&self, name: &str) -> Option<&DynamicUniverseDef> {
        self.field_universes.get(name)
    }

    /// Return the root-to-child cascading chain `[root, ..., name]` for a
    /// registered dynamic universe, or `None` if `name` is not registered.
    pub fn field_universe_chain(&self, name: &str) -> Option<Vec<DynamicUniverseDef>> {
        let mut chain = Vec::new();
        let mut cursor = Some(name);
        let mut seen = std::collections::HashSet::new();
        while let Some(cur) = cursor {
            if !seen.insert(cur) {
                return None;
            }
            let def = self.field_universes.get(cur)?;
            chain.push(def.clone());
            cursor = def.parent.as_deref();
        }
        chain.reverse();
        Some(chain)
    }

    /// Query members of either a dynamic field-mask universe or a Tushare-lake
    /// PIT universe at `day` (cutoff-enforced).
    pub fn universe_members_dynamic(
        &mut self,
        name: &str,
        day: Date,
    ) -> Result<Vec<String>, LabError> {
        self.ensure_open()?;
        if self.field_universes.contains_key(name) {
            let ctx = self.research_ctx().ok_or_else(|| LabError::Lookahead {
                detail: "set_cutoff required before universe membership queries".into(),
            })?;
            let td = TradingDate::from_days(day.0 as u64);
            if !ctx.cutoff().admits_research_date(td) {
                return Err(LabError::Lookahead {
                    detail: format!(
                        "membership day {} is beyond the research cutoff (fail-closed, no clamp)",
                        day.0
                    ),
                });
            }
            let max_bytes = self.budget_max_bytes().unwrap_or(8_589_934_592);
            let max_threads = self.budget_max_threads();
            let raw = factor_matrix::eval_universe_mask_matrix(self, name, max_bytes, max_threads)?;
            let Some(row_idx) = raw
                .dates
                .iter()
                .position(|d| *d == alfars_core::time::TradingDate::from(day))
            else {
                return Ok(Vec::new());
            };
            let n_codes = raw.codes.len();
            let row_off = row_idx * n_codes;
            let mut out = Vec::new();
            for (c, code) in raw.codes.iter().enumerate() {
                let v = raw.values[row_off + c];
                if v.is_finite() && v != 0.0 {
                    out.push(code.clone());
                }
            }
            return Ok(out);
        }
        self.universe_members(name, day)
    }

    /// Approximate `(n_dates, n_instruments)` for current `data_range` & supply,
    /// used by `eval_many` to pick a memory-aware `max_union_fields` chunk size.
    pub fn estimated_panel_dims(&self) -> (usize, usize) {
        let Some(env) = self.data_env.as_ref() else {
            return (0, 0);
        };
        let n_dates = match (self.data_range, env.env.bound_calendar().ok()) {
            (Some(range), Some(cal)) => cal.semantics().trading_days_in(range).len(),
            _ => 0,
        };
        let n_instruments = env.env.symbols_ordered().len();
        (n_dates, n_instruments)
    }

    pub fn bound_calendar_lineage(&self) -> Option<alfars_data::PanelCalendarLineage> {
        self.data_env
            .as_ref()
            .and_then(|env| env.env.bound_calendar().ok())
            .map(|cal| cal.lineage().clone())
    }

    /// Attach an explicit full static exchange trading calendar (sorted epoch-days)
    /// for Expr DSL `cal_trading_days_between` injection (`AF-066`).
    pub fn set_static_calendar_days(&mut self, days: Option<std::sync::Arc<[i32]>>) {
        self.static_calendar_days = days;
    }

    /// Return the full static exchange trading calendar as sorted epoch-days
    /// (`Arc<[i32]>`) for Expr DSL `cal_trading_days_between` injection (`AF-066`).
    ///
    /// Strictly static exchange calendar metadata (zero future market data), so
    /// post-cutoff contract dates (such as bond maturity or call dates) resolve cleanly.
    pub fn full_trading_calendar_days(&self) -> Option<std::sync::Arc<[i32]>> {
        if let Some(ref days) = self.static_calendar_days
            && !days.is_empty()
        {
            return Some(std::sync::Arc::clone(days));
        }
        self.data_env
            .as_ref()
            .and_then(|env| env.env.bound_calendar().ok())
            .and_then(|cal| bound_calendar_epoch_days(&cal))
    }

    /// Configure the optional cross-session trial ledger (`AF-062`).
    ///
    /// Passing `TrialLedgerMode::Off` clears the ledger with zero disk I/O.
    pub fn set_trial_ledger(
        &mut self,
        config: trial_ledger::TrialLedgerConfig,
    ) -> Result<(), LabError> {
        self.ensure_open()?;
        if config.mode == trial_ledger::TrialLedgerMode::Off {
            self.trial_ledger = None;
            return Ok(());
        }
        let ledger = trial_ledger::TrialLedger::new(config)?;
        self.trial_ledger = Some(ledger);
        Ok(())
    }

    /// Disable and clear any configured trial ledger (returns to `Off`).
    pub fn clear_trial_ledger(&mut self) {
        self.trial_ledger = None;
    }

    /// Borrow the active trial ledger handle, if configured.
    pub fn trial_ledger(&self) -> Option<&trial_ledger::TrialLedger> {
        self.trial_ledger.as_ref()
    }

    /// Active trial ledger mode (`Off` when unset).
    pub fn trial_ledger_mode(&self) -> trial_ledger::TrialLedgerMode {
        self.trial_ledger
            .as_ref()
            .map_or(trial_ledger::TrialLedgerMode::Off, |l| l.mode())
    }

    /// Record a `Train` factor screening trial via the configured trial ledger.
    /// Returns `Ok(false)` with zero disk I/O when the ledger is `Off` / unset.
    pub fn record_factor_trial(
        &self,
        record: trial_ledger::FactorTrialRecord,
    ) -> Result<bool, LabError> {
        self.ensure_open()?;
        match self.trial_ledger.as_ref() {
            Some(ledger) => ledger.record_factor_trial(record),
            None => Ok(false),
        }
    }

    /// Query the `Train` factor ledger for `scope` with cumulative BH/BY q-values.
    pub fn query_factor_ledger(
        &self,
        scope: &trial_ledger::TrialScopeKey,
    ) -> Result<trial_ledger::FactorLedgerSummary, LabError> {
        self.ensure_open()?;
        if scope.split_role == trial_ledger::TrialSplitRole::Test {
            return Err(LabError::Lookahead {
                detail: "OOS firewall: query_factor_ledger forbids TrialSplitRole::Test".into(),
            });
        }
        match self.trial_ledger.as_ref() {
            Some(ledger) => ledger.query_factor_ledger(scope),
            None => Ok(trial_ledger::FactorLedgerSummary {
                m_cum: 0,
                entries: Vec::new(),
            }),
        }
    }

    /// Record a `Val` strategy trial via the configured trial ledger.
    /// Returns `Ok(false)` with zero disk I/O when the ledger is `Off` / unset.
    pub fn record_strategy_trial(
        &self,
        record: trial_ledger::StrategyTrialRecord,
    ) -> Result<bool, LabError> {
        self.ensure_open()?;
        match self.trial_ledger.as_ref() {
            Some(ledger) => ledger.record_strategy_trial(record),
            None => Ok(false),
        }
    }

    /// Query the `Val` strategy ledger for `scope` with `n_eff` and cumulative DSR.
    pub fn query_strategy_ledger(
        &self,
        scope: &trial_ledger::TrialScopeKey,
    ) -> Result<trial_ledger::StrategyLedgerSummary, LabError> {
        self.ensure_open()?;
        if scope.split_role == trial_ledger::TrialSplitRole::Test {
            return Err(LabError::Lookahead {
                detail: "OOS firewall: query_strategy_ledger forbids TrialSplitRole::Test".into(),
            });
        }
        match self.trial_ledger.as_ref() {
            Some(ledger) => ledger.query_strategy_ledger(scope),
            None => Ok(trial_ledger::StrategyLedgerSummary {
                n_strategies: 0,
                n_eff: 0.0,
                n_eff_corr: 0.0,
                n_eff_eigen: 0.0,
                sr_trials_std_ann: 0.0,
                corr_matrix: Vec::new(),
                entries: Vec::new(),
            }),
        }
    }

    /// Append an audit-only `Test` unseal event via the configured trial ledger.
    /// Returns `Ok(false)` with zero disk I/O when the ledger is `Off` / unset.
    pub fn record_test_unseal(
        &self,
        record: trial_ledger::TestUnsealRecord,
    ) -> Result<bool, LabError> {
        self.ensure_open()?;
        match self.trial_ledger.as_ref() {
            Some(ledger) => ledger.record_test_unseal(record),
            None => Ok(false),
        }
    }

    /// Query the append-only `Test` unseal counter for `asset_class`.
    pub fn query_test_unseals(
        &self,
        asset_class: &str,
    ) -> Result<trial_ledger::TestUnsealSummary, LabError> {
        self.ensure_open()?;
        match self.trial_ledger.as_ref() {
            Some(ledger) => ledger.query_test_unseals(asset_class),
            None => Ok(trial_ledger::TestUnsealSummary {
                n_test_unseals: 0,
                entries: Vec::new(),
            }),
        }
    }

    /// Bind a declarative, asset-agnostic `FactorWarehouse` on this `AlfarsLab` (`AF-107`).
    pub fn set_declarative_factor_warehouse(
        &mut self,
        config: declarative_warehouse::DeclarativeWarehouseConfig,
    ) -> Result<(), LabError> {
        self.ensure_open()?;
        let warehouse = declarative_warehouse::DeclarativeFactorWarehouse::new(config)?;
        self.declarative_factor_warehouse = Some(warehouse);
        Ok(())
    }

    /// Unbind any declarative `FactorWarehouse`.
    pub fn clear_declarative_factor_warehouse(&mut self) {
        self.declarative_factor_warehouse = None;
    }

    /// Borrow the active declarative `FactorWarehouse`, if configured.
    pub fn declarative_factor_warehouse(
        &self,
    ) -> Option<&declarative_warehouse::DeclarativeFactorWarehouse> {
        self.declarative_factor_warehouse.as_ref()
    }

    /// True if the legacy CR-074/W3 A-share `FactorWarehouse` store is bound.
    pub fn has_legacy_factor_warehouse(&self) -> bool {
        self.factor_warehouse.is_some()
    }

    /// Internal-only save/restore setter used by PIT truncation invariance checks.
    pub(crate) fn set_cutoff_raw_internal(&mut self, cutoff: Option<Timestamp>) {
        if self.cutoff != cutoff {
            self.cutoff = cutoff;
            self.clear_session_caches();
        }
    }

    /// Internal-only save/restore setter used by PIT truncation invariance checks.
    pub(crate) fn set_data_range_raw_internal(&mut self, data_range: Option<DateRange>) {
        if self.data_range != data_range {
            self.data_range = data_range;
            self.clear_session_caches();
        }
    }

    /// Resolve a 1-session-lagged `outside_participation` boolean mask (`dates × symbols`)
    /// from a defined PIT universe for explicit-weights backtesting (`lab.backtest`).
    ///
    /// Row `0` is marked outside participation (row `0` weights are exact zero under the
    /// 1-session execution lag guard). For `t >= 1`, cell `(t, i)` is `true` iff `symbols[i]`
    /// was NOT a PIT member of `name` on decision session `dates[t - 1]`, matching the
    /// causal `MissingReason::NotInUniverse` semantics of `Factor` / `StratPreview`.
    pub fn resolve_outside_participation(
        &mut self,
        name: &str,
        dates: &[TradingDate],
        symbols: &[String],
        cutoff: Timestamp,
    ) -> Result<Vec<bool>, LabError> {
        self.ensure_open()?;
        let defs = self.load_universes()?;
        let def = defs.get(name).ok_or_else(|| LabError::Universe {
            detail: format!(
                "universe {name:?} not defined (known: {:?})",
                defs.keys().collect::<Vec<_>>()
            ),
        })?;
        let n_dates = dates.len();
        let n_assets = symbols.len();
        if n_dates == 0 || n_assets == 0 {
            return Ok(Vec::new());
        }
        let cutoff_end_day =
            Date::from_days((cutoff.micros().saturating_sub(1) / 86_400_000_000) as u32);
        for d in dates {
            if *d > alfars_core::time::TradingDate::from(cutoff_end_day) {
                let d_str = Date::try_from(*d)
                    .ok()
                    .and_then(|c| chrono::NaiveDate::try_from(c).ok())
                    .map(|nd| nd.format("%Y-%m-%d").to_string())
                    .unwrap_or_else(|| format!("day-{}", d.days()));
                return Err(LabError::Lookahead {
                    detail: format!(
                        "backtest date {d_str} is beyond research cutoff (fail-closed, no clamp)",
                    ),
                });
            }
        }
        let lake = self.configured_universe_lake()?;
        let selection = lake.resolve_selection(def).map_err(Self::universe_err)?;
        let decision_days: Vec<Date> = dates[..n_dates - 1]
            .iter()
            .map(|d| {
                Date::try_from(*d)
                    .map_err(|e| LabError::Internal(format!("invalid backtest decision date: {e}")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let decision_strs: Vec<String> = decision_days
            .iter()
            .map(|d| {
                chrono::NaiveDate::try_from(*d)
                    .map(|nd| nd.format("%Y-%m-%d").to_string())
                    .map_err(|e| LabError::Internal(format!("invalid backtest decision date: {e}")))
            })
            .collect::<Result<Vec<_>, _>>()?;

        // Try reusing the session participation cache if it matches the exact universe
        // selection and cutoff and contains every required decision day.
        if let Some(cached) = self.participation_cache.as_ref().filter(|c| {
            c.universe_name == name
                && c.resolved_base == selection.resolved_base()
                && c.sorted_excludes == selection.sorted_excludes()
                && c.cutoff == Some(cutoff)
        }) && let (Some(c_days), Some(c_members)) = (
            cached.mask.get("days").and_then(|v| v.as_array()),
            cached.mask.get("members").and_then(|v| v.as_array()),
        ) && c_days.len() == c_members.len()
        {
            let day_to_row: HashMap<&str, usize> = c_days
                .iter()
                .enumerate()
                .filter_map(|(idx, v)| v.as_str().map(|s| (s, idx)))
                .collect();
            if decision_strs
                .iter()
                .all(|ds| day_to_row.contains_key(ds.as_str()))
            {
                let sym_to_axis: HashMap<&str, usize> = cached
                    .axis
                    .iter()
                    .enumerate()
                    .map(|(idx, s)| (s.as_str(), idx))
                    .collect();
                let col_map: Vec<Option<usize>> = symbols
                    .iter()
                    .map(|s| sym_to_axis.get(s.as_str()).copied())
                    .collect();
                let mut out = vec![true; n_dates * n_assets];
                for (t_dec, ds) in decision_strs.iter().enumerate() {
                    let c_row = day_to_row[ds.as_str()];
                    let bits = c_members[c_row].as_str().unwrap_or("").as_bytes();
                    let out_off = (t_dec + 1) * n_assets;
                    for (i, &axis_idx) in col_map.iter().enumerate() {
                        if let Some(a_idx) = axis_idx
                            && bits.get(a_idx).copied() == Some(b'1')
                        {
                            out[out_off + i] = false;
                        }
                    }
                }
                return Ok(out);
            }
        }

        let mask_rows = lake
            .participation_bounded(
                selection.resolved_base(),
                selection.sorted_excludes(),
                &decision_days,
                self.budget_max_threads,
            )
            .map_err(Self::universe_err)?;
        let mut out = vec![true; n_dates * n_assets];
        for (t_dec, (_, members)) in mask_rows.iter().enumerate() {
            let out_off = (t_dec + 1) * n_assets;
            for (i, sym) in symbols.iter().enumerate() {
                if members.contains(sym) {
                    out[out_off + i] = false;
                }
            }
        }

        // Populate session participation cache when empty (or matching a narrower span)
        // so back-to-back `lab.backtest(..., universe=...)` calls hit RAM in 0ms.
        if !decision_days.is_empty() {
            let mut union = std::collections::BTreeSet::new();
            for (_, members) in &mask_rows {
                union.extend(members.iter().cloned());
            }
            let axis: Vec<String> = union.into_iter().collect();
            let member_bits: Vec<String> = mask_rows
                .iter()
                .map(|(_, members)| {
                    axis.iter()
                        .map(|s| if members.contains(s) { '1' } else { '0' })
                        .collect()
                })
                .collect();
            let fingerprint =
                alfars_data::legacy::research::universe::UniverseLake::participation_fingerprint(
                    selection.resolved_base(),
                    selection.sorted_excludes(),
                    &mask_rows,
                );
            let est_bytes = (axis.iter().map(|s| s.len() + 24).sum::<usize>()
                + member_bits.iter().map(|s| s.len() + 24).sum::<usize>()
                + decision_strs.iter().map(|s| s.len() + 24).sum::<usize>()
                + fingerprint.len()) as u64;
            let mask = serde_json::json!({
                "fingerprint": fingerprint,
                "days": decision_strs,
                "axis": axis,
                "members": member_bits,
            });
            let selection_json = serde_json::json!({
                "resolved_base": selection.resolved_base(),
                "sorted_excludes": selection.sorted_excludes(),
                "semantics": "published-membership-minus-named-excludes",
            });
            self.participation_cache = Some(CachedParticipationMask {
                universe_name: name.to_string(),
                resolved_base: selection.resolved_base().to_string(),
                sorted_excludes: selection.sorted_excludes().to_vec(),
                window_start: decision_days[0],
                window_end: *decision_days.last().expect("non-empty"),
                cutoff: Some(cutoff),
                mask,
                selection: selection_json,
                axis,
                bytes: est_bytes,
            });
        }
        Ok(out)
    }

    /// cr-055 (T3): pseudo-prod acceptance — the promotion-chain gate.
    /// Declared landing point: the census found no pre-existing formal
    /// acceptance tool (paper/package/diag/mine have none), so this verb IS
    /// the acceptance instrument. Mechanical rule: the evaluation window
    /// must be strictly out-of-sample — its first instant (day precision)
    /// must be strictly past the research cutoff (`<=` = reject, the sample
    /// boundary is enforced by construction). On pass the artifact binding
    /// (cutoff, generation, data_version, git hash) plus the evaluation
    /// window are persisted under `lab.pp_acceptance` for the P-lane entry
    /// to consume. Corrupt epoch metadata fails closed.
    pub fn accept_pseudo_prod(
        &mut self,
        eval_window: DateRange,
        data_version: &str,
    ) -> Result<(), LabError> {
        self.ensure_open()?;
        if let Some(e) = &self.epoch_load_error {
            return Err(LabError::Internal(format!(
                "research epoch metadata corrupt: {e}"
            )));
        }
        let Some(cutoff) = self.cutoff else {
            return Err(LabError::Internal(
                "pseudo-prod acceptance requires a research epoch (set_cutoff first)".into(),
            ));
        };
        let start_micros = eval_window.start().days() as u64 * 86_400_000_000;
        if start_micros <= cutoff.micros() {
            self.append_ritual(
                &format!(
                    "pp_accept:rejected:in-sample:{}:{}",
                    eval_window.start().days(),
                    eval_window.end().days()
                ),
                &AuditEventKind::ParamChange,
            )?;
            return Err(LabError::Internal(format!(
                "evaluation window must be strictly out-of-sample (start day {} <= cutoff {}; acceptance rejected)",
                eval_window.start().days(),
                cutoff.micros()
            )));
        }
        let rec = PpAcceptance {
            cutoff_micros: cutoff.micros(),
            generation: self.generation,
            data_version: data_version.to_string(),
            git_hash: alfars_core::provenance::git_hash().to_string(),
            eval_start_days: eval_window.start().days(),
            eval_end_days: eval_window.end().days(),
        };
        let json = serde_json::to_vec(&rec)
            .map_err(|e| LabError::Internal(format!("pp acceptance serialize failed: {e}")))?;
        self.checkpoint_store()
            .save(&Checkpoint::new(PP_ACCEPTANCE_KEY), &json)
            .map_err(|e| LabError::Internal(format!("pp acceptance persist failed: {e}")))?;
        self.append_ritual(
            &format!(
                "pp_accept:ok:{}:{}:gen{}",
                eval_window.start().days(),
                eval_window.end().days(),
                self.generation
            ),
            &AuditEventKind::ParamChange,
        )
    }

    fn load_pp_acceptance(&self) -> Result<Option<PpAcceptance>, LabError> {
        let bytes = match self
            .checkpoint_store()
            .load(&Checkpoint::new(PP_ACCEPTANCE_KEY))
        {
            Ok(bytes) => bytes,
            Err(PersistenceError::NotFound) => return Ok(None),
            Err(e) => {
                return Err(LabError::Internal(format!("pp acceptance unreadable: {e}")));
            }
        };
        serde_json::from_slice(&bytes)
            .map(Some)
            .map_err(|e| LabError::Internal(format!("pp acceptance corrupt: {e}")))
    }

    /// cr-055: P-lane entry — replay mode is the default and currently the
    /// only running form (no live-broker config required). T3 landed the
    /// P/PP mutual-exclusion check: the replay window must start strictly
    /// after the persisted PP evaluation window end (day precision —
    /// `start <= end` = overlap or exact adjacency = explicit Err;
    /// deployment results and acceptance data must not share a source). No
    /// PP acceptance record = Err (fail-closed, pinned: disjointness cannot
    /// be shown without an acceptance window, so the entry refuses rather
    /// than admitting an unsourced deployment). A stained acceptance (epoch
    /// re-adjudicated after acceptance — cutoff/generation mismatch with
    /// the current epoch) is likewise rejected. The future live mode swaps
    /// three injections (live Feed / broker API / wall clock), not the ctx
    /// — only the real broker adapter's construction point will be
    /// feature-gated (no live config = explicit Err); that adapter does not
    /// exist yet.
    pub fn enter_prod(&mut self, replay_window: DateRange) -> Result<ProdCtx, LabError> {
        self.ensure_open()?;
        let reject = |lab: &mut Self, reason: &str| -> Result<ProdCtx, LabError> {
            lab.append_ritual(
                &format!("enter_prod:rejected:{reason}"),
                &AuditEventKind::ParamChange,
            )?;
            Err(LabError::Internal(format!("enter_prod rejected: {reason}")))
        };
        let Some(pp) = self.load_pp_acceptance()? else {
            return reject(
                self,
                "no pseudo-prod acceptance record (fail-closed: deployment must not be unsourced)",
            );
        };
        let epoch_current = match self.cutoff {
            Some(c) => c.micros() == pp.cutoff_micros && self.generation == pp.generation,
            None => false,
        };
        if !epoch_current {
            return reject(
                self,
                "stained pseudo-prod acceptance (research epoch re-adjudicated after acceptance)",
            );
        }
        if replay_window.start().days() <= pp.eval_end_days {
            return reject(
                self,
                "replay window overlaps the pseudo-prod evaluation window (start <= PP eval end)",
            );
        }
        self.prod_window = Some(replay_window);
        self.append_ritual(
            &format!(
                "enter_prod:{}:{}",
                replay_window.start().days(),
                replay_window.end().days()
            ),
            &AuditEventKind::ParamChange,
        )?;
        Ok(ProdCtx)
    }

    /// cr-055 (T1): pseudo-prod lane entry — the single PseudoProdCtx
    /// construction point. Water starts at the replay window start and
    /// advances monotonically via `PseudoProdCtx::advance`. T1 builds the
    /// entry and the type only; paper/streaming assembly migrates with T2.
    // DEBT-063: `advance` has no production caller — the watermark stays
    // fixed for the whole session (paper lane effectively sees the full
    // day); T2 must advance it with the replay cursor.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn enter_pseudo_prod(&self, water_start: Timestamp) -> PseudoProdCtx {
        PseudoProdCtx::starting_at(water_start)
    }
}

#[cfg(test)]
mod lane4_tests {
    use super::*;
    use alfars_audit::{AuditQuery, SignerHandle};
    use alfars_core::ids::StorageHandle;
    use alfars_core::time::{Duration, FrozenClock};

    fn clock() -> Box<dyn Clock> {
        Box::new(FrozenClock::new(Timestamp::from_micros(1_000_000)))
    }

    fn store() -> PersistenceStore {
        PersistenceStore::new(StorageHandle(1), "lab-test".into())
    }

    fn new_lab() -> AlfarsLab {
        let clock = clock();
        let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle(1));
        AlfarsLab::new(clock, store(), audit)
    }

    fn report_spec(id: &str, start: &str, end: &str) -> TaskSpec {
        TaskSpec {
            id: TaskId::new(id),
            kind: TaskKind::ReportRun,
            inputs: vec![start.into(), end.into()],
            outputs: vec!["audit-report".into()],
            retry: RetryPolicy {
                error_class: ErrorClass::NonRetryable,
                max_attempts: 0,
                backoff: Duration::from_micros(0),
            },
            depends_on: vec![],
        }
    }

    fn graph() -> TaskGraph {
        TaskGraph {
            tasks: vec![report_spec("r1", "2024-01-01", "2024-01-31")],
            edges: vec![],
            version: "v1".into(),
            concurrency_rules: vec![],
        }
    }

    fn configured(mut lab: AlfarsLab) -> AlfarsLab {
        // cr-061: the cutoff day must cover the data_range start (mutual
        // validation) — 2024-01-01 equals the range start day, and the PP
        // acceptance windows used downstream (2024-01-02..) stay strictly
        // out-of-sample.
        lab.set_cutoff(
            alfars_core::time::Timestamp::from_civil_utc(2024, 1, 1, 0, 0, 0, 0).unwrap(),
        )
        .unwrap();
        lab.set_data_range(
            DateRange::new(
                alfars_core::time::Date::from_civil(2024, 1, 1).unwrap(),
                alfars_core::time::Date::from_civil(2024, 12, 31).unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
        lab
    }

    #[test]
    fn lab_results_returns_reports_by_exact_task_id() {
        fn reservation(
            seed: char,
            local_id: u64,
        ) -> alfars_expr::legacy::registry::FactorReservation {
            let value = seed.to_string().repeat(64);
            alfars_expr::legacy::registry::FactorReservation {
                candidate_id: alfars_contracts::domain_ids::expr::FactorCandidateId::parse(&value)
                    .unwrap(),
                definition_id: alfars_contracts::domain_ids::expr::FactorDefinitionId::parse(
                    &value,
                )
                .unwrap(),
                release_id: alfars_contracts::domain_ids::expr::FactorReleaseId::parse(&value)
                    .unwrap(),
                local_factor_id: alfars_contracts::domain_ids::expr::FactorId::new(local_id),
                existing_definition_alias: false,
            }
        }
        let lab = configured(new_lab());
        let graph_id = TaskId::new("exact-task-results");
        let nodes = [('a', 1_u64), ('b', 2_u64)]
            .into_iter()
            .map(|(seed, local_id)| super::scheduler::StoredNode {
                spec: TaskSpec {
                    id: TaskId::new(format!("factor-{seed}")),
                    kind: TaskKind::FactorReserve,
                    inputs: Vec::new(),
                    outputs: vec!["reservation".to_string()],
                    retry: RetryPolicy {
                        error_class: ErrorClass::NonRetryable,
                        max_attempts: 0,
                        backoff: Duration::from_micros(0),
                    },
                    depends_on: Vec::new(),
                },
                state: TaskState::Succeeded,
                started_at: 1,
                finished_at: Some(2),
                attempts: 1,
                artifacts: vec![format!(
                    "reservation:{}",
                    serde_json::to_string(&reservation(seed, local_id)).unwrap()
                )],
                audit_ids: Vec::new(),
                error: None,
            })
            .collect();
        let stored = StoredGraph {
            storage_schema: "lab-task-graph-v1".to_string(),
            version: "exact-task-results-v1".to_string(),
            nodes,
            edges: Vec::new(),
            submitted_at: 1,
        };
        lab.checkpoint_store()
            .save(
                &AlfarsLab::checkpoint_key(&graph_id),
                &serde_json::to_vec(&stored).unwrap(),
            )
            .unwrap();

        let reports = lab.results(&graph_id).unwrap();
        assert_eq!(
            reports
                .iter()
                .map(|(task_id, _)| task_id.as_str())
                .collect::<Vec<_>>(),
            ["factor-a", "factor-b"]
        );
        assert!(
            reports
                .iter()
                .all(|(_, report)| matches!(report, Report::Reservation(_)))
        );
        assert!(matches!(lab.result(&graph_id), Ok(Report::Reservation(_))));
    }

    #[test]
    fn lab_only_orchestrator() {
        // I-01: modules must not orchestrate each other. Mechanical guard:
        // no domain module may reference `crate` (only lib/bin/tests do).
        let banned = [
            "data",
            "expr",
            "strat",
            "opt",
            "portfolio",
            "executor",
            "mine",
            "diag",
            "risk",
            "audit",
            "persistence",
            "temporal",
        ];
        for module in banned {
            let dir = std::path::Path::new("src").join(module);
            if !dir.exists() {
                continue;
            }
            for entry in walk(&dir) {
                let content = std::fs::read_to_string(&entry).unwrap_or_default();
                assert!(
                    !content.contains("crate"),
                    "{} references crate (I-01 violation)",
                    entry.display()
                );
            }
        }
    }

    fn walk(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
        let mut out = Vec::new();
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    out.extend(walk(&p));
                } else if p.extension().map(|e| e == "rs").unwrap_or(false) {
                    out.push(p);
                }
            }
        }
        out
    }

    #[test]
    fn lab_gate_unbypassable() {
        // Default factory: no cutoff/range -> submit gate blocks, nothing runs.
        let mut lab = new_lab();
        let id = lab.submit(&graph());
        assert!(matches!(id, Err(LabError::GateBlocked { .. })));
        // No graph persisted, no run side effects.
        assert!(matches!(
            CheckpointStore::new(&store())
                .load(&AlfarsLab::checkpoint_key(&TaskId::new("graph-1"))),
            Err(_)
        ));
        assert!(lab.telemetry(Timestamp::from_micros(u64::MAX)).is_empty());

        // After configuration the same graph submits and succeeds.
        let mut lab = configured(new_lab());
        let id = lab.submit(&graph()).unwrap();
        let report = lab.rerun(&id).unwrap();
        assert_eq!(report.state, TaskState::Succeeded);
        assert_eq!(report.artifacts, vec!["audit-report:2024-01-01:2024-01-31"]);
    }

    #[test]
    fn lab_task_idempotent_rerun() {
        let mut lab = configured(new_lab());
        let id = lab.submit(&graph()).unwrap();
        let report = lab.rerun(&id).unwrap();
        assert_eq!(report.state, TaskState::Succeeded);
        let stored = lab.load_graph(&id).unwrap();
        let node = &stored.nodes[0];
        assert_eq!(node.state, TaskState::Succeeded);
        assert_eq!(node.attempts, 1);
        let finished_first = node.finished_at;
        let telemetry_before = lab.telemetry(Timestamp::from_micros(u64::MAX)).len();

        let report = lab.rerun(&id).unwrap();
        assert_eq!(report.state, TaskState::Succeeded);
        assert_eq!(report.artifacts, vec!["audit-report:2024-01-01:2024-01-31"]);
        let stored = lab.load_graph(&id).unwrap();
        assert_eq!(
            stored.nodes[0].attempts, 1,
            "succeeded node must not re-run"
        );
        assert_eq!(stored.nodes[0].finished_at, finished_first);
        let telemetry_after = lab.telemetry(Timestamp::from_micros(u64::MAX)).len();
        assert_eq!(
            telemetry_after,
            telemetry_before + 1,
            "only the rerun event is new"
        );
    }

    #[test]
    fn lab_mine_run_rejects_invalid_request_before_execution() {
        let mut lab = configured(new_lab());
        let graph = TaskGraph {
            tasks: vec![TaskSpec {
                id: TaskId::new("mine-1"),
                kind: TaskKind::MineRun,
                inputs: vec!["mine-config".into()],
                outputs: vec!["mine-output".into()],
                retry: RetryPolicy {
                    error_class: ErrorClass::NonRetryable,
                    max_attempts: 0,
                    backoff: Duration::from_micros(0),
                },
                depends_on: vec![],
            }],
            edges: vec![],
            version: "v1".into(),
            concurrency_rules: vec![],
        };
        let error = lab
            .submit(&graph)
            .expect_err("invalid Mine owner must fail closed");
        assert!(
            matches!(error, LabError::Internal(message) if message.contains("MineRun request invalid"))
        );
    }

    fn diag_spec(id: &str, fid: &str, factor: &[f64], ret: &[f64]) -> TaskSpec {
        TaskSpec {
            id: TaskId::new(id),
            kind: TaskKind::DiagRun,
            inputs: vec![
                fid.into(),
                serde_json::to_string(factor).unwrap(),
                serde_json::to_string(ret).unwrap(),
            ],
            outputs: vec!["factor-test-report".into()],
            retry: RetryPolicy {
                error_class: ErrorClass::NonRetryable,
                max_attempts: 0,
                backoff: Duration::from_micros(0),
            },
            depends_on: vec![],
        }
    }

    #[test]
    fn lab_diag_run_retired_flat_envelope_rejected() {
        // cr-068 (spec diag-surface §4, I-19): the flat-array DiagRun
        // envelope ([fid, factor values, return values]) is retired — it
        // produced a prefix-expansion pseudo IC. Submission now fails with
        // an explicit error naming the dependency-chain form; the retired
        // form is never silently accepted.
        let mut lab = configured(new_lab());
        let g = TaskGraph {
            tasks: vec![diag_spec("d1", "1", &[1.0, 2.0, 3.0], &[0.1, 0.2, 0.3])],
            edges: vec![],
            version: "v1".into(),
            concurrency_rules: vec![],
        };
        let id = lab.submit(&g).unwrap();
        let stored = lab.load_graph(&id).unwrap();
        assert_eq!(
            stored.nodes[0].state,
            TaskState::Failed,
            "the retired flat-array envelope must fail, never run"
        );
        let err = stored.nodes[0].error.clone().unwrap_or_default();
        assert!(err.contains("retired (cr-068"), "err: {err}");
        assert!(
            err.contains("strict FactorBacktestRun dependencies"),
            "err names the new form: {err}"
        );
    }

    #[test]
    fn lab_rituals_all_audited() {
        let mut lab = configured(new_lab());
        let range = DateRange::new(
            alfars_core::time::Date::from_civil(2024, 1, 1).unwrap(),
            alfars_core::time::Date::from_civil(2024, 12, 31).unwrap(),
        )
        .unwrap();
        let plan = ReleasePlan {
            release_id: "rel-1".into(),
            version: "v0.1.0".into(),
            config_version: "cfg-7".into(),
            target: "research".into(),
            shadow: false,
            takeover_steps: vec![],
            window: range,
            rollback: RollbackPlan {
                trigger: "manual".into(),
                steps: vec!["revert".into()],
                compatibility: "backward".into(),
            },
            approval: None,
        };
        let record = lab.deploy(&plan).unwrap();
        assert_eq!(record.version, "v0.1.0");
        let query = AuditQuery {
            period: None,
            kinds: vec![AuditEventKind::ParamChange],
            actor: Some("lab".into()),
            subject: None,
            archive_id: None,
            limit: None,
        };
        let result = lab.audit.query(&query);
        assert!(
            result.events.iter().any(|e| matches!(&e.payload, AuditPayload::Other(s) if s.contains("release:rel-1:research"))),
            "deploy ritual must land in audit"
        );
        let rb = lab.rollback("rel-1").unwrap();
        assert_eq!(rb.version, "rollback");
        let result = lab.audit.query(&query);
        assert!(
            result.events.iter().any(|e| matches!(&e.payload, AuditPayload::Other(s) if s.contains("rollback:rel-1:v0.1.0"))),
            "rollback ritual must land in audit"
        );
    }

    fn param_change_audit(lab: &AlfarsLab) -> Vec<String> {
        let query = AuditQuery {
            period: None,
            kinds: vec![AuditEventKind::ParamChange],
            actor: Some("lab".into()),
            subject: None,
            archive_id: None,
            limit: None,
        };
        lab.audit
            .query(&query)
            .events
            .iter()
            .filter_map(|e| match &e.payload {
                AuditPayload::Other(s) => Some(s.clone()),
                _ => None,
            })
            .collect()
    }

    /// Simulate a process restart: a fresh lab over the same PersistenceStore.
    fn restarted(lab: AlfarsLab) -> AlfarsLab {
        let LabPersistence::Memory(persistence) = lab.persistence else {
            panic!("legacy restart fixture requires an in-memory Lab");
        };
        let clock = clock();
        let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle(1));
        AlfarsLab::new(clock, persistence, audit)
    }

    fn test_range() -> DateRange {
        DateRange::new(
            alfars_core::time::Date::from_civil(2024, 1, 1).unwrap(),
            alfars_core::time::Date::from_civil(2024, 12, 31).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn lab_set_cutoff_epoch_generation_and_audit() {
        // cr-055: the first set_cutoff adjudicates generation=0; re-setting
        // is not forbidden but bumps generation and appends an audit event
        // (append-only).
        let mut lab = new_lab();
        let ctx = lab.set_cutoff(Timestamp::from_micros(1)).unwrap();
        assert_eq!(ctx.generation(), 0);
        assert_eq!(ctx.cutoff(), ResearchCutoff::at(Timestamp::from_micros(1)));
        let ctx = lab.set_cutoff(Timestamp::from_micros(2)).unwrap();
        assert_eq!(ctx.generation(), 1);
        let labels = param_change_audit(&lab);
        for label in ["set_cutoff:1:gen0", "set_cutoff:2:gen1"] {
            assert!(
                labels.iter().any(|s| s.contains(label)),
                "audit must record {label} (got {labels:?})"
            );
        }
    }

    #[test]
    fn lab_epoch_persists_across_restart() {
        // cr-055: (cutoff, generation) + data_range persist under `lab.epoch`
        // and reload at construction — epoch continuity across restarts: the
        // submit gate passes without re-setting, and a re-set continues the
        // generation chain instead of laundering it back to 0.
        // cr-061: cutoff values cover the 2024 data_range start (mutual
        // validation); the persistence semantics under test are unchanged.
        let first = Timestamp::from_civil_utc(2025, 1, 1, 0, 0, 0, 0).unwrap();
        let second = Timestamp::from_civil_utc(2025, 6, 30, 0, 0, 0, 0).unwrap();
        let mut lab = new_lab();
        let ctx = lab.set_cutoff(first).unwrap();
        assert_eq!(ctx.generation(), 0);
        lab.set_data_range(test_range()).unwrap();
        let mut lab = restarted(lab);
        assert_eq!(lab.cutoff, Some(first));
        assert_eq!(lab.generation, 0);
        assert_eq!(lab.data_range, Some(test_range()));
        // Epoch continuity: the submit gate passes with no re-configuration.
        lab.submit(&graph()).unwrap();
        // A re-set after restart continues the stain chain (generation+1).
        let ctx = lab.set_cutoff(second).unwrap();
        assert_eq!(ctx.generation(), 1);
        let lab = restarted(lab);
        assert_eq!(lab.cutoff, Some(second));
        assert_eq!(lab.generation, 1);
    }

    #[test]
    fn lab_epoch_corrupt_fails_closed() {
        // cr-055: corrupt/unreadable epoch metadata must not silently reset
        // to a fresh epoch — construction holds the error (no panic) and the
        // first consumption points surface an explicit Err.
        let store = store();
        CheckpointStore::new(&store)
            .save(&Checkpoint::new(EPOCH_KEY), b"not-an-epoch")
            .unwrap();
        let clock = clock();
        let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle(1));
        let mut lab = AlfarsLab::new(clock, store, audit);
        let err = lab.set_cutoff(Timestamp::from_micros(1)).unwrap_err();
        assert!(
            matches!(err, LabError::Internal(ref m) if m.contains("corrupt")),
            "set_cutoff err: {err:?}"
        );
        let err = lab.set_data_range(test_range()).unwrap_err();
        assert!(
            matches!(err, LabError::Internal(ref m) if m.contains("corrupt")),
            "set_data_range err: {err:?}"
        );
        let err = lab.submit(&graph()).unwrap_err();
        assert!(
            matches!(err, LabError::GateBlocked { ref reason } if reason.contains("corrupt")),
            "submit err: {err:?}"
        );
    }

    #[test]
    fn lab_set_cutoff_same_cutoff_idempotent() {
        // cr-061: re-setting the SAME cutoff is idempotent — no generation
        // bump, no epoch rewrite (a notebook cell re-run must not stain the
        // epoch); the idempotent re-entry still leaves an audit trace. A
        // DIFFERENT value bumps as before (cr-055).
        let mut lab = new_lab();
        let first = Timestamp::from_civil_utc(2024, 1, 1, 0, 0, 0, 0).unwrap();
        lab.set_cutoff(first).unwrap();
        assert_eq!(lab.epoch_snapshot().unwrap().1, 0);
        lab.set_cutoff(first).unwrap();
        lab.set_cutoff(first).unwrap();
        assert_eq!(
            lab.epoch_snapshot().unwrap().1,
            0,
            "same-value re-set must not bump the generation"
        );
        let labels = param_change_audit(&lab);
        assert_eq!(
            labels
                .iter()
                .filter(|s| s.contains("set_cutoff_same:"))
                .count(),
            2,
            "idempotent re-entries are audited (got {labels:?})"
        );
        let second = Timestamp::from_civil_utc(2024, 2, 1, 0, 0, 0, 0).unwrap();
        lab.set_cutoff(second).unwrap();
        assert_eq!(lab.epoch_snapshot().unwrap().1, 1);
    }

    #[test]
    fn lab_epoch_mutual_validation_rejects_disjoint_window() {
        // cr-061: the data window must not START after the epoch boundary
        // day — a disjoint window would silently starve every research
        // verb (empty ctx-filtered results, no error). Both directions
        // reject explicitly; the END stays free (PP/P tail legitimacy).
        let mut lab = new_lab();
        let cutoff = Timestamp::from_civil_utc(2024, 1, 1, 0, 0, 0, 0).unwrap();
        lab.set_cutoff(cutoff).unwrap();
        let after = DateRange::new(
            alfars_core::time::Date::from_civil(2024, 6, 1).unwrap(),
            alfars_core::time::Date::from_civil(2024, 12, 31).unwrap(),
        )
        .unwrap();
        let err = lab.set_data_range(after).unwrap_err();
        assert!(
            matches!(err, LabError::Internal(ref m) if m.contains("mutual validation")),
            "set_data_range err: {err:?}"
        );
        // set_cutoff direction: a re-set whose boundary day precedes the
        // persisted range start is rejected (range must be reset first).
        lab.set_data_range(test_range()).unwrap();
        let early = Timestamp::from_civil_utc(2023, 1, 1, 0, 0, 0, 0).unwrap();
        let err = lab.set_cutoff(early).unwrap_err();
        assert!(
            matches!(err, LabError::Internal(ref m) if m.contains("mutual validation")),
            "set_cutoff err: {err:?}"
        );
        // The PP/P shape stays legal: cutoff at the range START day with
        // the window extending beyond (paper-lane reserve).
        let mut pp_lab = new_lab();
        pp_lab
            .set_cutoff(Timestamp::from_civil_utc(2024, 1, 1, 0, 0, 0, 0).unwrap())
            .unwrap();
        pp_lab.set_data_range(test_range()).unwrap();
    }

    #[test]
    fn lab_submit_gate_datasync_only_range_exempt() {
        // cr-061: a DataSync-only submission passes the submit gate with
        // cutoff but NO data_range (ingest windows belong to the dataset);
        // every other station still requires both.
        let mut lab = new_lab();
        lab.set_cutoff(Timestamp::from_civil_utc(2024, 1, 1, 0, 0, 0, 0).unwrap())
            .unwrap();
        let retry = RetryPolicy {
            error_class: ErrorClass::NonRetryable,
            max_attempts: 0,
            backoff: Duration::from_micros(0),
        };
        let sync_graph = TaskGraph {
            tasks: vec![TaskSpec {
                id: TaskId::new("ds1"),
                kind: TaskKind::DataSync,
                inputs: vec![
                    "stock_1d_pq".into(),
                    "2024-01-01".into(),
                    "2024-01-31".into(),
                    "incremental".into(),
                ],
                outputs: vec!["sync-output".into()],
                retry: retry.clone(),
                depends_on: vec![],
            }],
            edges: vec![],
            version: "v1".into(),
            concurrency_rules: vec![],
        };
        let id = lab.submit(&sync_graph).unwrap();
        let labels = param_change_audit(&lab);
        assert!(
            labels.iter().any(|s| s.contains("gate:SubmitGate:pass")),
            "DataSync-only gate pass must be audited (got {labels:?})"
        );
        // The cutoff check is NOT exempt: DataSync-only without a cutoff
        // still blocks (the epoch must exist before any station runs —
        // review-1 m-3 arm).
        let mut bare = new_lab();
        let err = bare.submit(&sync_graph).unwrap_err();
        assert!(
            matches!(err, LabError::GateBlocked { ref reason } if reason.contains("cutoff")),
            "no-cutoff DataSync err: {err:?}"
        );
        // Control arm: a non-DataSync task without data_range still blocks.
        let err = lab.submit(&graph()).unwrap_err();
        assert!(
            matches!(err, LabError::GateBlocked { ref reason } if reason.contains("data_range")),
            "control err: {err:?}"
        );
        drop(id);
    }

    #[test]
    fn lab_universe_define_and_members_real_lake() {
        // cr-061 README §1 · E0 A3 (real Tushare lake): define → persisted
        // definition (axis fingerprint + ingredients); members is the pure
        // organ projection; beyond-cutoff days raise Lookahead; vocabulary
        // and liquidity are fail-closed; re-define is idempotent for an
        // identical definition and rejects a different one.
        let mut lab = new_lab();
        lab.set_cutoff(Timestamp::from_civil_utc(2018, 6, 2, 0, 0, 0, 0).unwrap())
            .unwrap();
        let def = lab
            .universe_define("hs300_ex_st", "hs300", vec!["st".into()], None)
            .unwrap();
        assert_eq!(def.base, "000300.SH");
        assert!(def.axis_fingerprint.starts_with("n="));
        assert!(def.ingredients.contains_key("index_weight/000300.SH"));
        // Idempotent re-define (identical definition).
        lab.universe_define("hs300_ex_st", "hs300", vec!["st".into()], None)
            .unwrap();
        // Different definition under the same name = explicit Err.
        let err = lab
            .universe_define("hs300_ex_st", "hs300", vec!["suspended".into()], None)
            .unwrap_err();
        assert!(
            matches!(err, LabError::Universe { ref detail } if detail.contains("named anchors")),
            "redefine err: {err:?}"
        );
        // Members: deterministic projection; excludes bite on the probed
        // real date (2018-06-01: ST∩hs300 = {600074.SH, 600871.SH}).
        let day = alfars_core::time::Date::from_civil(2018, 6, 1).unwrap();
        let with_st = lab.universe_members("hs300_ex_st", day).unwrap();
        let no_st = {
            let mut l2 = new_lab();
            l2.set_cutoff(Timestamp::from_civil_utc(2018, 6, 2, 0, 0, 0, 0).unwrap())
                .unwrap();
            l2.universe_define("base300", "hs300", vec![], None)
                .unwrap();
            l2.universe_members("base300", day).unwrap()
        };
        assert_eq!(with_st.len(), no_st.len() - 2);
        assert!(!with_st.contains(&"600074.SH".to_string()));
        // Beyond-cutoff day = Lookahead, never clamped.
        let future = alfars_core::time::Date::from_civil(2025, 1, 6).unwrap();
        let err = lab.universe_members("hs300_ex_st", future).unwrap_err();
        assert!(
            matches!(err, LabError::Lookahead { ref detail } if detail.contains("beyond the research cutoff")),
            "lookahead err: {err:?}"
        );
        // Cutoff first: membership queries before set_cutoff are Lookahead
        // (the definition itself needs no cutoff — only queries do).
        let mut bare = new_lab();
        bare.universe_define("base300", "hs300", vec![], None)
            .unwrap();
        let err = bare.universe_members("base300", day).unwrap_err();
        assert!(matches!(err, LabError::Lookahead { .. }));
        // Unknown universe name = Universe Err listing known names.
        let err = lab.universe_members("nope", day).unwrap_err();
        assert!(
            matches!(err, LabError::Universe { ref detail } if detail.contains("hs300_ex_st")),
            "unknown err: {err:?}"
        );
    }

    #[test]
    fn lab_universe_define_fail_closed_vocabulary_and_liquidity() {
        // cr-061: closed vocabulary + the deferred liquidity layer is an
        // EXPLICIT Err (never accepted-and-ignored).
        let mut lab = new_lab();
        lab.set_cutoff(Timestamp::from_civil_utc(2024, 1, 1, 0, 0, 0, 0).unwrap())
            .unwrap();
        let err = lab
            .universe_define("u", "hs300", vec!["delisted".into()], None)
            .unwrap_err();
        assert!(
            matches!(err, LabError::Universe { ref detail } if detail.contains("closed vocabulary")),
            "vocab err: {err:?}"
        );
        let err = lab
            .universe_define("u", "hs300", vec![], Some("amount_20d > 50m".into()))
            .unwrap_err();
        assert!(
            matches!(err, LabError::Universe { ref detail } if detail.contains("liquidity")),
            "liquidity err: {err:?}"
        );
        let err = lab.universe_define("", "hs300", vec![], None).unwrap_err();
        assert!(matches!(err, LabError::Universe { .. }));
    }

    #[test]
    fn lab_enter_prod_replay_mode_ungated() {
        // cr-055: replay mode needs no live-broker config; T3 landed the
        // P/PP mutual-exclusion check — with no PP acceptance record the
        // entry fails closed (deployment results must not be unsourced).
        let mut lab = new_lab();
        let err = lab.enter_prod(test_range()).unwrap_err();
        assert!(
            matches!(err, LabError::Internal(ref m) if m.contains("no pseudo-prod acceptance")),
            "err: {err:?}"
        );
        let labels = param_change_audit(&lab);
        assert!(
            labels.iter().any(|s| s.contains("enter_prod:rejected")),
            "rejection must be audited (got {labels:?})"
        );
    }

    fn civil_range(y1: i32, m1: u8, d1: u8, y2: i32, m2: u8, d2: u8) -> DateRange {
        DateRange::new(
            alfars_core::time::Date::from_civil(y1, m1, d1).unwrap(),
            alfars_core::time::Date::from_civil(y2, m2, d2).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn lab_pp_acceptance_out_of_sample_rule() {
        // cr-055 promotion chain: the evaluation window must be strictly
        // out-of-sample (> cutoff); on pass the artifact binding
        // (cutoff, generation, data_version, git hash) + window end are
        // persisted as the PP acceptance metadata.
        let mut lab = new_lab();
        let cutoff = alfars_core::time::Timestamp::from_civil_utc(2024, 6, 30, 0, 0, 0, 0).unwrap();
        lab.set_cutoff(cutoff).unwrap();
        // start == cutoff instant → rejected (not strictly greater).
        let err = lab
            .accept_pseudo_prod(civil_range(2024, 6, 30, 2024, 7, 31), "dv-1")
            .unwrap_err();
        assert!(
            matches!(err, LabError::Internal(ref m) if m.contains("out-of-sample")),
            "err: {err:?}"
        );
        // start before the cutoff → rejected.
        assert!(
            lab.accept_pseudo_prod(civil_range(2024, 6, 1, 2024, 7, 31), "dv-1")
                .is_err()
        );
        // strictly after → accepted; metadata persisted with the binding.
        lab.accept_pseudo_prod(civil_range(2024, 7, 1, 2024, 7, 31), "dv-1")
            .unwrap();
        let pp = lab
            .load_pp_acceptance()
            .unwrap()
            .expect("acceptance record");
        assert_eq!(pp.cutoff_micros, cutoff.micros());
        assert_eq!(pp.generation, 0);
        assert_eq!(pp.data_version, "dv-1");
        assert!(!pp.git_hash.is_empty(), "git hash embedded or 'unknown'");
        assert_eq!(
            pp.eval_end_days,
            alfars_core::time::Date::from_civil(2024, 7, 31)
                .unwrap()
                .days()
        );
        let labels = param_change_audit(&lab);
        assert!(labels.iter().any(|s| s.contains("pp_accept:ok")));
        assert!(
            labels
                .iter()
                .any(|s| s.contains("pp_accept:rejected:in-sample"))
        );
    }

    #[test]
    fn lab_enter_prod_pp_mutual_exclusion() {
        // cr-055: P replay window must start strictly after the PP
        // evaluation window end (day precision) — overlap or exact
        // adjacency = explicit Err; strictly after = pass.
        let mut lab = configured(new_lab()); // epoch cutoff at micros=1
        lab.accept_pseudo_prod(civil_range(2024, 1, 15, 2024, 1, 31), "dv-1")
            .unwrap();
        // overlap (start inside the evaluation window) → Err
        let err = lab
            .enter_prod(civil_range(2024, 1, 20, 2024, 2, 29))
            .unwrap_err();
        assert!(
            matches!(err, LabError::Internal(ref m) if m.contains("overlaps")),
            "err: {err:?}"
        );
        // exact adjacency (start day == eval end day) → Err
        let err = lab
            .enter_prod(civil_range(2024, 1, 31, 2024, 2, 29))
            .unwrap_err();
        assert!(
            matches!(err, LabError::Internal(ref m) if m.contains("overlaps")),
            "err: {err:?}"
        );
        // strictly after → pass; window stored, entry audited.
        let window = civil_range(2024, 2, 1, 2024, 2, 29);
        lab.enter_prod(window).unwrap();
        assert_eq!(lab.prod_window, Some(window));
        let labels = param_change_audit(&lab);
        assert!(labels.iter().any(|s| s.contains("enter_prod:rejected")));
        assert!(
            labels
                .iter()
                .any(|s| s.starts_with("enter_prod:") && !s.contains("rejected")),
            "lane entry must be audited (got {labels:?})"
        );
    }

    #[test]
    fn lab_enter_prod_stained_acceptance_rejected() {
        // cr-055 product staining on the promotion chain: re-adjudicating
        // the epoch (set_cutoff → generation+1) stains the PP acceptance —
        // enter_prod refuses the cross-generation acceptance.
        let mut lab = configured(new_lab());
        lab.accept_pseudo_prod(civil_range(2024, 1, 15, 2024, 1, 31), "dv-1")
            .unwrap();
        // cr-061: the stain re-set must be a DIFFERENT cutoff that still
        // covers the persisted data_range start (mutual validation).
        lab.set_cutoff(Timestamp::from_civil_utc(2024, 2, 1, 0, 0, 0, 0).unwrap())
            .unwrap(); // generation 1
        let err = lab
            .enter_prod(civil_range(2024, 2, 1, 2024, 2, 29))
            .unwrap_err();
        assert!(
            matches!(err, LabError::Internal(ref m) if m.contains("stained")),
            "err: {err:?}"
        );
    }

    #[test]
    fn lab_enter_pseudo_prod_water_start() {
        // cr-055 T1: the lane entry is the single PseudoProdCtx construction
        // point; water starts at the replay window start.
        let lab = new_lab();
        let ctx = lab.enter_pseudo_prod(Timestamp::from_micros(1_000_000));
        assert_eq!(ctx.water(), Timestamp::from_micros(1_000_000));
    }

    #[test]
    fn lab_prod_replay_mode_end_to_end_smoke() {
        // cr-055 acceptance review N-2: replay-mode smoke — the full
        // promotion chain (real epoch adjudication → PP acceptance strictly
        // out-of-sample → P entry strictly after the PP window) and then a
        // ProdCtx replay over an in-memory feed sees every event in the P
        // window (no research boundary), the whole chain without an Err.
        // The paper-broker matching parts are covered by executor tests and
        // are not repeated here.
        let mut lab = configured(new_lab()); // epoch cutoff 2024-01-01, data_range 2024
        lab.accept_pseudo_prod(civil_range(2024, 1, 15, 2024, 1, 31), "dv-1")
            .unwrap();
        let prod_window = civil_range(2024, 2, 1, 2024, 2, 29);
        let prod_ctx = lab.enter_prod(prod_window).unwrap();
        // In-memory feed: two Trade events inside the P replay window.
        let registry = alfars_data::DatasetRegistry::new();
        let gateway = alfars_data::Gateway::new();
        let feed = alfars_data::Feed::new(&registry, &gateway);
        let ds = alfars_core::ids::DatasetHandle::new(1);
        let mk = |micros: u64| {
            (
                ds,
                alfars_data::FeedEvent::Trade {
                    tick: alfars_data::TradeTick {
                        instrument: InstrumentId::new(1),
                        price: 1.0,
                        volume: 1.0,
                        at: Timestamp::from_micros(micros),
                        direction: alfars_data::DirectionCaliber(0),
                        bust: false,
                    },
                    source: alfars_core::ids::SourceId(1),
                    mark: None,
                },
            )
        };
        let day = 86_400_000_000u64;
        let feb_15 = alfars_core::time::Date::from_civil(2024, 2, 15)
            .unwrap()
            .days() as u64
            * day;
        feed.events
            .write()
            .unwrap()
            .extend(vec![mk(feb_15 + 100), mk(feb_15 + 200)]);
        let stream = feed
            .replay(
                &alfars_core::time::VisibilityCtx::Prod(prod_ctx),
                &ds,
                prod_window,
            )
            .expect("prod replay");
        let mut n = 0;
        while stream.pop().is_some() {
            n += 1;
        }
        assert_eq!(
            n, 2,
            "Prod lane sees the full window (no research boundary)"
        );
    }
}
