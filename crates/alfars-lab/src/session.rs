//! Core L3 Depth-2 research session orchestrator (`AlfarsLab`), type-erased
//! `LegacySessionSlots`, dependency-inverted `TushareLegacyHooks`, session-level
//! caches, direct in-memory `DataSpec` construction, and PIT epoch/governance
//! lifecycle (ADR-020 Cut #3).

use std::any::{Any, TypeId};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use alfars_audit::{AuditEngine, AuditEventKind, AuditPayload, SignerHandle};
use alfars_contracts::domain_ids::audit::ArchiveId;
use alfars_core::ids::{DataVersion, DatasetHandle, InstrumentId, SchemaVersion, StorageHandle};
use alfars_core::time::{
    Clock, Date, DateRange, ProdCtx, PseudoProdCtx, ResearchCtx, ResearchCutoff, SystemClock,
    Timestamp, TradingDate,
};
use alfars_data::panel::dataspec::{
    DataSpec, DataTable, InMemoryEnvMeta, InMemoryEnvOptions, TableSource, assemble_in_memory_env,
    left_join_sidecar_table, load_table_raw, naive_date_to_epoch_days, normalize_path,
};
use alfars_data::{DataPool, PanelCalendarLineage};
use alfars_persistence::{
    Checkpoint, CheckpointStore, PersistenceError, PersistenceStore,
    ResearchLocalPersistenceConfig, ResearchLocalPersistenceStore,
};
use alfars_risk::{DailyStyleDeclaration, DailyStyleReport, PureStylePortfolioReport};
use alfars_warehouse::declarative::{DeclarativeFactorWarehouse, DeclarativeWarehouseConfig};
use chrono::NaiveDate;

use crate::daily_styles::check_daily_styles_preconditions;
use crate::dataspec::factor_record::{
    FactorDataRefs, FactorPoolInput, FactorUniverseMask, FactorUniverseSelection, LabDataEnv,
    MarketRolePanel, PoolRef, bound_calendar_epoch_days, format_ymd, parse_universe_filter,
    research_panel_query,
};
use crate::dataspec::{
    DirectLabOptions, SidecarJoinInput, cutoff_date_to_timestamp, data_err, materialize_data_spec,
    naive_date_to_core_date,
};
use crate::error::{LabError, ResearchBundleError};
use crate::factor_library::{LibraryCatalog, LibraryDefinition};
use crate::gates::{CheckStatus, GateCtx, GateReport, GateRequest, GateVerdict, PreflightCheck};
use crate::ops::{IncidentProtocol, TelemetryEvent, TelemetryKind, WatchdogReport};
use crate::release::{DeploymentRecord, ReleasePlan};
use crate::trial_ledger::{
    FactorLedgerSummary, FactorTrialRecord, StrategyLedgerSummary, StrategyTrialRecord,
    TestUnsealRecord, TestUnsealSummary, TrialLedger, TrialLedgerConfig, TrialLedgerMode,
    TrialScopeKey, TrialSplitRole,
};

/// Checkpoint key of the persisted research epoch record.
const EPOCH_KEY: &str = "lab.epoch";
/// Checkpoint key of the persisted pseudo-prod acceptance record.
const PP_ACCEPTANCE_KEY: &str = "lab.pp_acceptance";

#[derive(serde::Serialize, serde::Deserialize)]
struct LabEpoch {
    cutoff: Option<(u64, u32)>,
    data_range: Option<DateRange>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct PpAcceptance {
    cutoff_micros: u64,
    generation: u32,
    data_version: String,
    git_hash: String,
    eval_start_days: u32,
    eval_end_days: u32,
}

/// Declarative dynamic per-(date, symbol) PIT universe definition (`AF-034`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DynamicUniverseDef {
    pub name: String,
    pub expr: String,
    pub parent: Option<String>,
}

/// Metadata retained for direct in-memory `AlfarsLab` instances.
pub struct DirectLabBuildResult {
    pub lab: AlfarsLab,
    pub table: Arc<DataTable>,
    pub meta: InMemoryEnvMeta,
}

/// Industry neutralization level shared across `factor_cache`, `factor_postprocess`,
/// and `TushareLegacyHooks`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndustrySpec {
    SwL1,
    SwL2,
}

/// Cached market price/tradability panel for explicit-weights and quantile backtests.
pub struct CachedMarket {
    pub open: Vec<f64>,
    pub close: Vec<f64>,
    pub vwap: Vec<f64>,
    pub states: Vec<u8>,
}

impl CachedMarket {
    pub fn bytes(&self) -> u64 {
        ((self.open.capacity() + self.close.capacity() + self.vwap.capacity()) as u64)
            .saturating_mul(8)
            .saturating_add(self.states.capacity() as u64)
    }
}

/// Session-scoped cached market panel keyed by `(cache_key, source_digest)`.
pub struct SessionCachedMarket {
    pub key: String,
    pub market: Arc<CachedMarket>,
    pub bytes: u64,
}

/// Cached cross-sectional postprocessing context (lagged MV and PIT industry codes).
pub struct CachedPostprocessContext {
    pub lagged_mv: Option<Vec<f64>>,
    pub mv_panel_version: Option<String>,
    pub mv_source_digest: Option<String>,
    pub lagged_industry: Option<Vec<i16>>,
    pub n_industries: usize,
    pub pit_shenwan_source_digest: Option<String>,
}

impl CachedPostprocessContext {
    pub fn bytes(&self) -> u64 {
        let mv_b = self
            .lagged_mv
            .as_ref()
            .map_or(0, |v| (v.capacity() as u64).saturating_mul(8));
        let ind_b = self
            .lagged_industry
            .as_ref()
            .map_or(0, |v| (v.capacity() as u64).saturating_mul(2));
        mv_b.saturating_add(ind_b)
    }
}

/// Session-scoped cached postprocess context.
pub struct SessionCachedPostprocess {
    pub key: String,
    pub ctx: Arc<CachedPostprocessContext>,
    pub bytes: u64,
}

/// In-session cache for filesystem stat-validated content digests.
#[derive(Default)]
pub struct SessionSourceDigestCache {
    entries: BTreeMap<String, (String, String)>,
}

impl SessionSourceDigestCache {
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub(crate) fn get(&self, slot: &str, stat_sig: &str) -> Option<&str> {
        self.entries
            .get(slot)
            .filter(|(sig, _)| sig == stat_sig)
            .map(|(_, digest)| digest.as_str())
    }

    pub(crate) fn insert(&mut self, slot: String, stat_sig: String, digest: String) {
        self.entries.insert(slot, (stat_sig, digest));
    }
}

/// Session-scoped cached participation mask payload (plain core JSON/axes carrier).
pub(crate) struct CachedParticipationMask {
    pub(crate) universe_name: String,
    pub(crate) resolved_base: String,
    pub(crate) sorted_excludes: Vec<String>,
    pub(crate) window_start: Date,
    pub(crate) window_end: Date,
    pub(crate) cutoff: Option<Timestamp>,
    pub(crate) mask: serde_json::Value,
    pub(crate) selection: serde_json::Value,
    pub(crate) axis: Vec<String>,
    pub(crate) bytes: u64,
}

/// Type-erased crate-internal slot map decoupling core `AlfarsLab` from all
/// legacy session state and caches (ADR-020 Cut #3).
///
/// Each `legacy/` subtree MUST use its own private nominal state struct as the
/// `TypeId` key so two subtrees can never collide.
#[derive(Default)]
pub(crate) struct LegacySessionSlots {
    slots: HashMap<TypeId, Box<dyn Any + Send + Sync>>,
    shared: std::sync::Mutex<HashMap<TypeId, Arc<dyn Any + Send + Sync>>>,
}

impl LegacySessionSlots {
    pub(crate) fn get<T: Any + Send + Sync>(&self) -> Option<&T> {
        self.slots
            .get(&TypeId::of::<T>())
            .and_then(|b| b.downcast_ref::<T>())
    }

    pub(crate) fn get_mut<T: Any + Send + Sync>(&mut self) -> Option<&mut T> {
        self.slots
            .get_mut(&TypeId::of::<T>())
            .and_then(|b| b.downcast_mut::<T>())
    }

    pub(crate) fn get_or_insert_with<T: Any + Send + Sync>(
        &mut self,
        init: impl FnOnce() -> T,
    ) -> &mut T {
        let entry = self
            .slots
            .entry(TypeId::of::<T>())
            .or_insert_with(|| Box::new(init()));
        match entry.downcast_mut::<T>() {
            Some(v) => v,
            None => unreachable!("TypeId slot guaranteed to hold T"), // policy: allow-unreachable
        }
    }

    pub(crate) fn get_or_init_shared<T: Any + Send + Sync + Default>(
        &self,
    ) -> Result<Arc<T>, LabError> {
        let mut guard = self
            .shared
            .lock()
            .map_err(|_| LabError::Internal("legacy session shared slots poisoned".into()))?;
        let arc = guard
            .entry(TypeId::of::<T>())
            .or_insert_with(|| Arc::new(T::default()))
            .clone();
        arc.downcast::<T>()
            .map_err(|_| LabError::Internal("legacy session shared slot type mismatch".into()))
    }

    pub(crate) fn insert<T: Any + Send + Sync>(&mut self, value: T) -> Option<T> {
        self.slots
            .insert(TypeId::of::<T>(), Box::new(value))
            .and_then(|old| old.downcast::<T>().ok().map(|b| *b))
    }

    pub(crate) fn clear(&mut self) {
        self.slots.clear();
        if let Ok(mut guard) = self.shared.lock() {
            guard.clear();
        }
    }
}

/// Pure core DTO returned by `TushareLegacyHooks::pit_shenwan_industry_panel`.
pub(crate) struct PitIndustryPanelResult {
    pub(crate) codes: Vec<i16>,
    pub(crate) n_labels: usize,
    pub(crate) source_digest: String,
}

/// Dependency-inverted port implemented strictly inside `legacy/` for Tushare-lake
/// capabilities (Shenwan PIT industry, Tushare fetch-state snapshots, code-history
/// tags, Barra daily styles, Tushare tradable states, and PIT universe members).
/// Zero legacy types appear in any signature.
pub(crate) trait TushareLegacyHooks: Send + Sync {
    fn pit_shenwan_industry_panel(
        &self,
        env: &LabDataEnv,
        cutoff: Timestamp,
        ctx: ResearchCtx,
        dates: &[TradingDate],
        symbols: &[String],
        spec: IndustrySpec,
    ) -> Result<PitIndustryPanelResult, LabError>;

    fn pit_shenwan_source_digest(
        &self,
        env: &LabDataEnv,
        cutoff: Timestamp,
        ctx: ResearchCtx,
        dates: &[TradingDate],
        spec: IndustrySpec,
    ) -> Result<String, LabError>;

    fn tushare_observation_snapshot(
        &self,
        tushare_root: &str,
        prereq_tables: &[&str],
    ) -> Result<BTreeMap<String, String>, LabError>;

    fn tushare_code_history_tag(
        &self,
        env: &LabDataEnv,
        cal_source: &str,
        cutoff: Timestamp,
    ) -> Result<(Option<String>, Option<String>), LabError>;

    #[allow(
        clippy::too_many_arguments,
        reason = "Tushare tradable-state hook passes flat market arrays without referencing t2_weights DTOs"
    )]
    fn resolve_tushare_tradable_states(
        &self,
        env: &mut LabDataEnv,
        raw_open: &MarketRolePanel,
        dates: &[TradingDate],
        instruments: &[InstrumentId],
        symbols: &[String],
        research_cutoff: Timestamp,
        outside_participation: Option<&[bool]>,
        open_values: &[f64],
        close_values: &[f64],
        state_budget: u64,
    ) -> Result<Vec<u8>, LabError>;

    #[allow(
        clippy::too_many_arguments,
        reason = "Barra daily-style hook mirrors AlfarsLab::daily_style_exposures_many arguments"
    )]
    fn daily_style_exposures_many(
        &self,
        env: &mut LabDataEnv,
        checkpoint_store: &CheckpointStore,
        ctx: ResearchCtx,
        universe_name: &str,
        is_field_universe: bool,
        rebalance_at: &[Timestamp],
        declaration: &DailyStyleDeclaration,
        max_task_allocation_bytes: usize,
    ) -> Result<Vec<DailyStyleReport>, LabError>;

    #[allow(
        clippy::too_many_arguments,
        reason = "Barra daily-style hook mirrors AlfarsLab::daily_style_exposures arguments"
    )]
    fn daily_style_exposures(
        &self,
        env: &mut LabDataEnv,
        checkpoint_store: &CheckpointStore,
        ctx: ResearchCtx,
        universe_name: &str,
        is_field_universe: bool,
        rebalance_at: Timestamp,
        declaration: &DailyStyleDeclaration,
        max_task_allocation_bytes: usize,
    ) -> Result<DailyStyleReport, LabError>;

    #[allow(
        clippy::too_many_arguments,
        reason = "Barra pure-style hook mirrors AlfarsLab::pure_style_portfolios arguments"
    )]
    fn pure_style_portfolios(
        &self,
        env: &mut LabDataEnv,
        checkpoint_store: &CheckpointStore,
        ctx: ResearchCtx,
        universe_name: &str,
        is_field_universe: bool,
        rebalance_at: Timestamp,
        declaration: &DailyStyleDeclaration,
        max_task_allocation_bytes: usize,
    ) -> Result<PureStylePortfolioReport, LabError>;

    fn universe_members(
        &self,
        env: Option<&LabDataEnv>,
        checkpoint_store: &CheckpointStore,
        ctx: Option<ResearchCtx>,
        name: &str,
        day: Date,
    ) -> Result<Vec<String>, LabError>;

    #[allow(
        clippy::too_many_arguments,
        reason = "PIT universe mask hook carries window, cutoff, and cache inputs"
    )]
    fn resolve_pit_universe_mask(
        &self,
        env: &mut LabDataEnv,
        checkpoint_store: &CheckpointStore,
        cutoff: Option<Timestamp>,
        name: &str,
        window_start: Date,
        window_end: Date,
        days: &[Date],
        max_threads: Option<usize>,
        cached: Option<&CachedParticipationMask>,
    ) -> Result<
        (
            serde_json::Value,
            serde_json::Value,
            Option<CachedParticipationMask>,
        ),
        LabError,
    >;
}

struct TushareHooksSlot(Arc<dyn TushareLegacyHooks>);

type FactorRegistryValidatorFn =
    dyn Fn(&LegacySessionSlots, u64, &str, &str) -> Result<(), String> + Send + Sync;

struct FactorRegistryValidatorSlot(Arc<FactorRegistryValidatorFn>);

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

/// Resolve `InstrumentId`s back to their configured symbol strings via `lab.data_env()`.
pub fn resolve_symbols(
    lab: &AlfarsLab,
    instruments: &[InstrumentId],
) -> Result<Vec<String>, LabError> {
    let env = lab
        .data_env()
        .ok_or_else(|| LabError::Internal("backtest requires AlfarsLab.from_config".into()))?;
    instruments
        .iter()
        .map(|id| {
            env.env
                .symbol_ids
                .get(&id.as_u64())
                .cloned()
                .ok_or_else(|| {
                    LabError::Internal(format!(
                        "cannot resolve symbol for instrument id {}",
                        id.as_u64()
                    ))
                })
        })
        .collect()
}

/// Core L3 Depth-2 Lab session orchestrator handle (`ADR-020`).
pub struct AlfarsLab {
    closed: bool,
    clock: Box<dyn Clock>,
    persistence: LabPersistence,
    audit: AuditEngine,
    cutoff: Option<Timestamp>,
    generation: u32,
    data_range: Option<DateRange>,
    epoch_load_error: Option<String>,
    universe: Option<String>,
    telemetry: Vec<TelemetryEvent>,
    data_pool: Option<DataPool>,
    data_env: Option<LabDataEnv>,
    profile: Option<String>,
    role: Option<String>,
    staging_versions: HashMap<String, Vec<String>>,
    approved: HashMap<String, Vec<String>>,
    last_deployed: Option<(String, String, String)>,
    prod_window: Option<DateRange>,
    scheduler_checkpoint_store: Option<ResearchLocalPersistenceStore>,
    budget_max_bytes: Option<u64>,
    budget_max_threads: Option<usize>,
    participation_cache: Option<CachedParticipationMask>,
    pub market_cache: Option<SessionCachedMarket>,
    pub postprocess_cache: Option<SessionCachedPostprocess>,
    pub source_digest_cache: SessionSourceDigestCache,
    field_universes: BTreeMap<String, DynamicUniverseDef>,
    trial_ledger: Option<TrialLedger>,
    declarative_factor_warehouse: Option<DeclarativeFactorWarehouse>,
    static_calendar_days: Option<Arc<[i32]>>,
    legacy_slots: LegacySessionSlots,
}

fn new_bare_lab() -> AlfarsLab {
    let clock: Box<dyn Clock> = Box::new(SystemClock::new());
    let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle(0));
    AlfarsLab::new(
        clock,
        PersistenceStore::new(StorageHandle(0), "env".to_string()),
        audit,
    )
}

fn register_universes_topological(
    lab: &mut AlfarsLab,
    universes: &[alfars_data::panel::dataspec::UniverseSpec],
) -> Result<(), LabError> {
    if universes.is_empty() {
        return Ok(());
    }
    let mut pending: Vec<&alfars_data::panel::dataspec::UniverseSpec> = universes.iter().collect();
    let mut registered: HashSet<String> = HashSet::new();
    while !pending.is_empty() {
        let mut progressed = false;
        let mut next_pending = Vec::new();
        for u in pending {
            let ready = match &u.parent {
                None => true,
                Some(p) => registered.contains(p),
            };
            if ready {
                lab.define_universe_spec(&u.name, &u.expr, u.parent.as_deref())?;
                registered.insert(u.name.clone());
                progressed = true;
            } else {
                next_pending.push(u);
            }
        }
        if !progressed {
            let first = next_pending[0];
            lab.define_universe_spec(&first.name, &first.expr, first.parent.as_deref())?;
            break;
        }
        pending = next_pending;
    }
    Ok(())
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

    pub fn close(&mut self) -> Result<(), LabError> {
        if self.closed {
            return Ok(());
        }
        self.legacy_slots.clear();
        self.data_env = None;
        self.data_pool = None;
        self.scheduler_checkpoint_store = None;
        self.persistence = LabPersistence::Memory(PersistenceStore::new(
            StorageHandle::new(0),
            "closed".into(),
        ));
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
            telemetry: Vec::new(),
            data_pool: None,
            data_env: None,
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
            source_digest_cache: SessionSourceDigestCache::default(),
            field_universes: BTreeMap::new(),
            trial_ledger: None,
            declarative_factor_warehouse: None,
            static_calendar_days: None,
            legacy_slots: LegacySessionSlots::default(),
        }
    }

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
            telemetry: Vec::new(),
            data_pool: None,
            data_env: None,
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
            source_digest_cache: SessionSourceDigestCache::default(),
            field_universes: BTreeMap::new(),
            trial_ledger: None,
            declarative_factor_warehouse: None,
            static_calendar_days: None,
            legacy_slots: LegacySessionSlots::default(),
        })
    }

    /// Construct an `AlfarsLab` directly from an in-memory `DataTable` with ZERO disk writes.
    pub fn from_data_table(
        table: DataTable,
        opts: DirectLabOptions,
    ) -> Result<DirectLabBuildResult, LabError> {
        let arc_table = Arc::new(table);
        let (env, meta) =
            assemble_in_memory_env(Arc::clone(&arc_table), &opts.env_opts).map_err(data_err)?;

        let mut lab = new_bare_lab();
        let version = DataVersion {
            dataset: DatasetHandle::new(1),
            schema: SchemaVersion { major: 1, minor: 0 },
            fingerprint: format!("mem:{}:{}", env.scope, meta.content_fingerprint),
            created_at: Timestamp::from_micros(0),
            supersedes: None,
        };
        lab.bind_data_pool(DataPool::new(version));
        lab.bind_profile(&env.scope, None);
        lab.bind_data_env(env);
        if let Some(ref cal_dates) = opts.env_opts.calendar_dates
            && !cal_dates.is_empty()
        {
            let mut days: Vec<i32> = cal_dates
                .iter()
                .map(|&d| naive_date_to_epoch_days(d))
                .collect();
            days.sort_unstable();
            days.dedup();
            lab.set_static_calendar_days(Some(Arc::from(days.into_boxed_slice())));
        }

        if let Some(c) = opts.env_opts.cutoff {
            lab.set_cutoff(cutoff_date_to_timestamp(c))?;
        }

        let (first_avail, last_avail): (Option<NaiveDate>, Option<NaiveDate>) =
            if let Some(date_col) = arc_table.column(&meta.physical_date_col) {
                let (days, valid) = date_col.to_date32();
                let cutoff_day = opts.env_opts.cutoff.map(naive_date_to_epoch_days);
                let mut min_d: Option<i32> = None;
                let mut max_d: Option<i32> = None;
                for (&d, &m) in days.iter().zip(valid.iter()) {
                    if m == 0 || d < 0 {
                        continue;
                    }
                    if let Some(c) = cutoff_day
                        && d > c
                    {
                        continue;
                    }
                    min_d = Some(min_d.map_or(d, |cur| cur.min(d)));
                    max_d = Some(max_d.map_or(d, |cur| cur.max(d)));
                }
                (
                    min_d.and_then(alfars_data::panel::dataspec::epoch_days_to_naive_date),
                    max_d.and_then(alfars_data::panel::dataspec::epoch_days_to_naive_date),
                )
            } else {
                (None, None)
            };

        let effective_data_range = match opts.data_range {
            Some((start, end)) => {
                let clamped_end = if let Some(last) = last_avail {
                    if opts.env_opts.cutoff.is_none_or(|c| end <= c) && end > last && start <= last
                    {
                        last
                    } else {
                        end
                    }
                } else {
                    end
                };
                Some((start, clamped_end))
            }
            None => match (first_avail, last_avail) {
                (Some(first), Some(last)) => Some((first, last)),
                _ => None,
            },
        };

        if let Some((start, end)) = effective_data_range {
            let dr = DateRange::new(naive_date_to_core_date(start), naive_date_to_core_date(end))
                .ok_or_else(|| {
                LabError::Internal("effective data range is descending".into())
            })?;
            lab.set_data_range(dr)?;
        }

        Ok(DirectLabBuildResult {
            lab,
            table: arc_table,
            meta,
        })
    }

    /// Rebind an existing `AlfarsLab`'s in-memory `DataEnv` directly to a new `DataTable`.
    pub fn rebind_data_table(
        &mut self,
        table: Arc<DataTable>,
        env_opts: &InMemoryEnvOptions,
    ) -> Result<InMemoryEnvMeta, LabError> {
        self.ensure_open()?;
        let (env, meta) = assemble_in_memory_env(Arc::clone(&table), env_opts).map_err(data_err)?;
        let version = DataVersion {
            dataset: DatasetHandle::new(1),
            schema: SchemaVersion { major: 1, minor: 0 },
            fingerprint: format!("mem:{}:{}", env.scope, meta.content_fingerprint),
            created_at: Timestamp::from_micros(0),
            supersedes: None,
        };
        self.clear_session_caches();
        self.bind_data_pool(DataPool::new(version));
        self.bind_profile(&env.scope, None);
        self.bind_data_env(env);
        Ok(meta)
    }

    /// Construct an `AlfarsLab` directly from a Parquet file or Hive directory in pure Rust.
    pub fn from_parquet_direct(
        path: &Path,
        sidecars: &[SidecarJoinInput],
        partition_keys: Option<Vec<String>>,
        warmup_start: Option<NaiveDate>,
        opts: DirectLabOptions,
    ) -> Result<DirectLabBuildResult, LabError> {
        let resolved = normalize_path(path);
        if !resolved.exists() {
            return Err(LabError::Internal(format!(
                "parquet path does not exist: {}",
                resolved.display()
            )));
        }

        let date_col_override: Option<String> = opts
            .env_opts
            .rename
            .as_ref()
            .and_then(|m| {
                m.iter()
                    .find(|(_, v)| v.as_str() == "trade_date")
                    .map(|(k, _)| k.clone())
            })
            .or_else(|| {
                opts.env_opts.aliases.as_ref().and_then(|m| {
                    m.iter()
                        .find(|(_, v)| v.as_str() == "trade_date")
                        .map(|(k, _)| k.clone())
                })
            });

        let mut src = TableSource::new(&resolved);
        if let Some(pkeys) = partition_keys {
            src.partition_keys = Some(pkeys);
        }

        let cutoff = opts.env_opts.cutoff;
        let mut table = if let Some(ref dc) = date_col_override {
            load_table_raw(&src, cutoff, warmup_start, Some(dc.as_str()), None, None)
                .map_err(data_err)?
        } else {
            let raw = load_table_raw(&src, cutoff, warmup_start, Some("trade_date"), None, None)
                .map_err(data_err)?;
            if !raw.is_empty()
                && !raw.has_column("trade_date")
                && (cutoff.is_some() || warmup_start.is_some())
                && let Some(date_col) = raw.column("date")
            {
                let (days, valid) = date_col.to_date32();
                let lo = warmup_start.map(naive_date_to_epoch_days);
                let hi = cutoff.map(naive_date_to_epoch_days);
                let keep: Vec<bool> = (0..raw.num_rows())
                    .map(|i| {
                        valid[i] != 0
                            && lo.is_none_or(|m| days[i] >= m)
                            && hi.is_none_or(|c| days[i] <= c)
                    })
                    .collect();
                raw.filter_mask(&keep)
            } else {
                raw
            }
        };

        if table.is_empty() {
            return Err(LabError::Internal(format!(
                "parquet load produced 0 rows (path={}, cutoff={cutoff:?}, warmup_start={warmup_start:?})",
                resolved.display()
            )));
        }

        for sc in sidecars {
            let (joined, _) = left_join_sidecar_table(
                &table,
                &sc.table,
                &sc.on,
                sc.fields.as_deref(),
                sc.aliases.as_ref(),
            )
            .map_err(data_err)?;
            table = joined;
        }

        Self::from_data_table(table, opts)
    }

    /// Construct an `AlfarsLab` directly from a declarative `DataSpec` completely in memory.
    pub fn from_data_spec_direct(
        spec: &DataSpec,
        cutoff: Option<NaiveDate>,
        warmup_start: Option<NaiveDate>,
        data_range: Option<(NaiveDate, NaiveDate)>,
        cache_dir: Option<&Path>,
        market: &str,
        scope: &str,
    ) -> Result<(DirectLabBuildResult, Vec<String>, Vec<String>, bool), LabError> {
        let materialized = materialize_data_spec(
            spec,
            cutoff,
            warmup_start,
            data_range,
            cache_dir,
            market,
            scope,
        )?;
        let avail_dates = materialized.assembled.avail_dates;
        let avail_symbols = materialized.assembled.avail_symbols;
        let calendar_dates = materialized.assembled.calendar_dates;
        let full_calendar_dates = materialized.full_calendar_dates;
        let cache_hit = materialized.cache_hit;

        let mut rename_opt = if spec.rename.is_empty() {
            None
        } else {
            Some(spec.rename.clone())
        };
        let mut eff_aliases: Option<BTreeMap<String, String>> = if spec.aliases.is_empty() {
            None
        } else {
            Some(spec.aliases.clone())
        };
        let has_key_rename = rename_opt
            .as_ref()
            .is_some_and(|m| m.values().any(|v| v.as_str() == "symbol"));
        let has_date_rename = rename_opt
            .as_ref()
            .is_some_and(|m| m.values().any(|v| v.as_str() == "trade_date"));
        if let Some(ref mut rm) = rename_opt {
            if !has_key_rename
                && !matches!(spec.primary.key.as_str(), "ts_code" | "symbol" | "code")
            {
                rm.entry(spec.primary.key.clone())
                    .or_insert_with(|| "symbol".to_string());
            }
            if !has_date_rename && !matches!(spec.primary.date_col.as_str(), "trade_date" | "date")
            {
                rm.entry(spec.primary.date_col.clone())
                    .or_insert_with(|| "trade_date".to_string());
            }
        } else {
            if !matches!(spec.primary.key.as_str(), "ts_code" | "symbol" | "code") {
                eff_aliases
                    .get_or_insert_with(BTreeMap::new)
                    .entry(spec.primary.key.clone())
                    .or_insert_with(|| "symbol".to_string());
            }
            if !matches!(spec.primary.date_col.as_str(), "trade_date" | "date") {
                eff_aliases
                    .get_or_insert_with(BTreeMap::new)
                    .entry(spec.primary.date_col.clone())
                    .or_insert_with(|| "trade_date".to_string());
            }
        }

        let cal_dates_opt = if !calendar_dates.is_empty() {
            Some(calendar_dates)
        } else {
            None
        };

        let first_avail = avail_dates
            .first()
            .and_then(|s| NaiveDate::parse_from_str(s, "%Y-%m-%d").ok());
        let last_avail = avail_dates
            .last()
            .and_then(|s| NaiveDate::parse_from_str(s, "%Y-%m-%d").ok());
        let effective_data_range = match data_range {
            Some((start, end)) => {
                let clamped_end = if let Some(last) = last_avail {
                    if cutoff.is_none_or(|c| end <= c) && end > last && start <= last {
                        last
                    } else {
                        end
                    }
                } else {
                    end
                };
                Some((start, clamped_end))
            }
            None => match (first_avail, last_avail) {
                (Some(first), Some(last)) => Some((first, last)),
                _ => None,
            },
        };

        let opts = DirectLabOptions {
            env_opts: InMemoryEnvOptions {
                symbols: spec.symbols.clone(),
                fields: None,
                rename: rename_opt,
                aliases: eff_aliases,
                calendar_source: None,
                calendar_dates: cal_dates_opt,
                custom_fields: spec.custom_fields.clone(),
                allow_custom_fields: spec.allow_custom_fields,
                market: market.to_string(),
                scope: scope.to_string(),
                precomputed_symbols: if spec.symbols.is_none() {
                    Some(avail_symbols.clone())
                } else {
                    None
                },
                cutoff,
            },
            data_range: effective_data_range,
        };

        let mut built = Self::from_data_table(materialized.assembled.table, opts)?;
        if !full_calendar_dates.is_empty() {
            let mut days: Vec<i32> = full_calendar_dates
                .iter()
                .map(|&d| naive_date_to_epoch_days(d))
                .collect();
            days.sort_unstable();
            days.dedup();
            built
                .lab
                .set_static_calendar_days(Some(Arc::from(days.into_boxed_slice())));
        }
        if !spec.universes.is_empty() {
            register_universes_topological(&mut built.lab, &spec.universes)?;
        }

        Ok((built, avail_dates, avail_symbols, cache_hit))
    }

    // -----------------------------------------------------------------------
    // Crate-internal slot & hook accessors for `legacy/` and core modules
    // -----------------------------------------------------------------------

    pub(crate) fn legacy_slots(&self) -> &LegacySessionSlots {
        &self.legacy_slots
    }

    pub(crate) fn legacy_slots_mut(&mut self) -> &mut LegacySessionSlots {
        &mut self.legacy_slots
    }

    pub(crate) fn data_env_ref(&self) -> Option<&LabDataEnv> {
        self.data_env.as_ref()
    }

    pub(crate) fn data_env_mut_and_legacy_slots(
        &mut self,
    ) -> (Option<&mut LabDataEnv>, &LegacySessionSlots) {
        (self.data_env.as_mut(), &self.legacy_slots)
    }

    pub(crate) fn install_tushare_hooks(&mut self, hooks: Arc<dyn TushareLegacyHooks>) {
        self.legacy_slots.insert(TushareHooksSlot(hooks));
    }

    pub(crate) fn tushare_hooks(&self) -> Option<Arc<dyn TushareLegacyHooks>> {
        self.legacy_slots
            .get::<TushareHooksSlot>()
            .map(|slot| Arc::clone(&slot.0))
    }

    pub(crate) fn install_factor_registry_validator(
        &mut self,
        validator: Arc<FactorRegistryValidatorFn>,
    ) {
        self.legacy_slots
            .insert(FactorRegistryValidatorSlot(validator));
    }

    pub(crate) fn validate_reserved_factor_id(
        &self,
        factor_id: u64,
        expr_key: &str,
        market: &str,
    ) -> Result<(), String> {
        let Some(slot) = self.legacy_slots.get::<FactorRegistryValidatorSlot>() else {
            return Err("factor id is not reserved in this lab".to_string());
        };
        (slot.0)(&self.legacy_slots, factor_id, expr_key, market)
    }

    #[cfg(test)]
    pub(crate) fn audit_mut(&mut self) -> &mut AuditEngine {
        &mut self.audit
    }

    pub(crate) fn data_env_and_audit_mut(
        &mut self,
        missing_msg: &str,
    ) -> Result<(&mut LabDataEnv, &mut AuditEngine), LabError> {
        let env = self
            .data_env
            .as_mut()
            .ok_or_else(|| LabError::Internal(missing_msg.to_string()))?;
        Ok((env, &mut self.audit))
    }

    pub(crate) fn legacy_execution_parts_mut(
        &mut self,
    ) -> (
        &mut AuditEngine,
        &dyn Clock,
        Option<&mut LabDataEnv>,
        &mut LegacySessionSlots,
    ) {
        (
            &mut self.audit,
            self.clock.as_ref(),
            self.data_env.as_mut(),
            &mut self.legacy_slots,
        )
    }

    pub(crate) fn factor_run_data_refs_for_fields(
        &mut self,
        referenced_fields: &[alfars_data::FieldName],
        output_frequency: alfars_core::time::Frequency,
        universe_ref: Option<&str>,
    ) -> Result<FactorDataRefs, LabError> {
        let range = self.data_range.ok_or_else(|| {
            LabError::Internal(
                "FactorRun data refs injection requires set_data_range (N-16)".into(),
            )
        })?;
        let (base_dataset, base_columns, derived_dataset, asof_columns, window_end) = {
            let env = self.data_env.as_ref().ok_or_else(|| {
                LabError::Internal(
                    "FactorRun data refs injection requires a config-assembled data \
                     environment (from_config)"
                        .into(),
                )
            })?;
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
            let research_end = self
                .cutoff
                .map(|c| {
                    let last = Timestamp::from_micros(c.micros().saturating_sub(1));
                    Date::from_days((last.micros() / 86_400_000_000) as u32)
                })
                .unwrap_or(range.end());
            let window_end = if range.end() > research_end {
                research_end
            } else {
                range.end()
            };
            (
                base_dataset,
                base_columns,
                derived_dataset,
                asof_columns,
                window_end,
            )
        };
        let universe_ref = universe_ref.map(str::to_string);
        let (universe_mask, universe_selection) = match &universe_ref {
            None => (None, None),
            Some(name) => {
                let hooks = self.tushare_hooks().ok_or_else(|| LabError::Universe {
                    detail: format!(
                        "universe {name:?} requires a Tushare PIT universe lake (AlfarsLab.from_config)"
                    ),
                })?;
                let days = {
                    let env = self.data_env.as_ref().ok_or_else(|| {
                        LabError::Internal(
                            "FactorRun data refs injection requires a config-assembled data \
                             environment (from_config)"
                                .into(),
                        )
                    })?;
                    if !env.env.symbols_ordered().is_empty() {
                        return Err(LabError::Universe {
                            detail: format!(
                                "universe={name:?} requires an EMPTY [instrument] declaration \
                                 (whole-table supply); a static subset supply double-pins the \
                                 axis (cr-066)"
                            ),
                        });
                    }
                    let calendar = env.env.bound_calendar().map_err(|e| {
                        LabError::Internal(format!(
                            "universe injection requires the BoundCalendar: {e:?}"
                        ))
                    })?;
                    let window = DateRange::new(range.start(), window_end)
                        .ok_or_else(|| LabError::Internal("injection window start > end".into()))?;
                    calendar
                        .semantics()
                        .trading_days_in(window)
                        .iter()
                        .map(|day| {
                            Date::try_from(*day).map_err(|e| {
                                LabError::Internal(format!("invalid trading date: {e}"))
                            })
                        })
                        .collect::<Result<Vec<_>, _>>()?
                };
                let store = self.checkpoint_store();
                let cutoff = self.cutoff;
                let max_threads = self.budget_max_threads;
                let env_mut = self.data_env.as_mut().ok_or_else(|| {
                    LabError::Internal(
                        "FactorRun data refs injection requires a config-assembled data \
                         environment (from_config)"
                            .into(),
                    )
                })?;
                let (mask, sel, updated_cache) = hooks.resolve_pit_universe_mask(
                    env_mut,
                    &store,
                    cutoff,
                    name,
                    range.start(),
                    window_end,
                    &days,
                    max_threads,
                    self.participation_cache.as_ref(),
                )?;
                if let Some(cache) = updated_cache {
                    self.participation_cache = Some(cache);
                }
                (Some(mask), Some(sel))
            }
        };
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
        let start_str = format_ymd(range.start());
        let end_str = format_ymd(window_end);
        let mut inputs: Vec<FactorPoolInput> = Vec::new();
        for instrument in enumeration {
            if let Some(dataset) = &derived_dataset {
                inputs.push(FactorPoolInput {
                    pool: PoolRef {
                        dataset: dataset.clone(),
                        instrument: instrument.clone(),
                        window: (start_str.clone(), end_str.clone()),
                        columns: asof_columns.clone(),
                    },
                });
            }
            if let Some(dataset) = &base_dataset {
                inputs.push(FactorPoolInput {
                    pool: PoolRef {
                        dataset: dataset.clone(),
                        instrument,
                        window: (start_str.clone(), end_str.clone()),
                        columns: base_columns.clone(),
                    },
                });
            }
        }
        if inputs.is_empty() {
            return Err(LabError::Internal(
                "FactorRun data refs injection requires a non-empty instrument supply \
                 (declared [instrument] symbols or a non-empty universe union; cr-064/066)"
                    .into(),
            ));
        }
        let mask = universe_mask
            .map(|mask| {
                serde_json::from_value::<FactorUniverseMask>(mask).map_err(|error| {
                    LabError::Internal(format!(
                        "FactorRun data refs injection: universe mask encode failed: {error}"
                    ))
                })
            })
            .transpose()?;
        let selection = universe_selection
            .map(|selection| {
                serde_json::from_value::<FactorUniverseSelection>(selection).map_err(|error| {
                    LabError::Internal(format!(
                        "FactorRun data refs injection: universe selection encode failed: {error}"
                    ))
                })
            })
            .transpose()?;
        Ok(FactorDataRefs {
            direction: None,
            universe: universe_ref,
            mask,
            selection,
            max_task_allocation_bytes: None,
            inputs,
        })
    }

    pub(crate) fn data_range(&self) -> Option<DateRange> {
        self.data_range
    }

    pub(crate) fn epoch_load_error(&self) -> Option<&str> {
        self.epoch_load_error.as_deref()
    }

    #[cfg(test)]
    pub(crate) fn prod_window(&self) -> Option<DateRange> {
        self.prod_window
    }

    pub(crate) fn data_pool(&self) -> Option<&DataPool> {
        self.data_pool.as_ref()
    }

    pub(crate) fn staging_versions_mut(&mut self) -> &mut HashMap<String, Vec<String>> {
        &mut self.staging_versions
    }

    pub(crate) fn approved(&self) -> &HashMap<String, Vec<String>> {
        &self.approved
    }

    pub(crate) fn approved_mut(&mut self) -> &mut HashMap<String, Vec<String>> {
        &mut self.approved
    }

    pub(crate) fn last_deployed(&self) -> Option<&(String, String, String)> {
        self.last_deployed.as_ref()
    }

    pub(crate) fn set_last_deployed(&mut self, deployed: Option<(String, String, String)>) {
        self.last_deployed = deployed;
    }

    pub(crate) fn participation_cache(&self) -> Option<&CachedParticipationMask> {
        self.participation_cache.as_ref()
    }

    pub(crate) fn set_participation_cache(&mut self, cache: Option<CachedParticipationMask>) {
        self.participation_cache = cache;
    }

    pub(crate) fn market_cache(&self) -> Option<&SessionCachedMarket> {
        self.market_cache.as_ref()
    }

    pub(crate) fn set_market_cache(&mut self, cache: Option<SessionCachedMarket>) {
        self.market_cache = cache;
    }

    pub(crate) fn postprocess_cache(&self) -> Option<&SessionCachedPostprocess> {
        self.postprocess_cache.as_ref()
    }

    pub(crate) fn set_postprocess_cache(&mut self, cache: Option<SessionCachedPostprocess>) {
        self.postprocess_cache = cache;
    }

    pub(crate) fn source_digest_cache(&self) -> &SessionSourceDigestCache {
        &self.source_digest_cache
    }

    pub(crate) fn source_digest_cache_mut(&mut self) -> &mut SessionSourceDigestCache {
        &mut self.source_digest_cache
    }

    pub(crate) fn has_field_universe(&self, name: &str) -> bool {
        self.field_universes.contains_key(name)
    }

    pub(crate) fn now(&mut self) -> Timestamp {
        self.clock.now()
    }

    pub(crate) fn append_ritual(
        &mut self,
        label: &str,
        kind: &AuditEventKind,
    ) -> Result<(), LabError> {
        self.audit
            .append(kind, "lab", &AuditPayload::Other(label.to_string()))
            .map(|_| ())
            .map_err(|e| LabError::Internal(format!("audit append failed: {e}")))
    }

    pub(crate) fn append_and_archive(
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

    pub(crate) fn push_telemetry(
        &mut self,
        kind: TelemetryKind,
        metric: &str,
        value: f64,
        at: Timestamp,
    ) {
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

    pub(crate) fn ensure_role(&self, allowed: &str) -> Result<(), LabError> {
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
            _ => Ok(()),
        }
    }

    pub(crate) fn writer_role(&self) -> String {
        self.role
            .clone()
            .or_else(|| self.profile.clone())
            .unwrap_or_else(|| "research".to_string())
    }

    pub(crate) fn memory_persistence(
        &self,
        operation: &'static str,
    ) -> Result<&PersistenceStore, LabError> {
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

    // -----------------------------------------------------------------------
    // Core public session caches, budgets, handles & catalog
    // -----------------------------------------------------------------------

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
    pub fn data_env(&self) -> Option<&LabDataEnv> {
        self.data_env.as_ref()
    }

    #[doc(hidden)]
    pub fn data_env_mut(&mut self) -> Option<&mut LabDataEnv> {
        self.data_env.as_mut()
    }

    pub fn checkpoint_store(&self) -> CheckpointStore {
        if let Some(store) = &self.scheduler_checkpoint_store {
            return CheckpointStore::from_research_local(store);
        }
        self.persistence.checkpoint_store()
    }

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

    #[doc(hidden)]
    pub fn research_ctx(&self) -> Option<ResearchCtx> {
        self.cutoff
            .map(|dt| ResearchCtx::new(ResearchCutoff::at(dt), self.generation))
    }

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

    pub fn gate(&self, request: &GateRequest) -> GateReport {
        self.gate_with(request, false)
    }

    pub(crate) fn gate_with(&self, request: &GateRequest, datasync_only: bool) -> GateReport {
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
        let ctx = GateCtx {
            research_ctx: self.research_ctx(),
            data_range: self.data_range,
            datasync_only,
            persistence,
            at: self.clock.now(),
            epoch_error: self.epoch_load_error.as_deref(),
        };
        crate::gates::evaluate(request, &ctx)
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

    pub(crate) fn store_release(
        &self,
        release_id: &str,
        record: &DeploymentRecord,
    ) -> Result<(), LabError> {
        let json = serde_json::to_vec(record)
            .map_err(|e| LabError::Internal(format!("deployment record serialize failed: {e}")))?;
        self.checkpoint_store()
            .save(&Checkpoint::new(format!("lab.release.{release_id}")), &json)
            .map_err(|e| LabError::Internal(format!("deployment record persist failed: {e}")))
    }

    pub(crate) fn load_release(&self, release_id: &str) -> Result<DeploymentRecord, LabError> {
        let bytes = self
            .checkpoint_store()
            .load(&Checkpoint::new(format!("lab.release.{release_id}")))
            .map_err(|_| LabError::TaskNotFound)?;
        serde_json::from_slice(&bytes)
            .map_err(|e| LabError::Internal(format!("deployment record deserialize failed: {e}")))
    }

    pub fn bind_data_pool(&mut self, pool: DataPool) {
        self.data_pool = Some(pool);
    }

    pub fn bind_data_env(&mut self, data_env: alfars_data::AssembledDataEnv) {
        self.data_env = Some(LabDataEnv::new(data_env));
    }

    pub fn bind_profile(&mut self, profile: &str, role: Option<&str>) {
        self.profile = Some(profile.to_string());
        self.role = role.map(|r| r.to_string());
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
        let checks = crate::ops::watchdog_checks(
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

    pub fn set_cutoff(&mut self, dt: Timestamp) -> Result<ResearchCtx, LabError> {
        self.ensure_open()?;
        if let Some(e) = &self.epoch_load_error {
            return Err(LabError::Internal(format!(
                "research epoch metadata corrupt: {e}"
            )));
        }
        if self.cutoff == Some(dt) {
            self.append_ritual(
                &format!("set_cutoff_same:{}:gen{}", dt.0, self.generation),
                &AuditEventKind::ParamChange,
            )?;
            return Ok(ResearchCtx::new(ResearchCutoff::at(dt), self.generation));
        }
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

    pub fn set_data_range(&mut self, range: DateRange) -> Result<(), LabError> {
        self.ensure_open()?;
        if let Some(e) = &self.epoch_load_error {
            return Err(LabError::Internal(format!(
                "research epoch metadata corrupt: {e}"
            )));
        }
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

    pub fn set_universe(&mut self, filter: Option<String>) -> Result<(), LabError> {
        self.ensure_open()?;
        self.universe = filter.clone();
        match self.data_env.as_mut() {
            Some(env) => env.set_universe(filter.clone())?,
            None => {
                if let Some(f) = filter.clone() {
                    parse_universe_filter(&f, &[])?;
                }
            }
        }
        self.append_ritual(
            &format!("set_universe:{:?}", filter),
            &AuditEventKind::ParamChange,
        )
    }

    pub fn universe(&self) -> Option<String> {
        self.universe.clone()
    }

    pub fn epoch_snapshot(&self) -> Option<(Timestamp, u32)> {
        self.cutoff.map(|dt| (dt, self.generation))
    }

    pub fn research_as_of(&self) -> Result<Option<Timestamp>, LabError> {
        self.research_ctx()
            .map(research_panel_query)
            .transpose()
            .map(|opt| opt.map(|(as_of, _)| as_of))
    }

    pub fn define_field_universe(&mut self, name: &str, mask_expr: &str) -> Result<(), LabError> {
        self.define_universe_spec(name, mask_expr, None)
    }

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

    pub fn field_universe_def(&self, name: &str) -> Option<&DynamicUniverseDef> {
        self.field_universes.get(name)
    }

    pub fn field_universe_chain(&self, name: &str) -> Option<Vec<DynamicUniverseDef>> {
        let mut chain = Vec::new();
        let mut cursor = Some(name);
        let mut seen = HashSet::new();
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

    pub fn bound_calendar_lineage(&self) -> Option<PanelCalendarLineage> {
        self.data_env
            .as_ref()
            .and_then(|env| env.env.bound_calendar().ok())
            .map(|cal| cal.lineage().clone())
    }

    pub fn set_static_calendar_days(&mut self, days: Option<Arc<[i32]>>) {
        self.static_calendar_days = days;
    }

    pub fn full_trading_calendar_days(&self) -> Option<Arc<[i32]>> {
        if let Some(ref days) = self.static_calendar_days
            && !days.is_empty()
        {
            return Some(Arc::clone(days));
        }
        self.data_env
            .as_ref()
            .and_then(|env| env.env.bound_calendar().ok())
            .and_then(|cal| bound_calendar_epoch_days(&cal))
            .filter(|days| !days.is_empty())
    }

    // -----------------------------------------------------------------------
    // Curated static factor catalog & Barra daily style delegations
    // -----------------------------------------------------------------------

    pub fn factor_catalog(&self, readiness: Option<&str>) -> Result<LibraryCatalog, LabError> {
        crate::factor_library::factor_catalog(readiness)
    }

    pub fn factor_definition(&self, id: &str) -> Result<LibraryDefinition, LabError> {
        crate::factor_library::factor_definition(id)
    }

    pub fn daily_style_exposures_many(
        &mut self,
        universe_name: &str,
        rebalance_at: &[Timestamp],
        declaration: &DailyStyleDeclaration,
        max_task_allocation_bytes: usize,
    ) -> Result<Vec<DailyStyleReport>, LabError> {
        let ctx = check_daily_styles_preconditions(
            self.epoch_load_error.as_deref(),
            self.prod_window,
            self.research_ctx(),
        )?;
        let hooks = self.tushare_hooks().ok_or_else(|| {
            if self.field_universes.contains_key(universe_name) {
                LabError::Universe {
                    detail: format!(
                        "daily_styles requires A-share Tushare Barra fields (circ_mv, sw_l1, daily_basic) which are not defined on dynamic field universe {universe_name:?}; pass asset-agnostic styles=[...] directly to lab.opt.optimize(...)"
                    ),
                }
            } else {
                LabError::Internal("daily styles require a configured Tushare Data lake".into())
            }
        })?;
        let is_field = self.field_universes.contains_key(universe_name);
        let store = self.checkpoint_store();
        let data = self
            .data_env
            .as_mut()
            .ok_or_else(|| LabError::Internal("daily styles require configured Data".into()))?;
        hooks.daily_style_exposures_many(
            data,
            &store,
            ctx,
            universe_name,
            is_field,
            rebalance_at,
            declaration,
            max_task_allocation_bytes,
        )
    }

    pub fn daily_style_exposures(
        &mut self,
        universe_name: &str,
        rebalance_at: Timestamp,
        declaration: &DailyStyleDeclaration,
        max_task_allocation_bytes: usize,
    ) -> Result<DailyStyleReport, LabError> {
        let ctx = check_daily_styles_preconditions(
            self.epoch_load_error.as_deref(),
            self.prod_window,
            self.research_ctx(),
        )?;
        let hooks = self.tushare_hooks().ok_or_else(|| {
            if self.field_universes.contains_key(universe_name) {
                LabError::Universe {
                    detail: format!(
                        "daily_styles requires A-share Tushare Barra fields (circ_mv, sw_l1, daily_basic) which are not defined on dynamic field universe {universe_name:?}; pass asset-agnostic styles=[...] directly to lab.opt.optimize(...)"
                    ),
                }
            } else {
                LabError::Internal("daily styles require a configured Tushare Data lake".into())
            }
        })?;
        let is_field = self.field_universes.contains_key(universe_name);
        let store = self.checkpoint_store();
        let data = self
            .data_env
            .as_mut()
            .ok_or_else(|| LabError::Internal("daily styles require configured Data".into()))?;
        hooks.daily_style_exposures(
            data,
            &store,
            ctx,
            universe_name,
            is_field,
            rebalance_at,
            declaration,
            max_task_allocation_bytes,
        )
    }

    pub fn pure_style_portfolios(
        &mut self,
        universe_name: &str,
        rebalance_at: Timestamp,
        declaration: &DailyStyleDeclaration,
        max_task_allocation_bytes: usize,
    ) -> Result<PureStylePortfolioReport, LabError> {
        let ctx = check_daily_styles_preconditions(
            self.epoch_load_error.as_deref(),
            self.prod_window,
            self.research_ctx(),
        )?;
        let hooks = self.tushare_hooks().ok_or_else(|| {
            if self.field_universes.contains_key(universe_name) {
                LabError::Universe {
                    detail: format!(
                        "daily_styles requires A-share Tushare Barra fields (circ_mv, sw_l1, daily_basic) which are not defined on dynamic field universe {universe_name:?}; pass asset-agnostic styles=[...] directly to lab.opt.optimize(...)"
                    ),
                }
            } else {
                LabError::Internal("daily styles require a configured Tushare Data lake".into())
            }
        })?;
        let is_field = self.field_universes.contains_key(universe_name);
        let store = self.checkpoint_store();
        let data = self
            .data_env
            .as_mut()
            .ok_or_else(|| LabError::Internal("daily styles require configured Data".into()))?;
        hooks.pure_style_portfolios(
            data,
            &store,
            ctx,
            universe_name,
            is_field,
            rebalance_at,
            declaration,
            max_task_allocation_bytes,
        )
    }

    // -----------------------------------------------------------------------
    // Trial ledger & declarative warehouse session bindings
    // -----------------------------------------------------------------------

    pub fn set_trial_ledger(&mut self, config: TrialLedgerConfig) -> Result<(), LabError> {
        self.ensure_open()?;
        if config.mode == TrialLedgerMode::Off {
            self.trial_ledger = None;
            return Ok(());
        }
        let ledger = TrialLedger::new(config)?;
        self.trial_ledger = Some(ledger);
        Ok(())
    }

    pub fn clear_trial_ledger(&mut self) {
        self.trial_ledger = None;
    }

    pub fn trial_ledger(&self) -> Option<&TrialLedger> {
        self.trial_ledger.as_ref()
    }

    pub fn trial_ledger_mode(&self) -> TrialLedgerMode {
        self.trial_ledger
            .as_ref()
            .map_or(TrialLedgerMode::Off, |l| l.mode())
    }

    pub fn record_factor_trial(&self, record: FactorTrialRecord) -> Result<bool, LabError> {
        self.ensure_open()?;
        match self.trial_ledger.as_ref() {
            Some(ledger) => ledger.record_factor_trial(record),
            None => Ok(false),
        }
    }

    pub fn query_factor_ledger(
        &self,
        scope: &TrialScopeKey,
    ) -> Result<FactorLedgerSummary, LabError> {
        self.ensure_open()?;
        if scope.split_role == TrialSplitRole::Test {
            return Err(LabError::Lookahead {
                detail: "OOS firewall: query_factor_ledger forbids TrialSplitRole::Test".into(),
            });
        }
        match self.trial_ledger.as_ref() {
            Some(ledger) => ledger.query_factor_ledger(scope),
            None => Ok(FactorLedgerSummary {
                m_cum: 0,
                entries: Vec::new(),
            }),
        }
    }

    pub fn record_strategy_trial(&self, record: StrategyTrialRecord) -> Result<bool, LabError> {
        self.ensure_open()?;
        match self.trial_ledger.as_ref() {
            Some(ledger) => ledger.record_strategy_trial(record),
            None => Ok(false),
        }
    }

    pub fn query_strategy_ledger(
        &self,
        scope: &TrialScopeKey,
    ) -> Result<StrategyLedgerSummary, LabError> {
        self.ensure_open()?;
        if scope.split_role == TrialSplitRole::Test {
            return Err(LabError::Lookahead {
                detail: "OOS firewall: query_strategy_ledger forbids TrialSplitRole::Test".into(),
            });
        }
        match self.trial_ledger.as_ref() {
            Some(ledger) => ledger.query_strategy_ledger(scope),
            None => Ok(StrategyLedgerSummary {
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

    pub fn record_test_unseal(&self, record: TestUnsealRecord) -> Result<bool, LabError> {
        self.ensure_open()?;
        match self.trial_ledger.as_ref() {
            Some(ledger) => ledger.record_test_unseal(record),
            None => Ok(false),
        }
    }

    pub fn query_test_unseals(&self, asset_class: &str) -> Result<TestUnsealSummary, LabError> {
        self.ensure_open()?;
        match self.trial_ledger.as_ref() {
            Some(ledger) => ledger.query_test_unseals(asset_class),
            None => Ok(TestUnsealSummary {
                n_test_unseals: 0,
                entries: Vec::new(),
            }),
        }
    }

    pub fn set_declarative_factor_warehouse(
        &mut self,
        config: DeclarativeWarehouseConfig,
    ) -> Result<(), LabError> {
        self.ensure_open()?;
        let warehouse = DeclarativeFactorWarehouse::new(config)?;
        self.declarative_factor_warehouse = Some(warehouse);
        Ok(())
    }

    pub fn clear_declarative_factor_warehouse(&mut self) {
        self.declarative_factor_warehouse = None;
    }

    pub fn declarative_factor_warehouse(&self) -> Option<&DeclarativeFactorWarehouse> {
        self.declarative_factor_warehouse.as_ref()
    }

    pub(crate) fn set_cutoff_raw_internal(&mut self, cutoff: Option<Timestamp>) {
        if self.cutoff != cutoff {
            self.cutoff = cutoff;
            self.clear_session_caches();
        }
    }

    pub(crate) fn restore_epoch_and_persist(
        &mut self,
        cutoff: Timestamp,
        generation: u32,
    ) -> Result<(), LabError> {
        self.cutoff = Some(cutoff);
        self.generation = generation;
        self.clear_session_caches();
        self.persist_epoch()
    }

    pub(crate) fn set_data_range_raw_internal(&mut self, data_range: Option<DateRange>) {
        if self.data_range != data_range {
            self.data_range = data_range;
            self.clear_session_caches();
        }
    }

    // -----------------------------------------------------------------------
    // Pseudo-prod / production lane promotion
    // -----------------------------------------------------------------------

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

    pub fn enter_pseudo_prod(&self, water_start: Timestamp) -> PseudoProdCtx {
        PseudoProdCtx::starting_at(water_start)
    }
}
