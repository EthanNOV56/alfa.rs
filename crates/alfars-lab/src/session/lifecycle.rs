//! `AlfarsLab` session cache management, PIT epoch/cutoff/window lifecycle,
//! operational gates/deploy/watchdog, dynamic universes, catalog/style hooks,
//! trial-ledger & declarative-warehouse binding, and pseudo-prod/prod modes.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;

use alfars_audit::{AuditEngine, AuditEventKind};
use alfars_contracts::domain_ids::audit::ArchiveId;
use alfars_contracts::domain_ids::distributed::DistributedResearchErrorCode;
use alfars_core::time::{
    DateRange, ProdCtx, PseudoProdCtx, ResearchCtx, ResearchCutoff, Timestamp, TradingDate,
};
use alfars_data::storage::sources::tushare::universe::{UniverseDefinition, UniverseError};
use alfars_data::{DataPool, PanelCalendarLineage};
use alfars_persistence::{
    Checkpoint, CheckpointStore, PersistenceError, PersistenceStore, ResearchLocalPersistenceStore,
};
use alfars_risk::{DailyStyleDeclaration, DailyStyleReport, PureStylePortfolioReport};
use alfars_warehouse::FactorWarehouseStore;
use alfars_warehouse::declarative::{DeclarativeFactorWarehouse, DeclarativeWarehouseConfig};

use super::gates::{CheckStatus, GateCtx, GateReport, GateRequest, GateVerdict, PreflightCheck};
use super::lab::AlfarsLab;
use super::runtime::{
    DeploymentRecord, IncidentProtocol, ReleasePlan, TelemetryEvent, TelemetryKind, WatchdogReport,
};
use super::state::{
    DynamicUniverseDef, EPOCH_KEY, LabEpoch, LabPersistence, PP_ACCEPTANCE_KEY, PitUniverseSummary,
    PpAcceptance,
};
use crate::data::data_env::{
    LabDataEnv, bound_calendar_epoch_days, parse_universe_filter, research_panel_query,
};
use crate::error::{LabError, ResearchBundleError};
use crate::factors::library::{LibraryCatalog, LibraryDefinition};
use crate::factors::postprocess_kernel::check_daily_styles_preconditions;
use crate::governance::research_profile::FactorResearchProfile;
use crate::governance::trial_ledger::{
    FactorBatchTrialOutcome, FactorLedgerSummary, FactorTrialRecord, StrategyBatchTrialInput,
    StrategyLedgerSummary, StrategyTrialRecord, TestUnsealRecord, TestUnsealSummary, TrialLedger,
    TrialLedgerConfig, TrialLedgerMode, TrialScopeKey, TrialSplitRole,
};

impl AlfarsLab {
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

    pub(crate) fn clear_session_caches(&mut self) {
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

    pub fn bind_factor_warehouse_store(
        &mut self,
        store: FactorWarehouseStore,
        profile: FactorResearchProfile,
    ) -> Result<(), LabError> {
        profile.validate()?;
        self.factor_warehouse_store = Some(store);
        self.factor_research_profile = Some(profile);
        Ok(())
    }

    pub fn factor_warehouse_store(&self) -> Option<&FactorWarehouseStore> {
        self.factor_warehouse_store.as_ref()
    }

    pub fn factor_research_profile(&self) -> Result<FactorResearchProfile, LabError> {
        self.factor_research_profile
            .clone()
            .ok_or_else(|| LabError::DistributedResearch {
                code: DistributedResearchErrorCode::NotFound,
                detail: "factor research profile is not bound".into(),
            })
    }

    pub fn load_universes(&self) -> Result<BTreeMap<String, UniverseDefinition>, LabError> {
        super::tushare_hooks::load_universes_from_store(self.checkpoint_store())
    }

    pub fn universe_err_map(error: UniverseError) -> LabError {
        super::tushare_hooks::universe_err(error)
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

    pub(super) fn load_epoch(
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
        super::gates::evaluate(request, &ctx)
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
        self.install_tushare_hooks(super::tushare_hooks::default_tushare_hooks());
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
        let checks = super::runtime::watchdog_checks(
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

    pub fn define_pit_universe(
        &mut self,
        name: &str,
        base_alias: &str,
        excludes: Vec<String>,
        liquidity: Option<String>,
    ) -> Result<PitUniverseSummary, LabError> {
        self.ensure_open()?;
        let hooks = self
            .tushare_hooks()
            .unwrap_or_else(super::tushare_hooks::default_tushare_hooks);
        let (summary, inserted) = hooks.define_pit_universe(
            self.data_env.as_ref(),
            &self.checkpoint_store(),
            self.research_ctx(),
            name,
            base_alias,
            excludes,
            liquidity,
        )?;
        if inserted {
            self.participation_cache = None;
        }
        if self.tushare_hooks().is_none() {
            self.install_tushare_hooks(hooks);
        }
        self.append_ritual(
            &format!("universe_define:{name}:{}", summary.base),
            &AuditEventKind::ParamChange,
        )?;
        Ok(summary)
    }

    pub fn resolve_outside_participation(
        &mut self,
        name: &str,
        dates: &[TradingDate],
        symbols: &[String],
        cutoff: Timestamp,
    ) -> Result<Vec<bool>, LabError> {
        self.ensure_open()?;
        let hooks = self
            .tushare_hooks()
            .unwrap_or_else(super::tushare_hooks::default_tushare_hooks);
        let (out, new_cache) = hooks.resolve_outside_participation(
            self.data_env.as_ref(),
            &self.checkpoint_store(),
            self.research_ctx(),
            self.participation_cache.as_ref(),
            self.budget_max_threads,
            name,
            dates,
            symbols,
            cutoff,
        )?;
        if let Some(cache) = new_cache {
            self.participation_cache = Some(cache);
        }
        Ok(out)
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

    /// Return all registered dynamic field universes in parent-before-child topological order.
    pub(crate) fn field_universes_topo_ordered(&self) -> Vec<DynamicUniverseDef> {
        let mut pending: Vec<&DynamicUniverseDef> = self.field_universes.values().collect();
        let mut emitted: HashSet<&str> = HashSet::with_capacity(pending.len());
        let mut ordered = Vec::with_capacity(pending.len());
        while !pending.is_empty() {
            let mut progressed = false;
            let mut next_pending = Vec::new();
            for def in pending {
                let ready = def
                    .parent
                    .as_deref()
                    .is_none_or(|p| emitted.contains(p) || !self.field_universes.contains_key(p));
                if ready {
                    emitted.insert(def.name.as_str());
                    ordered.push(def.clone());
                    progressed = true;
                } else {
                    next_pending.push(def);
                }
            }
            if !progressed {
                for def in next_pending {
                    ordered.push(def.clone());
                }
                break;
            }
            pending = next_pending;
        }
        ordered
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
        crate::factors::library::factor_catalog(readiness)
    }

    pub fn factor_definition(&self, id: &str) -> Result<LibraryDefinition, LabError> {
        crate::factors::library::factor_definition(id)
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

    /// Record a batch of Train factor screening outcomes into the active `TrialLedger`
    /// (when in `TrialLedgerMode::Record`) and query back cumulative `(bh_q, by_q)`
    /// per factor name.
    pub fn record_and_query_factor_batch_trials(
        &self,
        scope_window: (String, String),
        label_spec: &str,
        outcomes: &[FactorBatchTrialOutcome],
    ) -> Result<BTreeMap<String, (f64, f64)>, LabError> {
        self.ensure_open()?;
        if self.trial_ledger_mode() != TrialLedgerMode::Record || outcomes.is_empty() {
            return Ok(BTreeMap::new());
        }
        let recorded_at = chrono::Utc::now().to_rfc3339();
        for outcome in outcomes {
            let rec = FactorTrialRecord {
                dataset_fingerprint: "default".to_string(),
                eval_window: scope_window.clone(),
                label_spec: label_spec.to_string(),
                canonical_expr_ast_hash: outcome.expr_hash.clone(),
                factor_name: outcome.factor_name.clone(),
                mean_ic: outcome.mean_ic,
                hac_t: outcome.hac_t,
                p_value: outcome.p_value,
                recorded_at: recorded_at.clone(),
            };
            let _ = self.record_factor_trial(rec)?;
        }
        let asset_class = self
            .trial_ledger()
            .map_or("default", |l| l.config().asset_class.as_str())
            .to_string();
        let scope = TrialScopeKey {
            asset_class,
            split_role: TrialSplitRole::Train,
            window_start: scope_window.0,
            window_end: scope_window.1,
        };
        let summary = self.query_factor_ledger(&scope)?;
        let mut cum_fdr = BTreeMap::new();
        for outcome in outcomes {
            let matched = summary
                .entries
                .iter()
                .find(|e| {
                    e.record.canonical_expr_ast_hash == outcome.expr_hash
                        && e.record.label_spec == label_spec
                })
                .or_else(|| {
                    summary
                        .entries
                        .iter()
                        .find(|e| e.record.factor_name == outcome.factor_name)
                });
            if let Some(entry) = matched {
                cum_fdr.insert(outcome.factor_name.clone(), (entry.bh_q, entry.by_q));
            }
        }
        Ok(cum_fdr)
    }

    /// Record a batch of Val strategy backtests (computing `return_moments`) into the
    /// active `TrialLedger` (when in `TrialLedgerMode::Record`) and query back
    /// cumulative `(n_eff, cumulative_dsr)` per strategy name.
    pub fn record_and_query_strategy_batch_trials(
        &self,
        inputs: &[StrategyBatchTrialInput],
    ) -> Result<BTreeMap<String, (f64, f64)>, LabError> {
        self.ensure_open()?;
        if self.trial_ledger_mode() != TrialLedgerMode::Record || inputs.is_empty() {
            return Ok(BTreeMap::new());
        }
        let mut unique_windows: BTreeSet<(String, String)> = BTreeSet::new();
        let mut recorded_indices: Vec<usize> = Vec::with_capacity(inputs.len());
        let recorded_at = chrono::Utc::now().to_rfc3339();

        for (idx, item) in inputs.iter().enumerate() {
            if item.daily_dates.is_empty() || item.daily_dates.len() != item.daily_returns.len() {
                continue;
            }
            let n_obs = item.daily_returns.iter().filter(|v| v.is_finite()).count();
            let (skewness, excess_kurtosis) = if n_obs < 4 {
                (0.0, 0.0)
            } else {
                let (sk, kt) = alfars_diag::return_moments(&item.daily_returns);
                (
                    if sk.is_finite() { sk } else { 0.0 },
                    if kt.is_finite() { kt } else { 0.0 },
                )
            };
            let record = StrategyTrialRecord {
                dataset_fingerprint: "default".to_string(),
                eval_window: item.eval_window.clone(),
                pipeline_fingerprint: item.pipeline_fingerprint.clone(),
                exec_fingerprint: item.exec_fingerprint.clone(),
                strategy_name: item.strategy_name.clone(),
                sharpe_ann: item.sharpe_ann,
                skewness,
                excess_kurtosis,
                n_obs,
                daily_dates: item.daily_dates.clone(),
                daily_returns: item.daily_returns.clone(),
                recorded_at: recorded_at.clone(),
            };
            let _ = self.record_strategy_trial(record)?;
            unique_windows.insert(item.eval_window.clone());
            recorded_indices.push(idx);
        }

        let mut ledger_dsr = BTreeMap::new();
        if unique_windows.is_empty() {
            return Ok(ledger_dsr);
        }
        let asset_class = self
            .trial_ledger()
            .map_or("default", |l| l.config().asset_class.as_str())
            .to_string();
        for win in unique_windows {
            let scope = TrialScopeKey {
                asset_class: asset_class.clone(),
                split_role: TrialSplitRole::Val,
                window_start: win.0.clone(),
                window_end: win.1.clone(),
            };
            let summary = self.query_strategy_ledger(&scope)?;
            if summary.n_strategies == 0 {
                continue;
            }
            for &idx in &recorded_indices {
                let item = &inputs[idx];
                if item.eval_window != win {
                    continue;
                }
                let matched = summary
                    .entries
                    .iter()
                    .find(|e| {
                        e.record.pipeline_fingerprint == item.pipeline_fingerprint
                            && e.record.exec_fingerprint == item.exec_fingerprint
                    })
                    .or_else(|| {
                        summary
                            .entries
                            .iter()
                            .find(|e| e.record.strategy_name == item.strategy_name)
                    });
                if let Some(entry) = matched {
                    ledger_dsr.insert(
                        item.strategy_name.clone(),
                        (summary.n_eff, entry.cumulative_dsr),
                    );
                }
            }
        }
        Ok(ledger_dsr)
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

    pub(crate) fn load_pp_acceptance(&self) -> Result<Option<PpAcceptance>, LabError> {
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
