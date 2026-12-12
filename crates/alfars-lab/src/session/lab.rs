//! Core `AlfarsLab` struct, constructors (`new`, `from_data_spec_direct`,
//! `from_parquet_direct`, `from_data_table`), and crate-internal accessors.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use alfars_audit::{AuditEngine, AuditEventKind, AuditPayload, SignerHandle};
use alfars_contracts::domain_ids::audit::ArchiveId;
use alfars_core::ids::{DataVersion, DatasetHandle, InstrumentId, SchemaVersion, StorageHandle};
use chrono::NaiveDate;

use alfars_core::time::{Clock, Date, DateRange, SystemClock, Timestamp};
use alfars_data::DataPool;
use alfars_data::panel::dataspec::{
    DataSpec, DataTable, InMemoryEnvMeta, InMemoryEnvOptions, TableSource, assemble_in_memory_env,
    left_join_sidecar_table, load_table_raw, naive_date_to_epoch_days, normalize_path,
};
use alfars_persistence::{
    PersistenceStore, ResearchLocalPersistenceConfig, ResearchLocalPersistenceStore,
};
use alfars_warehouse::FactorWarehouseStore;
use alfars_warehouse::declarative::DeclarativeFactorWarehouse;

use super::runtime::{TelemetryEvent, TelemetryKind};
use super::state::{
    CachedParticipationMask, DataSpecOrigin, DynamicUniverseDef, FactorRegistryValidatorFn,
    FactorRegistryValidatorSlot, InMemoryLabState, LabPersistence, LegacySessionSlots,
    SessionCachedMarket, SessionCachedPostprocess, SessionSourceDigestCache, TushareHooksSlot,
    TushareLegacyHooks, compute_effective_data_range,
};
use crate::data::data_env::{
    FactorDataRefs, FactorPoolInput, FactorUniverseMask, FactorUniverseSelection, LabDataEnv,
    PoolRef, format_ymd,
};
use crate::data::dataspec::{
    DirectLabOptions, SidecarJoinInput, cutoff_date_to_timestamp, data_err, materialize_data_spec,
    naive_date_to_core_date,
};
use crate::error::{LabError, ResearchBundleError};
use crate::governance::research_profile::FactorResearchProfile;
use crate::governance::trial_ledger::TrialLedger;

/// Metadata retained for direct in-memory `AlfarsLab` instances.
pub struct DirectLabBuildResult {
    pub lab: AlfarsLab,
    pub table: Arc<DataTable>,
    pub meta: InMemoryEnvMeta,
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
    pub(super) closed: bool,
    pub(super) clock: Box<dyn Clock>,
    pub(super) persistence: LabPersistence,
    pub(super) audit: AuditEngine,
    pub(super) cutoff: Option<Timestamp>,
    pub(super) generation: u32,
    pub(super) data_range: Option<DateRange>,
    pub(super) epoch_load_error: Option<String>,
    pub(super) universe: Option<String>,
    pub(super) telemetry: Vec<TelemetryEvent>,
    pub(super) data_pool: Option<DataPool>,
    pub(super) data_env: Option<LabDataEnv>,
    pub(super) profile: Option<String>,
    pub(super) role: Option<String>,
    pub(super) staging_versions: HashMap<String, Vec<String>>,
    pub(super) approved: HashMap<String, Vec<String>>,
    pub(super) last_deployed: Option<(String, String, String)>,
    pub(super) prod_window: Option<DateRange>,
    pub(super) scheduler_checkpoint_store: Option<ResearchLocalPersistenceStore>,
    pub(super) budget_max_bytes: Option<u64>,
    pub(super) budget_max_threads: Option<usize>,
    pub(super) participation_cache: Option<CachedParticipationMask>,
    pub market_cache: Option<SessionCachedMarket>,
    pub postprocess_cache: Option<SessionCachedPostprocess>,
    pub source_digest_cache: SessionSourceDigestCache,
    pub(super) field_universes: BTreeMap<String, DynamicUniverseDef>,
    pub(super) trial_ledger: Option<TrialLedger>,
    pub(super) declarative_factor_warehouse: Option<DeclarativeFactorWarehouse>,
    pub(super) factor_warehouse_store: Option<FactorWarehouseStore>,
    pub(super) factor_research_profile: Option<FactorResearchProfile>,
    pub(super) static_calendar_days: Option<Arc<[i32]>>,
    pub(super) in_memory_state: Option<InMemoryLabState>,
    pub(super) data_spec_origin: Option<DataSpecOrigin>,
    pub(super) legacy_slots: LegacySessionSlots,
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
        self.factor_warehouse_store = None;
        self.factor_research_profile = None;
        self.static_calendar_days = None;
        self.in_memory_state = None;
        self.data_spec_origin = None;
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
            factor_warehouse_store: None,
            factor_research_profile: None,
            static_calendar_days: None,
            in_memory_state: None,
            data_spec_origin: None,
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
            factor_warehouse_store: None,
            factor_research_profile: None,
            static_calendar_days: None,
            in_memory_state: None,
            data_spec_origin: None,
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

        let effective_data_range = compute_effective_data_range(
            &arc_table,
            &meta.physical_date_col,
            opts.data_range,
            opts.env_opts.cutoff,
        );

        if let Some((start, end)) = effective_data_range {
            let dr = DateRange::new(naive_date_to_core_date(start), naive_date_to_core_date(end))
                .ok_or_else(|| {
                LabError::Internal("effective data range is descending".into())
            })?;
            lab.set_data_range(dr)?;
        }

        let full_calendar_days = lab.full_trading_calendar_days();
        lab.set_in_memory_state(InMemoryLabState {
            table: Arc::clone(&arc_table),
            table_generation: 0,
            env_opts: opts.env_opts,
            physical_date_col: meta.physical_date_col.clone(),
            physical_symbol_col: meta.physical_symbol_col.clone(),
            full_calendar_days,
        });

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
        let full_cal = built.lab.full_trading_calendar_days();
        if let Some(st) = built.lab.in_memory_state.as_mut() {
            st.env_opts.calendar_dates = None;
            st.env_opts.precomputed_symbols = None;
            st.full_calendar_days = full_cal;
        }
        built.lab.data_spec_origin = Some(DataSpecOrigin {
            spec: spec.clone(),
            warmup_start,
            market: market.to_string(),
            scope: scope.to_string(),
        });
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
    pub(crate) fn test_data_env_slot_mut(&mut self) -> &mut Option<LabDataEnv> {
        &mut self.data_env
    }

    #[cfg(test)]
    pub(crate) fn test_cutoff_mut(&mut self) -> &mut Option<Timestamp> {
        &mut self.cutoff
    }

    #[cfg(test)]
    pub(crate) fn test_generation_mut(&mut self) -> &mut u32 {
        &mut self.generation
    }

    #[cfg(test)]
    pub(crate) fn test_data_range(&self) -> Option<DateRange> {
        self.data_range
    }

    #[cfg(test)]
    pub(crate) fn test_prod_window(&self) -> Option<DateRange> {
        self.prod_window
    }

    #[cfg(test)]
    pub(crate) fn test_into_persistence(self) -> LabPersistence {
        self.persistence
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

    pub fn data_range(&self) -> Option<DateRange> {
        self.data_range
    }

    pub(crate) fn epoch_load_error(&self) -> Option<&str> {
        self.epoch_load_error.as_deref()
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
}
