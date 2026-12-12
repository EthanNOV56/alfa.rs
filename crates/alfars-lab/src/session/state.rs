//! Core session state types, caches, `LegacySessionSlots`, and
//! dependency-inverted `TushareLegacyHooks`.

use std::any::{Any, TypeId};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use alfars_core::ids::InstrumentId;
use alfars_core::time::{Date, DateRange, ResearchCtx, Timestamp, TradingDate};
use alfars_data::panel::dataspec::{
    DataSpec, DataTable, InMemoryEnvOptions, epoch_days_to_naive_date, naive_date_to_epoch_days,
};
use alfars_persistence::{CheckpointStore, PersistenceStore, ResearchLocalPersistenceStore};
use alfars_risk::{DailyStyleDeclaration, DailyStyleReport, PureStylePortfolioReport};
use chrono::NaiveDate;

use crate::data::data_env::LabDataEnv;
use crate::data::panel_lineage::MarketRolePanel;
use crate::error::LabError;

/// Checkpoint key of the persisted research epoch record.
pub(crate) const EPOCH_KEY: &str = "lab.epoch";
/// Checkpoint key of the persisted pseudo-prod acceptance record.
pub(super) const PP_ACCEPTANCE_KEY: &str = "lab.pp_acceptance";

#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct LabEpoch {
    pub(super) cutoff: Option<(u64, u32)>,
    pub(super) data_range: Option<DateRange>,
}

#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct PpAcceptance {
    pub(crate) cutoff_micros: u64,
    pub(crate) generation: u32,
    pub(crate) data_version: String,
    pub(crate) git_hash: String,
    pub(crate) eval_start_days: u32,
    pub(crate) eval_end_days: u32,
}

/// Summary metadata for a persisted PIT universe definition returned by
/// [`AlfarsLab::define_pit_universe`](super::AlfarsLab::define_pit_universe).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PitUniverseSummary {
    pub name: String,
    pub base_alias: String,
    pub base: String,
    pub excludes: Vec<String>,
    pub axis_fingerprint: String,
}

/// Declarative dynamic per-(date, symbol) PIT universe definition (`AF-034`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DynamicUniverseDef {
    pub name: String,
    pub expr: String,
    pub parent: Option<String>,
}

/// Retained in-memory `DataTable` + environment options owned by direct-booted
/// `AlfarsLab` sessions (`from_parquet_direct`, `from_data_table`, `from_data_spec_direct`).
#[derive(Clone)]
pub struct InMemoryLabState {
    pub table: Arc<DataTable>,
    pub table_generation: u64,
    pub env_opts: InMemoryEnvOptions,
    pub physical_date_col: String,
    pub physical_symbol_col: Option<String>,
    /// Full static exchange trading calendar (sorted epoch-days) retained across
    /// truncation so `cal_trading_days_between` resolves post-cutoff maturity dates (`AF-066`).
    pub full_calendar_days: Option<Arc<[i32]>>,
}

/// Pure-Rust `DataSpec` origin metadata retained by `AlfarsLab::from_data_spec_direct`
/// so physical truncation re-materializes PIT joins cleanly from scratch at `t_star`.
#[derive(Clone)]
pub(crate) struct DataSpecOrigin {
    pub(crate) spec: DataSpec,
    pub(crate) warmup_start: Option<NaiveDate>,
    pub(crate) market: String,
    pub(crate) scope: String,
}

/// Physically filter an in-memory `DataTable` to rows with `warmup_start <= date <= cutoff`.
pub fn filter_table_by_date_bounds(
    table: DataTable,
    date_col: &str,
    warmup_start: Option<NaiveDate>,
    cutoff: Option<NaiveDate>,
) -> DataTable {
    if table.is_empty() || (warmup_start.is_none() && cutoff.is_none()) {
        return table;
    }
    let Some(col) = table.column(date_col) else {
        return table;
    };
    let (days, valid) = col.to_date32();
    let lo = warmup_start.map(naive_date_to_epoch_days);
    let hi = cutoff.map(naive_date_to_epoch_days);
    let mut all_keep = true;
    let mut keep = Vec::with_capacity(days.len());
    for (&day, &is_valid) in days.iter().zip(valid.iter()) {
        let ok = is_valid != 0 && lo.is_none_or(|m| day >= m) && hi.is_none_or(|c| day <= c);
        if !ok {
            all_keep = false;
        }
        keep.push(ok);
    }
    if all_keep {
        table
    } else {
        table.filter_mask(&keep)
    }
}

/// Compute the effective/clamped `(start, end)` data range for an in-memory `DataTable`
/// (`AF-140` / `AF-141`).
pub(crate) fn compute_effective_data_range(
    table: &DataTable,
    physical_date_col: &str,
    requested: Option<(NaiveDate, NaiveDate)>,
    cutoff: Option<NaiveDate>,
) -> Option<(NaiveDate, NaiveDate)> {
    let (first_avail, last_avail): (Option<NaiveDate>, Option<NaiveDate>) =
        if let Some(date_col) = table.column(physical_date_col) {
            let (days, valid) = date_col.to_date32();
            let cutoff_day = cutoff.map(naive_date_to_epoch_days);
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
                min_d.and_then(epoch_days_to_naive_date),
                max_d.and_then(epoch_days_to_naive_date),
            )
        } else {
            (None, None)
        };

    match requested {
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
    }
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

    #[allow(
        clippy::too_many_arguments,
        reason = "PIT universe definition hook passes session context and validation args"
    )]
    fn define_pit_universe(
        &self,
        env: Option<&LabDataEnv>,
        checkpoint_store: &CheckpointStore,
        ctx: Option<ResearchCtx>,
        name: &str,
        base_alias: &str,
        excludes: Vec<String>,
        liquidity: Option<String>,
    ) -> Result<(PitUniverseSummary, bool), LabError>;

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
        reason = "Outside-participation hook passes session context, axes, cutoff, and cache handle"
    )]
    fn resolve_outside_participation(
        &self,
        env: Option<&LabDataEnv>,
        checkpoint_store: &CheckpointStore,
        ctx: Option<ResearchCtx>,
        cached: Option<&CachedParticipationMask>,
        max_threads: Option<usize>,
        name: &str,
        dates: &[TradingDate],
        symbols: &[String],
        cutoff: Timestamp,
    ) -> Result<(Vec<bool>, Option<CachedParticipationMask>), LabError>;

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

pub(super) struct TushareHooksSlot(pub(super) Arc<dyn TushareLegacyHooks>);

pub(super) type FactorRegistryValidatorFn =
    dyn Fn(&LegacySessionSlots, u64, &str, &str) -> Result<(), String> + Send + Sync;

pub(super) struct FactorRegistryValidatorSlot(pub(super) Arc<FactorRegistryValidatorFn>);

pub(crate) enum LabPersistence {
    Memory(PersistenceStore),
    ResearchLocal(ResearchLocalPersistenceStore),
}

impl LabPersistence {
    pub(super) fn checkpoint_store(&self) -> CheckpointStore {
        match self {
            Self::Memory(store) => CheckpointStore::new(store),
            Self::ResearchLocal(store) => CheckpointStore::from_research_local(store),
        }
    }
}
