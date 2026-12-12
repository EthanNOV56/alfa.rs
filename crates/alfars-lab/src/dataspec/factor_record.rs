//! Pure zero-legacy core data environment, on-demand column materialization,
//! market role panel loading, and `FactorValueRecord` wire/lineage carriers
//! (ADR-020 Stage 1a-ii).

use std::any::Any;
use std::collections::HashMap;
use std::sync::Arc;

use alfars_audit::{AuditEngine, AuditEventKind, AuditPayload};
use alfars_contracts::domain_ids::expr::FactorDirection;
use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::{DataVersion, DatasetHandle, InstrumentId, SchemaVersion};
use alfars_core::time::{
    CalendarKind, CalendarVersion, Date, DateRange, Frequency, ResearchCtx, ResearchCutoff,
    Timestamp, TradingDate, VisibilityCtx,
};
use alfars_data::{
    AdjustmentAnchor, AssembledDataEnv, BoundCalendar, ColumnSlice, DataError, DatasetRegistry,
    FieldName, InstrumentSymbol, Panel, PanelCalendarLineage, PanelCore, PanelInput,
    PanelInputLineage, PanelPriceBasis, PanelSpec, PanelVersion, PanelWire, Permission, Pool,
    PoolBase, PoolContract, PoolSnapshotVersion, QualityMark, SyncMode, SyncReceipt,
};
use alfars_expr::error::{FactorVersion, RevisionReason};
use alfars_expr::eval::FactorValue;
use alfars_expr::{CheckedExpr, OperatorRegistry};
use chrono::Datelike;

use crate::Sha256Hasher;
use crate::error::LabError;

const ON_DEMAND_SYNC_CHUNK_SESSIONS: usize = 20;

/// Format a core `Date` as `YYYYMMDD` integer (`0` if out of civil range).
pub fn date_to_ymd_i64(date: Date) -> i64 {
    chrono::NaiveDate::try_from(date)
        .map(|naive| {
            i64::from(naive.year()) * 10_000
                + i64::from(naive.month()) * 100
                + i64::from(naive.day())
        })
        .unwrap_or(0)
}

/// Format a core `Date` as ISO `YYYY-MM-DD`.
pub fn format_ymd(date: Date) -> String {
    chrono::NaiveDate::try_from(date)
        .map(|naive| naive.format("%Y-%m-%d").to_string())
        .unwrap_or_else(|_| format!("day-{}", date.days()))
}

/// Parse an ISO `YYYY-MM-DD` date into a core `Date`.
pub fn parse_date(s: &str) -> Result<Date, LabError> {
    let mut it = s.split('-');
    let year = it
        .next()
        .and_then(|v| v.parse::<i32>().ok())
        .ok_or_else(|| LabError::Internal(format!("invalid date '{s}'")))?;
    let month = it
        .next()
        .and_then(|v| v.parse::<u8>().ok())
        .ok_or_else(|| LabError::Internal(format!("invalid date '{s}'")))?;
    let day = it
        .next()
        .and_then(|v| v.parse::<u8>().ok())
        .ok_or_else(|| LabError::Internal(format!("invalid date '{s}'")))?;
    Date::from_civil(year, month, day)
        .ok_or_else(|| LabError::Internal(format!("invalid date '{s}'")))
}

/// Convert a `BoundCalendar`'s full trading-day axis into sorted epoch-days (`i32`)
/// for `cal_trading_days_between` (`AF-066`).
pub(crate) fn bound_calendar_epoch_days(calendar: &BoundCalendar) -> Option<Arc<[i32]>> {
    let range = DateRange::new(Date::from_days(0), Date::from_days(u32::MAX))?;
    let days = calendar.semantics().trading_days_in(range);
    if days.is_empty() {
        return None;
    }
    let vec: Vec<i32> = days.iter().map(|d| d.days() as i32).collect();
    Some(Arc::from(vec.into_boxed_slice()))
}

/// Crate-internal dependency-inverted provider decoupling `LabDataEnv` from
/// legacy `DailyFactorInputs` while preserving zero-copy panel assembly during
/// legacy factor onboarding execution.
pub(crate) trait OnboardingPanelProvider: Send + Sync {
    fn as_any(&self) -> &(dyn Any + Send + Sync);
    fn panel_for_spec(
        &self,
        env: &AssembledDataEnv,
        visibility: &VisibilityCtx,
        calendar: &BoundCalendar,
        spec: &PanelSpec,
        budget: Option<u64>,
    ) -> Result<Panel, DataError>;
}

/// Assembled data environment retained by `AlfarsLab`: holds `AssembledDataEnv`
/// and the long-lived `Pool` row face plus query-time universe state.
pub struct LabDataEnv {
    pub env: AssembledDataEnv,
    pub pool: Pool,
    pub universe: Option<String>,
    pub universe_symbols: Vec<String>,
    pub(crate) onboarding_inputs: Option<Arc<dyn OnboardingPanelProvider>>,
    pub onboarding_execution_window: Option<DateRange>,
    pub data_materialization_peak_bytes: Option<u64>,
}

/// Parse a universe filter into a symbol set (`symbol`, `code`, `asset_class`).
pub fn parse_universe_filter(
    filter: &str,
    symbols: &[InstrumentSymbol],
) -> Result<Vec<String>, LabError> {
    let f = filter.trim();
    if f.is_empty() {
        return Err(LabError::Internal(
            "universe filter must be non-empty".into(),
        ));
    }
    let mut out: Option<Vec<String>> = None;
    for cond in f.split(" and ") {
        let cond = cond.trim();
        if cond.is_empty() {
            return Err(LabError::Internal(
                "universe filter: empty condition".into(),
            ));
        }
        let parse_in = |cond: &str| -> Option<(String, Vec<String>)> {
            let (field, rest) = cond.split_once(" in ")?;
            let rest = rest.trim().strip_prefix('(')?.strip_suffix(')')?;
            let vals: Vec<String> = rest
                .split(',')
                .map(|v| v.trim().trim_matches('\'').to_string())
                .filter(|v| !v.is_empty())
                .collect();
            if vals.is_empty() {
                return None;
            }
            Some((field.trim().to_string(), vals))
        };
        let parse_eq = |cond: &str| -> Option<(String, String)> {
            let (field, rest) = cond.split_once('=')?;
            let v = rest.trim().trim_matches('\'');
            if v.is_empty() {
                return None;
            }
            Some((field.trim().to_string(), v.to_string()))
        };
        let these: Vec<String> = if let Some((field, vals)) = parse_in(cond) {
            match field.as_str() {
                "symbol" | "code" => vals,
                other => {
                    return Err(LabError::Internal(format!(
                        "universe filter: field {other:?} outside the symbol/code/asset_class \
                         vocabulary (dimension fields need the DEBT-076 supply channel)"
                    )));
                }
            }
        } else if let Some((field, val)) = parse_eq(cond) {
            match field.as_str() {
                "symbol" | "code" => vec![val],
                "asset_class" => symbols
                    .iter()
                    .filter(|s| format!("{:?}", s.asset_class).to_lowercase() == val.to_lowercase())
                    .map(|s| s.symbol.clone())
                    .collect(),
                other => {
                    return Err(LabError::Internal(format!(
                        "universe filter: field {other:?} outside the symbol/code/asset_class \
                         vocabulary (dimension fields need the DEBT-076 supply channel)"
                    )));
                }
            }
        } else {
            return Err(LabError::Internal(format!(
                "universe filter: unparseable condition {cond:?} (forms: `field in ('a','b')` \
                 or `field = 'x'`, AND-joined)"
            )));
        };
        out = Some(match out {
            None => these,
            Some(prev) => prev.into_iter().filter(|s| these.contains(s)).collect(),
        });
    }
    Ok(out.unwrap_or_default())
}

impl LabDataEnv {
    pub fn new(env: AssembledDataEnv) -> Self {
        let master = alfars_data::Master::new(&env.archive, &env.registry);
        let pool = env.pool(&master);
        Self {
            env,
            pool,
            universe: None,
            universe_symbols: Vec::new(),
            onboarding_inputs: None,
            onboarding_execution_window: None,
            data_materialization_peak_bytes: None,
        }
    }

    pub(crate) fn has_onboarding_inputs(&self) -> bool {
        self.onboarding_inputs.is_some()
    }

    pub(crate) fn onboarding_inputs_downcast<T: Any + Send + Sync>(&self) -> Option<&T> {
        self.onboarding_inputs
            .as_ref()
            .and_then(|provider| provider.as_any().downcast_ref::<T>())
    }

    pub(crate) fn set_onboarding_inputs(
        &mut self,
        provider: Option<Arc<dyn OnboardingPanelProvider>>,
    ) {
        self.onboarding_inputs = provider;
    }

    pub(crate) fn factor_panel(
        &self,
        visibility: &VisibilityCtx,
        calendar: &BoundCalendar,
        spec: &PanelSpec,
        budget: Option<u64>,
    ) -> Result<Panel, DataError> {
        if spec.frequency == Frequency::Q1 {
            if self.onboarding_inputs.is_some() {
                return Err(DataError::Internal {
                    reason: "a Q1 panel projection cannot consume daily onboarding inputs"
                        .to_string(),
                });
            }
            return alfars_data::panel::align::quarterly::assemble_q1_panel(
                &self.env, spec, visibility, calendar,
            );
        }
        if spec.frequency == Frequency::D1 {
            let derived = spec
                .inputs
                .iter()
                .filter(|input| self.env.registry.is_q1_asof(&input.dataset))
                .count();
            if derived > 0 {
                if derived != spec.inputs.len() {
                    return Err(DataError::Internal {
                        reason: "a mixed D1 PanelSpec cannot mix q1_asof and physical datasets; assemble and merge the two panels instead"
                            .to_string(),
                    });
                }
                if self.onboarding_inputs.is_some() {
                    return Err(DataError::Internal {
                        reason: "a q1_asof panel projection cannot consume daily onboarding inputs"
                            .to_string(),
                    });
                }
                return alfars_data::panel::align::quarterly::assemble_q1_asof_d1_panel(
                    &self.env, spec, visibility, calendar,
                );
            }
        }
        match &self.onboarding_inputs {
            Some(inputs) => inputs.panel_for_spec(&self.env, visibility, calendar, spec, budget),
            None => match budget {
                Some(bytes) => self.pool.panel_bounded(visibility, calendar, spec, bytes),
                None => self.pool.panel(visibility, calendar, spec),
            },
        }
    }

    pub fn set_universe(&mut self, filter: Option<String>) -> Result<(), LabError> {
        self.universe = filter.clone();
        self.universe_symbols = match filter {
            None => Vec::new(),
            Some(f) => parse_universe_filter(&f, &self.env.instruments)?,
        };
        Ok(())
    }
}

pub(crate) fn chunk_trading_days(
    days: &[Date],
    chunk_sessions: usize,
    whole: DateRange,
) -> Vec<DateRange> {
    if chunk_sessions == 0 || days.len() <= chunk_sessions {
        return vec![whole];
    }
    days.chunks(chunk_sessions)
        .filter_map(|chunk| {
            let first = *chunk.first()?;
            let last = *chunk.last()?;
            DateRange::new(first, last)
        })
        .collect()
}

pub fn sync_dataset(
    env: &mut LabDataEnv,
    dataset: &str,
    window: Option<DateRange>,
    mode: SyncMode,
) -> Result<(DatasetHandle, SyncReceipt), LabError> {
    sync_dataset_projected(env, dataset, window, mode, None, 1)
}

pub fn sync_dataset_projected(
    env: &mut LabDataEnv,
    dataset: &str,
    window: Option<DateRange>,
    mode: SyncMode,
    projected_fields: Option<&[String]>,
    max_threads: usize,
) -> Result<(DatasetHandle, SyncReceipt), LabError> {
    let LabDataEnv { env, pool, .. } = env;
    let handle = env.registry.resolve(dataset).map_err(|e| {
        LabError::Internal(format!(
            "DataSync dataset {dataset:?} not registered: {e:?}"
        ))
    })?;
    let descriptor = env.registry.find(&handle).ok_or_else(|| {
        LabError::Internal(format!(
            "DataSync dataset {dataset:?} is a composite — composites materialize via stitch, not sync"
        ))
    })?;
    let source = descriptor.source;
    env.feed
        .sync_projected(
            pool,
            &source,
            &handle,
            mode,
            window,
            projected_fields,
            max_threads,
        )
        .map(|receipt| (handle, receipt))
        .map_err(|e| LabError::Internal(format!("DataSync sync failed for {dataset:?}: {e:?}")))
}

#[allow(
    clippy::too_many_arguments,
    reason = "on-demand projected column materializer threads env, window, columns, audit, and budgets"
)]
pub fn materialize_dataset_columns_on_demand(
    env: &mut LabDataEnv,
    dataset_name: &str,
    window: DateRange,
    required_columns: &[String],
    audit: Option<(&mut AuditEngine, &str)>,
    cap: Option<u64>,
    max_threads: Option<usize>,
) -> Result<(), LabError> {
    let handle = env.env.registry.resolve(dataset_name).map_err(|e| {
        LabError::Internal(format!(
            "projected materialization dataset {dataset_name:?} not registered: {e:?}"
        ))
    })?;
    if env.env.registry.find(&handle).is_none() {
        return Err(LabError::Internal(format!(
            "projected materialization requires physical dataset, got composite {dataset_name:?}"
        )));
    }
    let expected_dates: Vec<Date> = env
        .env
        .bound_calendar()
        .ok()
        .map(|cal| {
            cal.semantics()
                .trading_days_in(window)
                .iter()
                .copied()
                .filter_map(|day| Date::try_from(day).ok())
                .collect()
        })
        .unwrap_or_default();
    let has_version = env.env.archive.try_current_version(&handle).is_some();
    let missing_cols: Vec<String> = if expected_dates.is_empty() {
        if has_version {
            Vec::new()
        } else {
            required_columns.to_vec()
        }
    } else {
        required_columns
            .iter()
            .filter(|col| {
                !env.pool
                    .missing_dates_for_columns(&handle, &[(*col).clone()], &expected_dates)
                    .is_empty()
            })
            .cloned()
            .collect()
    };
    if missing_cols.is_empty() && has_version {
        return Ok(());
    }
    let cols_to_sync: Vec<String> = if missing_cols.is_empty() {
        required_columns.to_vec()
    } else {
        missing_cols
    };
    let missing_dates = if expected_dates.is_empty() {
        Vec::new()
    } else {
        env.pool
            .missing_dates_for_columns(&handle, &cols_to_sync, &expected_dates)
    };
    let started_unmaterialized = !has_version;
    let mut workers = crate::parallel::Workers::resolve(max_threads, true)?;
    let retained_start = env.pool.retained_data_bytes();
    if let Some(cap) = cap {
        if retained_start > cap {
            return Err(LabError::ResourceLimit {
                detail: format!(
                    "retained Data ({retained_start} bytes) already exceeds max_bytes ({cap})"
                ),
            });
        }
        let headroom = cap - retained_start;
        while workers.count() > 1 && workers.overhead()? > headroom / 4 {
            workers = workers.capped(workers.count() / 2);
        }
    }
    let per_day_transient = 6_000_u64.saturating_mul((cols_to_sync.len().max(1) as u64) * 40 + 256);
    let mut chunk_sessions = (workers.count() * 4).clamp(ON_DEMAND_SYNC_CHUNK_SESSIONS, 64);
    if let Some(cap) = cap {
        let headroom = cap.saturating_sub(retained_start);
        let max_sessions = (headroom / per_day_transient.saturating_mul(3).max(1)) as usize;
        chunk_sessions = chunk_sessions.min(max_sessions.max(1)).max(1);
    }
    let is_single_file_panel = env
        .env
        .registry
        .find(&handle)
        .is_some_and(|desc| env.env.feed.source_is_single_file_panel(&desc.source));
    let chunks: Vec<DateRange> = if missing_dates.is_empty() || is_single_file_panel {
        vec![window]
    } else {
        chunk_trading_days(&missing_dates, chunk_sessions, window)
    };
    let outcome = (|| -> Result<DataVersion, LabError> {
        let mut peak = 0_u64;
        let mut last_version: Option<DataVersion> = None;
        for chunk in &chunks {
            let before = env.pool.retained_data_bytes();
            let (_, receipt) = sync_dataset_projected(
                env,
                dataset_name,
                Some(*chunk),
                SyncMode::Incremental,
                Some(&cols_to_sync),
                workers.count(),
            )?;
            let after = env.pool.retained_data_bytes();
            let growth = after.saturating_sub(before);
            let estimate = after
                .saturating_add(growth.saturating_mul(2))
                .saturating_add(workers.overhead()?);
            peak = peak.max(estimate);
            if let Some(cap) = cap
                && estimate > cap
            {
                return Err(LabError::ResourceLimit {
                    detail: format!(
                        "projected Data materialization for {dataset_name:?} ({cols_to_sync:?}) needs at least {estimate} bytes (retained {after} + bounded {chunk_sessions}-session chunk transient); max_task_allocation_bytes is {cap}"
                    ),
                });
            }
            if !receipt.receipt.version.fingerprint.is_empty() {
                last_version = Some(receipt.receipt.version);
            }
        }
        let retained = env.pool.retained_data_bytes();
        let peak = peak.max(retained);
        env.data_materialization_peak_bytes =
            Some(env.data_materialization_peak_bytes.unwrap_or(0).max(peak));
        last_version
            .or_else(|| env.env.archive.try_current_version(&handle))
            .ok_or_else(|| {
                LabError::Internal(format!(
                    "projected materialization for {dataset_name:?} published no version"
                ))
            })
    })();
    match outcome {
        Ok(version) => {
            if let Some((audit_engine, task_id)) = audit {
                audit_materialization_key(audit_engine, task_id, dataset_name, window, &version)?;
            }
            Ok(())
        }
        Err(error) => {
            if started_unmaterialized && env.env.archive.try_current_version(&handle).is_some() {
                env.pool.clear_rows(&handle);
                let _ = env.env.archive.discard_dataset_versions(&handle);
            }
            Err(error)
        }
    }
}

pub(crate) fn audit_materialization_key(
    audit: &mut AuditEngine,
    task_id: &str,
    dataset: &str,
    window: DateRange,
    version: &DataVersion,
) -> Result<(), LabError> {
    audit
        .append(
            &AuditEventKind::DataConfigChange,
            "lab",
            &AuditPayload::Other(format!(
                "ondemand-materialize:{}:{}:{}..{}:{}",
                task_id,
                dataset,
                window.start().days(),
                window.end().days(),
                version.fingerprint
            )),
        )
        .map(|_| ())
        .map_err(|e| LabError::Internal(format!("audit append failed: {e}")))
}

pub(crate) fn data_resource_error(context: &str, error: DataError) -> LabError {
    match error {
        DataError::ResourceLimit { detail } => LabError::ResourceLimit {
            detail: format!("{context}: {detail}"),
        },
        other => LabError::Internal(format!("{context}: {other:?}")),
    }
}

/// Bind an exclusive research instant cutoff to the last representable inclusive
/// Panel `as_of` microsecond admitted by the research context.
pub(crate) fn research_panel_query(
    research_ctx: ResearchCtx,
) -> Result<(Timestamp, VisibilityCtx), LabError> {
    let query_micros = match research_ctx.cutoff() {
        ResearchCutoff::Instant(cutoff) => cutoff.micros().checked_sub(1).ok_or_else(|| {
            LabError::Internal(
                "research cutoff has no earlier representable Panel as_of instant".into(),
            )
        })?,
        ResearchCutoff::Date(cutoff) => cutoff
            .days()
            .checked_add(1)
            .and_then(|days| days.checked_mul(86_400_000_000))
            .and_then(|next_day| next_day.checked_sub(1))
            .ok_or_else(|| {
                LabError::Internal(
                    "research date cutoff has no representable Panel as_of instant".into(),
                )
            })?,
    };
    Ok((
        Timestamp::from_micros(query_micros),
        VisibilityCtx::Research(research_ctx),
    ))
}

/// Bind a share-exchange / termination catalog query to the last admitted
/// microsecond, preserving the run generation.
pub(crate) fn research_share_exchange_query(
    research_ctx: ResearchCtx,
) -> Result<(Timestamp, VisibilityCtx), LabError> {
    let (as_of, _) = research_panel_query(research_ctx)?;
    Ok((
        as_of,
        VisibilityCtx::Research(ResearchCtx::new(
            ResearchCutoff::Instant(as_of),
            research_ctx.generation(),
        )),
    ))
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PoolRef {
    pub dataset: String,
    pub instrument: String,
    pub window: (String, String),
    pub columns: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorPoolInput {
    pub pool: PoolRef,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorDataRefs {
    #[serde(default)]
    pub direction: Option<String>,
    #[serde(default)]
    pub universe: Option<String>,
    #[serde(default)]
    pub mask: Option<FactorUniverseMask>,
    #[serde(default)]
    pub selection: Option<FactorUniverseSelection>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_task_allocation_bytes: Option<u64>,
    pub inputs: Vec<FactorPoolInput>,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorUniverseSelection {
    pub resolved_base: String,
    pub sorted_excludes: Vec<String>,
    pub semantics: String,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorUniverseMask {
    pub fingerprint: String,
    pub days: Vec<String>,
    pub axis: Vec<String>,
    pub members: Vec<String>,
}

/// Core market-role panel returned by `factor_market_role` without exposing
/// `VersionedPanelInput` in core signatures.
#[derive(Debug, Clone)]
pub(crate) struct MarketRolePanel {
    pub(crate) core: PanelCore,
    pub(crate) version: FactorPanelLineage,
}

#[allow(
    clippy::too_many_arguments,
    reason = "market-role panel assembler threads env, calendar, context, axes, field, basis, and budget"
)]
pub(crate) fn factor_market_role(
    env: &mut LabDataEnv,
    calendar: &BoundCalendar,
    research_ctx: ResearchCtx,
    dates: &[TradingDate],
    instruments: &[InstrumentId],
    field: &str,
    basis: PanelPriceBasis,
    participation_fingerprint: Option<String>,
    methodology_version: &str,
    allocation_budget_bytes: u64,
) -> Result<MarketRolePanel, LabError> {
    let first = dates
        .first()
        .ok_or_else(|| LabError::Internal("factor backtest date axis is empty".into()))?;
    let last = dates
        .last()
        .ok_or_else(|| LabError::Internal("factor backtest date axis is empty".into()))?;
    let window = DateRange::new(
        Date::from_days(first.days() as u32),
        Date::from_days(last.days() as u32),
    )
    .ok_or_else(|| LabError::Internal("factor backtest market window invalid".into()))?;
    let dataset_name = env
        .env
        .market_input("CN", Frequency::D1)
        .map(|binding| binding.dataset().to_string())
        .or_else(|_| {
            env.env.routes.get("1d").cloned().ok_or_else(|| {
                LabError::Internal(
                    "market dataset binding missing (declare [[data.market_inputs]] or [data.routes] \"1d\")".into(),
                )
            })
        })?;
    let dataset = env.env.registry.resolve(&dataset_name).map_err(|error| {
        LabError::Internal(format!("factor backtest market dataset invalid: {error:?}"))
    })?;
    let mut fields = vec![FieldName::new(field)];
    if matches!(basis, PanelPriceBasis::BackwardAdjusted { .. }) {
        fields.push(FieldName::new("adj_factor"));
    }
    let panel_inputs = instruments
        .iter()
        .map(|instrument| PanelInput::new(dataset, *instrument, fields.clone()))
        .collect::<Vec<_>>();
    let (as_of, ctx) = research_panel_query(research_ctx)?;
    let spec = PanelSpec::try_new(
        &env.env.registry,
        &env.env.symbol_ids,
        "CN".into(),
        panel_inputs,
        vec![FieldName::new(field)],
        window,
        as_of,
        Frequency::D1,
        None,
        alfars_data::Usage::Research,
        basis,
    )
    .map_err(|error| LabError::Internal(format!("factor {field} panel spec invalid: {error:?}")))?;
    let panel = env
        .factor_panel(&ctx, calendar, &spec, Some(allocation_budget_bytes))
        .map_err(|mut error| {
            if let DataError::PriceUnavailable { reason } = &mut error {
                for id in instruments {
                    if let Some(sym) = env.env.symbol_ids.get(&id.as_u64()) {
                        let needle = format!("InstrumentId({})", id.as_u64());
                        if reason.contains(&needle) {
                            *reason = reason.replace(&needle, &format!("{sym} ({needle})"));
                        }
                    }
                }
            }
            data_resource_error(&format!("factor {field} panel assembly failed"), error)
        })?;
    if panel.dates() != dates || panel.instruments() != instruments {
        return Err(LabError::Internal(format!(
            "factor {field} panel axes do not match FactorRun"
        )));
    }
    let version = FactorPanelLineage::from_runtime(
        panel.version(),
        panel.dates(),
        panel.instruments(),
        &env.env.registry,
        "1d",
        participation_fingerprint,
        Some(methodology_version.into()),
    )
    .map_err(|error| {
        LabError::Internal(format!("factor {field} stable version failed: {error:?}"))
    })?;
    Ok(MarketRolePanel {
        core: panel.core().clone(),
        version,
    })
}

// ---------------------------------------------------------------------------
// Wire-Identical Core Lineage & `FactorValueRecord` (Zero Quarantined Imports)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedDataRevision {
    pub schema_major: u32,
    pub schema_minor: u32,
    pub fingerprint: String,
    pub created_at_micros: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedDataVersion {
    pub dataset: String,
    pub schema_major: u32,
    pub schema_minor: u32,
    pub fingerprint: String,
    pub created_at_micros: u64,
    pub predecessors: Vec<NamedDataRevision>,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedPanelInputLineage {
    pub instrument: u64,
    pub fields: Vec<String>,
    pub version: NamedDataVersion,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum StableUniverseVersion {
    Published { version: NamedDataVersion },
    ExplicitContract { fingerprint: String },
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StableCalendarLineage {
    pub source: String,
    pub market: String,
    pub kind: String,
    pub version: String,
    pub published_at_micros: u64,
    pub rule_schema: String,
    pub content_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum StablePriceBasis {
    Raw,
    BackwardAdjusted { anchor: String },
}

fn deserialize_present_json_object<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<serde_json::Value>, D::Error> {
    let val = <serde_json::Value as serde::Deserialize>::deserialize(deserializer)?;
    if val.is_null() {
        return Err(serde::de::Error::custom(
            "security_code_history must not be null when present",
        ));
    }
    Ok(Some(val))
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StablePanelVersion {
    pub schema_version: String,
    pub fields: Vec<String>,
    pub inputs: Vec<NamedPanelInputLineage>,
    pub as_of_micros: u64,
    pub calendar: StableCalendarLineage,
    pub universe: Option<StableUniverseVersion>,
    pub price_basis: StablePriceBasis,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_present_json_object"
    )]
    pub security_code_history: Option<serde_json::Value>,
    pub fingerprint: String,
}

/// Wire-identical mirror of `SourceRevision` for `FactorPanelLineage`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FactorSourceRevision {
    pub(crate) dataset_key: String,
    pub(crate) sequence: u64,
    #[serde(default)]
    pub(crate) predecessor_fingerprint: Option<String>,
    pub(crate) source_schema_major: u32,
    pub(crate) source_schema_minor: u32,
    pub(crate) created_at_micros: u64,
    pub(crate) content_fingerprint: String,
}

/// Wire-identical mirror of `SourceVersion` for `FactorPanelLineage`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FactorSourceVersion {
    pub(crate) role: String,
    pub(crate) current: FactorSourceRevision,
    pub(crate) predecessors: Vec<FactorSourceRevision>,
    pub(crate) lineage_fingerprint: String,
}

impl FactorSourceVersion {
    pub(crate) fn from_runtime(
        role: impl Into<String>,
        version: &DataVersion,
        registry: &DatasetRegistry,
    ) -> Result<Self, DataError> {
        let role = role.into();
        if role.trim().is_empty() {
            return Err(record_error("source role must be non-empty"));
        }
        let dataset_key = registry.panel_metadata(&version.dataset)?.name.to_string();
        let mut chain = Vec::new();
        let mut cursor = Some(version);
        while let Some(item) = cursor {
            if item.dataset != version.dataset {
                return Err(record_error("source predecessor chain crosses dataset"));
            }
            chain.push(item);
            cursor = item.supersedes.as_deref();
        }
        chain.reverse();
        let mut revisions: Vec<FactorSourceRevision> = Vec::with_capacity(chain.len());
        for (sequence, item) in chain.into_iter().enumerate() {
            revisions.push(FactorSourceRevision {
                dataset_key: dataset_key.clone(),
                sequence: sequence as u64,
                predecessor_fingerprint: sequence
                    .checked_sub(1)
                    .map(|previous| revisions[previous].content_fingerprint.clone()),
                source_schema_major: item.schema.major,
                source_schema_minor: item.schema.minor,
                created_at_micros: item.created_at.micros(),
                content_fingerprint: item.fingerprint.clone(),
            });
        }
        let current = revisions
            .pop()
            .ok_or_else(|| record_error("source version chain is empty"))?;
        let predecessors = revisions.into_iter().rev().collect::<Vec<_>>();
        let mut wire = Self {
            role,
            current,
            predecessors,
            lineage_fingerprint: String::new(),
        };
        wire.lineage_fingerprint =
            record_hash(&(wire.role.as_str(), &wire.current, &wire.predecessors))?;
        Ok(wire)
    }
}

/// Wire-identical mirror of `StableCalendarVersion`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FactorCalendarVersion {
    pub(crate) source_name: String,
    pub(crate) market: String,
    pub(crate) calendar_kind: String,
    pub(crate) version_code: String,
    pub(crate) published_at_micros: u64,
    pub(crate) rule_schema: String,
    pub(crate) content_fingerprint: String,
}

impl FactorCalendarVersion {
    pub(crate) fn from_lineage(lineage: &PanelCalendarLineage) -> Self {
        Self {
            source_name: lineage.source().to_string(),
            market: lineage.market().to_string(),
            calendar_kind: match lineage.kind() {
                CalendarKind::Trading => "trading",
                CalendarKind::Publication => "publication",
                CalendarKind::ConnectChannel => "connect_channel",
            }
            .to_string(),
            version_code: match lineage.version() {
                CalendarVersion::Official => "official",
                CalendarVersion::Forecast => "forecast",
            }
            .to_string(),
            published_at_micros: lineage.published_at().micros(),
            rule_schema: lineage.rule_schema().to_string(),
            content_fingerprint: lineage.content_fingerprint().to_string(),
        }
    }

    pub(crate) fn from_stable_calendar(cal: &StableCalendarLineage) -> Self {
        Self {
            source_name: cal.source.clone(),
            market: cal.market.clone(),
            calendar_kind: cal.kind.clone(),
            version_code: cal.version.clone(),
            published_at_micros: cal.published_at_micros,
            rule_schema: cal.rule_schema.clone(),
            content_fingerprint: cal.content_fingerprint.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum FactorUniverseVersion {
    Published { source: FactorSourceVersion },
    ExplicitContract { contract_fingerprint: String },
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum FactorPanelPriceBasis {
    Raw,
    BackwardAdjusted { anchor: String },
    UnitlessFactor,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FactorPanelInputVersion {
    pub(crate) instrument: InstrumentId,
    pub(crate) fields: Vec<String>,
    pub(crate) source: FactorSourceVersion,
}

/// Core wire-identical canonical panel lineage carrier decoupling core
/// `FactorValueRecord` from quarantined `StablePanelVersion`
/// while preserving byte-exact JSON serialization and deterministic fingerprints.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorPanelLineage {
    pub schema_version: String,
    pub market: String,
    pub frequency_code: String,
    pub fields: Vec<String>,
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub(crate) inputs: Vec<FactorPanelInputVersion>,
    pub as_of_micros: u64,
    pub(crate) calendar: FactorCalendarVersion,
    pub(crate) universe: Option<FactorUniverseVersion>,
    #[serde(default)]
    pub participation_fingerprint: Option<String>,
    pub(crate) price_basis: FactorPanelPriceBasis,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_present_json_object"
    )]
    pub security_code_history: Option<serde_json::Value>,
    #[serde(default)]
    pub methodology_version: Option<String>,
    pub fingerprint: String,
}

impl FactorPanelLineage {
    pub fn validate_code_history(&self) -> Result<(), DataError> {
        match (&self.security_code_history, self.schema_version.as_str()) {
            (None, "panel-version.v1" | "stable-panel-version.v1") => Ok(()),
            (Some(context), "panel-version.v2") => {
                let source_ok = context
                    .get("source_name")
                    .and_then(serde_json::Value::as_str)
                    == Some(self.calendar.source_name.as_str());
                let cutoff_ok = context
                    .get("run_cutoff_micros")
                    .and_then(serde_json::Value::as_u64)
                    == Some(self.as_of_micros);
                if !source_ok || !cutoff_ok {
                    return Err(record_error(
                        "stable panel code-history context/source/cutoff/axis mismatch",
                    ));
                }
                Ok(())
            }
            _ => Err(record_error(
                "stable panel schema/code-history context mismatch",
            )),
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors runtime panel version construction arguments exactly"
    )]
    pub fn from_runtime(
        version: &PanelVersion,
        dates: &[TradingDate],
        instruments: &[InstrumentId],
        registry: &DatasetRegistry,
        frequency_code: &str,
        participation_fingerprint: Option<String>,
        methodology_version: Option<String>,
    ) -> Result<Self, DataError> {
        if frequency_code != alfars_data::catalog_frequency_label(version.frequency()) {
            return Err(record_error(
                "strict panel wire frequency_code does not match the panel frequency",
            ));
        }
        let mut inputs = version
            .inputs()
            .iter()
            .map(|input| {
                let fields = input
                    .fields()
                    .iter()
                    .map(|field| field.as_str().to_string())
                    .collect::<Vec<_>>();
                Ok(FactorPanelInputVersion {
                    instrument: input.instrument(),
                    source: FactorSourceVersion::from_runtime(
                        fields.join("+"),
                        input.version(),
                        registry,
                    )?,
                    fields,
                })
            })
            .collect::<Result<Vec<_>, DataError>>()?;
        inputs.sort_by(|left, right| {
            (left.instrument, left.fields.as_slice())
                .cmp(&(right.instrument, right.fields.as_slice()))
        });
        let universe = match version.universe() {
            None => None,
            Some(PoolSnapshotVersion::Published(source)) => {
                Some(FactorUniverseVersion::Published {
                    source: FactorSourceVersion::from_runtime(
                        "universe_membership",
                        source,
                        registry,
                    )?,
                })
            }
            Some(PoolSnapshotVersion::ExplicitContract { fingerprint }) => {
                Some(FactorUniverseVersion::ExplicitContract {
                    contract_fingerprint: fingerprint.clone(),
                })
            }
        };
        let price_basis = match version.price_basis() {
            PanelPriceBasis::Raw => FactorPanelPriceBasis::Raw,
            PanelPriceBasis::BackwardAdjusted {
                anchor: AdjustmentAnchor::FirstValid,
            } => FactorPanelPriceBasis::BackwardAdjusted {
                anchor: "first_valid".into(),
            },
            PanelPriceBasis::BackwardAdjusted {
                anchor: AdjustmentAnchor::Cumulative,
            } => FactorPanelPriceBasis::BackwardAdjusted {
                anchor: "cumulative".into(),
            },
        };
        let security_code_history = match version.security_code_history() {
            Some(snap) => Some(serde_json::to_value(snap).map_err(|e| {
                record_error(format!("security_code_history serialization failed: {e}"))
            })?),
            None => None,
        };
        Ok(Self {
            schema_version: if security_code_history.is_some() {
                "panel-version.v2"
            } else {
                "panel-version.v1"
            }
            .into(),
            market: version.calendar().market().to_string(),
            frequency_code: frequency_code.into(),
            fields: version
                .fields()
                .iter()
                .map(|field| field.as_str().to_string())
                .collect(),
            dates: dates.to_vec(),
            instruments: instruments.to_vec(),
            inputs,
            as_of_micros: version.as_of().micros(),
            calendar: FactorCalendarVersion::from_lineage(version.calendar()),
            universe,
            participation_fingerprint,
            price_basis,
            security_code_history,
            methodology_version,
            fingerprint: version.fingerprint().to_string(),
        })
    }
}

/// Wire-identical revision entry for `FactorValueProvenance`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorRevisionEntryWire {
    pub sequence: u64,
    pub reason: RevisionReason,
}

/// Wire-identical revision chain for `FactorValueProvenance` (identical SHA-256
/// domain `b"alfars.factor-revision-chain\0"` and JSON layout).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorRevisionChainWire {
    pub entries: Vec<FactorRevisionEntryWire>,
    pub deterministic_fingerprint: String,
}

fn revision_reason_tag(reason: RevisionReason) -> u16 {
    match reason {
        RevisionReason::Initial => 1,
        RevisionReason::ImplementationChange => 2,
        RevisionReason::UpstreamDataChange => 3,
        RevisionReason::ParameterChange => 4,
        RevisionReason::MarketReparameterized => 5,
    }
}

impl FactorRevisionChainWire {
    pub(crate) fn from_version(version: &FactorVersion) -> Result<Self, DataError> {
        let mut reverse = Vec::new();
        let mut cursor = Some(version);
        while let Some(current) = cursor {
            reverse.push(FactorRevisionEntryWire {
                sequence: u64::try_from(current.seq)
                    .map_err(|_| record_error("factor revision sequence overflow"))?,
                reason: current.reason,
            });
            cursor = current.supersedes.as_deref();
        }
        reverse.reverse();
        Self::from_entries(reverse)
    }

    pub fn validate(&self) -> Result<(), DataError> {
        let recomputed = Self::from_entries(self.entries.clone())?;
        if self != &recomputed {
            return Err(record_error("factor revision chain fingerprint mismatch"));
        }
        Ok(())
    }

    fn from_entries(entries: Vec<FactorRevisionEntryWire>) -> Result<Self, DataError> {
        if entries.is_empty() {
            return Err(record_error("factor revision chain must be nonempty"));
        }
        for (index, entry) in entries.iter().enumerate() {
            let expected = u64::try_from(index + 1)
                .map_err(|_| record_error("factor revision sequence overflow"))?;
            if entry.sequence != expected {
                return Err(record_error("factor revision chain must be contiguous"));
            }
            if (expected == 1) != (entry.reason == RevisionReason::Initial) {
                return Err(record_error(
                    "only the first factor revision may use Initial reason",
                ));
            }
        }
        let mut buf = b"alfars.factor-revision-chain\0".to_vec();
        let len_u64 =
            u64::try_from(entries.len()).map_err(|_| record_error("revision len overflow"))?;
        buf.extend_from_slice(&len_u64.to_be_bytes());
        for entry in &entries {
            buf.extend_from_slice(&entry.sequence.to_be_bytes());
            buf.extend_from_slice(&revision_reason_tag(entry.reason).to_be_bytes());
        }
        let deterministic_fingerprint = Sha256Hasher::digest_hex(&buf);
        Ok(Self {
            entries,
            deterministic_fingerprint,
        })
    }
}

fn record_error(reason: impl Into<String>) -> DataError {
    DataError::Internal {
        reason: reason.into(),
    }
}

pub(crate) fn record_hash<T: serde::Serialize>(value: &T) -> Result<String, DataError> {
    let mut sink = alfars_core::codec::canonical_json::Sha256Sink::new();
    serde_json::to_writer(&mut sink, value)
        .map_err(|error| record_error(format!("record hash serialization failed: {error}")))?;
    let (_, digest) = sink.finish();
    Ok(digest.iter().map(|byte| format!("{byte:02x}")).collect())
}

#[inline]
fn splitmix64_panel(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn missing_tag(m: Option<&MissingReason>) -> u64 {
    match m {
        None => 0,
        Some(MissingReason::Missing) => 1,
        Some(MissingReason::NotTradable) => 2,
        Some(MissingReason::Zero) => 3,
        Some(MissingReason::NotInUniverse) => 4,
    }
}

/// Fast, deterministic, zero-JSON 128-bit binary digest over a `PanelWire`.
pub fn fast_panel_wire_digest(panel: &PanelWire) -> String {
    let mut h1 = splitmix64_panel(
        (panel.channel_count as u64)
            ^ (panel.dates.len() as u64).rotate_left(16)
            ^ (panel.instruments.len() as u64).rotate_left(36),
    );
    let mut h2 = splitmix64_panel(0x517c_c1b7_2722_0a95 ^ (panel.values.len() as u64));
    for &b in panel.schema_version.as_bytes() {
        h1 = splitmix64_panel(h1 ^ u64::from(b));
    }
    for &b in panel.layout.as_bytes() {
        h2 = splitmix64_panel(h2 ^ u64::from(b));
    }
    for d in &panel.dates {
        let v = d.days();
        h1 = splitmix64_panel(h1 ^ v);
        h2 = h2.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ v.rotate_left(11);
    }
    for inst in &panel.instruments {
        h1 = splitmix64_panel(h1 ^ inst.0);
        h2 = h2.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ inst.0.rotate_left(17);
    }
    for (val, miss) in panel.values.iter().zip(panel.missing.iter()) {
        let tag = missing_tag(miss.as_ref());
        let bits = match val {
            Some(v) if v.is_finite() => {
                if *v == 0.0 {
                    0_u64
                } else {
                    v.to_bits()
                }
            }
            _ => 0x7ff8_0000_0000_0000_u64,
        };
        h1 = splitmix64_panel(h1 ^ bits ^ tag.rotate_left(56));
        h2 = splitmix64_panel(h2.rotate_left(7) ^ bits.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ tag);
    }
    let hi = splitmix64_panel(h1 ^ h2.rotate_left(29));
    let lo = splitmix64_panel(h2 ^ h1.rotate_left(13));
    format!("pw128:{hi:016x}{lo:016x}")
}

fn lag_panel_core_to_wire(panel: &PanelCore) -> Result<PanelWire, DataError> {
    let dates = panel.dates();
    let instruments = panel.instruments();
    let n_dates = dates.len();
    let n_inst = instruments.len();
    let cells = n_dates
        .checked_mul(n_inst)
        .ok_or_else(|| record_error("factor lag panel shape overflow"))?;
    let src_vals = panel
        .channel_values(0)
        .map_err(|e| record_error(format!("factor lag channel values: {e:?}")))?;
    let src_miss = panel
        .channel_missing(0)
        .map_err(|e| record_error(format!("factor lag channel missing: {e:?}")))?;
    if n_dates == 0 || n_inst == 0 || src_vals.len() != cells || src_miss.len() != cells {
        return Err(record_error(
            "factor lag requires one non-empty, shape-valid channel",
        ));
    }
    let mut values = Vec::with_capacity(cells);
    let mut missing = Vec::with_capacity(cells);
    for m in &src_miss[..n_inst] {
        values.push(None);
        if matches!(m, Some(MissingReason::NotInUniverse)) {
            missing.push(Some(MissingReason::NotInUniverse));
        } else {
            missing.push(Some(MissingReason::Missing));
        }
    }
    let copy_len = cells - n_inst;
    for (&v, m) in src_vals[..copy_len].iter().zip(&src_miss[..copy_len]) {
        if m.is_none() && v.is_finite() {
            values.push(Some(v));
            missing.push(None);
        } else {
            values.push(None);
            missing.push(m.clone().or(Some(MissingReason::Missing)));
        }
    }
    Ok(PanelWire {
        schema_version: "panel.v1".to_string(),
        layout: "channel_date_instrument_c".to_string(),
        channel_count: 1,
        dates: dates.to_vec(),
        instruments: instruments.to_vec(),
        values,
        missing,
    })
}

impl NamedDataVersion {
    fn from_version(version: &DataVersion, registry: &DatasetRegistry) -> Result<Self, DataError> {
        let metadata = registry.panel_metadata(&version.dataset)?;
        let mut predecessors = Vec::new();
        let mut cursor = version.supersedes.as_deref();
        while let Some(predecessor) = cursor {
            if predecessor.dataset != version.dataset {
                return Err(record_error(
                    "DataVersion predecessor chain crosses dataset identity",
                ));
            }
            predecessors.push(NamedDataRevision {
                schema_major: predecessor.schema.major,
                schema_minor: predecessor.schema.minor,
                fingerprint: predecessor.fingerprint.clone(),
                created_at_micros: predecessor.created_at.micros(),
            });
            cursor = predecessor.supersedes.as_deref();
        }
        Ok(Self {
            dataset: metadata.name.to_string(),
            schema_major: version.schema.major,
            schema_minor: version.schema.minor,
            fingerprint: version.fingerprint.clone(),
            created_at_micros: version.created_at.micros(),
            predecessors,
        })
    }

    fn try_into_version(&self, registry: &DatasetRegistry) -> Result<DataVersion, DataError> {
        if self.dataset.is_empty() || self.fingerprint.is_empty() {
            return Err(record_error(
                "named data version requires non-empty dataset and fingerprint",
            ));
        }
        let dataset = registry.resolve(&self.dataset)?;
        let mut newer_created_at = self.created_at_micros;
        for predecessor in &self.predecessors {
            if predecessor.fingerprint.is_empty() {
                return Err(record_error(
                    "named data predecessor fingerprint must be non-empty",
                ));
            }
            if predecessor.created_at_micros > newer_created_at {
                return Err(record_error(
                    "named data predecessors must run from immediate predecessor to oldest",
                ));
            }
            newer_created_at = predecessor.created_at_micros;
        }
        let mut supersedes = None;
        for predecessor in self.predecessors.iter().rev() {
            supersedes = Some(Box::new(DataVersion {
                dataset,
                schema: SchemaVersion {
                    major: predecessor.schema_major,
                    minor: predecessor.schema_minor,
                },
                fingerprint: predecessor.fingerprint.clone(),
                created_at: Timestamp::from_micros(predecessor.created_at_micros),
                supersedes,
            }));
        }
        Ok(DataVersion {
            dataset,
            schema: SchemaVersion {
                major: self.schema_major,
                minor: self.schema_minor,
            },
            fingerprint: self.fingerprint.clone(),
            created_at: Timestamp::from_micros(self.created_at_micros),
            supersedes,
        })
    }
}

impl StableCalendarLineage {
    pub(crate) fn from_lineage(lineage: &PanelCalendarLineage) -> Self {
        Self {
            source: lineage.source().to_string(),
            market: lineage.market().to_string(),
            kind: match lineage.kind() {
                CalendarKind::Trading => "trading",
                CalendarKind::Publication => "publication",
                CalendarKind::ConnectChannel => "connect_channel",
            }
            .to_string(),
            version: match lineage.version() {
                CalendarVersion::Official => "official",
                CalendarVersion::Forecast => "forecast",
            }
            .to_string(),
            published_at_micros: lineage.published_at().micros(),
            rule_schema: lineage.rule_schema().to_string(),
            content_fingerprint: lineage.content_fingerprint().to_string(),
        }
    }

    fn try_into_lineage(&self) -> Result<PanelCalendarLineage, DataError> {
        if self.source.is_empty()
            || self.market.is_empty()
            || self.rule_schema.is_empty()
            || self.content_fingerprint.is_empty()
        {
            return Err(record_error(
                "panel calendar lineage fields must be non-empty",
            ));
        }
        if self.kind != "trading" {
            return Err(record_error("panel calendar lineage kind must be trading"));
        }
        let version = match self.version.as_str() {
            "official" => CalendarVersion::Official,
            "forecast" => CalendarVersion::Forecast,
            other => {
                return Err(record_error(format!(
                    "unsupported panel calendar version {other:?}",
                )));
            }
        };
        Ok(PanelCalendarLineage {
            source: self.source.clone(),
            market: self.market.clone(),
            kind: CalendarKind::Trading,
            version,
            published_at: Timestamp::from_micros(self.published_at_micros),
            rule_schema: self.rule_schema.clone(),
            content_fingerprint: self.content_fingerprint.clone(),
        })
    }
}

impl StablePriceBasis {
    fn from_basis(basis: PanelPriceBasis) -> Self {
        match basis {
            PanelPriceBasis::Raw => Self::Raw,
            PanelPriceBasis::BackwardAdjusted {
                anchor: AdjustmentAnchor::FirstValid,
            } => Self::BackwardAdjusted {
                anchor: "first_valid".to_string(),
            },
            PanelPriceBasis::BackwardAdjusted {
                anchor: AdjustmentAnchor::Cumulative,
            } => Self::BackwardAdjusted {
                anchor: "cumulative".to_string(),
            },
        }
    }

    fn try_into_basis(&self) -> Result<PanelPriceBasis, DataError> {
        match self {
            Self::Raw => Ok(PanelPriceBasis::Raw),
            Self::BackwardAdjusted { anchor } if anchor == "first_valid" => {
                Ok(PanelPriceBasis::BackwardAdjusted {
                    anchor: AdjustmentAnchor::FirstValid,
                })
            }
            Self::BackwardAdjusted { anchor } if anchor == "cumulative" => {
                Ok(PanelPriceBasis::BackwardAdjusted {
                    anchor: AdjustmentAnchor::Cumulative,
                })
            }
            Self::BackwardAdjusted { anchor } => Err(record_error(format!(
                "unsupported backward-adjustment anchor {anchor:?}",
            ))),
        }
    }
}

impl StablePanelVersion {
    fn validate_code_history(&self) -> Result<(), DataError> {
        match (&self.security_code_history, self.schema_version.as_str()) {
            (None, "panel-version.v1") => Ok(()),
            (Some(context), "panel-version.v2") => {
                let source_ok = context
                    .get("source_name")
                    .and_then(serde_json::Value::as_str)
                    == Some(self.calendar.source.as_str());
                let cutoff_ok = context
                    .get("run_cutoff_micros")
                    .and_then(serde_json::Value::as_u64)
                    == Some(self.as_of_micros);
                if !source_ok || !cutoff_ok {
                    return Err(record_error(
                        "panel version code-history context/source/cutoff mismatch",
                    ));
                }
                Ok(())
            }
            _ => Err(record_error(
                "panel version schema/code-history context mismatch",
            )),
        }
    }

    pub fn from_version(
        version: &PanelVersion,
        registry: &DatasetRegistry,
    ) -> Result<Self, DataError> {
        let mut inputs = version
            .inputs()
            .iter()
            .map(|input| {
                Ok(NamedPanelInputLineage {
                    instrument: input.instrument().as_u64(),
                    fields: input
                        .fields()
                        .iter()
                        .map(|field| field.as_str().to_string())
                        .collect(),
                    version: NamedDataVersion::from_version(input.version(), registry)?,
                })
            })
            .collect::<Result<Vec<_>, DataError>>()?;
        inputs.sort_by(|left, right| {
            (
                left.instrument,
                left.version.dataset.as_str(),
                left.fields.as_slice(),
                left.version.schema_major,
                left.version.schema_minor,
                left.version.fingerprint.as_str(),
                left.version.created_at_micros,
            )
                .cmp(&(
                    right.instrument,
                    right.version.dataset.as_str(),
                    right.fields.as_slice(),
                    right.version.schema_major,
                    right.version.schema_minor,
                    right.version.fingerprint.as_str(),
                    right.version.created_at_micros,
                ))
        });
        let universe = match version.universe() {
            None => None,
            Some(PoolSnapshotVersion::Published(input)) => Some(StableUniverseVersion::Published {
                version: NamedDataVersion::from_version(input, registry)?,
            }),
            Some(PoolSnapshotVersion::ExplicitContract { fingerprint }) => {
                Some(StableUniverseVersion::ExplicitContract {
                    fingerprint: fingerprint.clone(),
                })
            }
        };
        let security_code_history = match version.security_code_history() {
            Some(snap) => Some(serde_json::to_value(snap).map_err(|e| {
                record_error(format!("security_code_history serialization failed: {e}"))
            })?),
            None => None,
        };
        Ok(Self {
            schema_version: if security_code_history.is_some() {
                "panel-version.v2"
            } else {
                "panel-version.v1"
            }
            .into(),
            fields: version
                .fields()
                .iter()
                .map(|field| field.as_str().to_string())
                .collect(),
            inputs,
            as_of_micros: version.as_of().micros(),
            calendar: StableCalendarLineage::from_lineage(version.calendar()),
            universe,
            price_basis: StablePriceBasis::from_basis(version.price_basis()),
            security_code_history,
            fingerprint: version.fingerprint().to_string(),
        })
    }

    pub fn try_into_version(
        &self,
        panel: &PanelWire,
        registry: &DatasetRegistry,
    ) -> Result<PanelVersion, DataError> {
        self.try_into_version_inner(panel, registry, true)
    }

    pub fn try_into_version_for_axes(
        &self,
        panel: &PanelWire,
        registry: &DatasetRegistry,
    ) -> Result<PanelVersion, DataError> {
        self.try_into_version_inner(panel, registry, false)
    }

    fn try_into_version_inner(
        &self,
        panel: &PanelWire,
        registry: &DatasetRegistry,
        require_matching_channels: bool,
    ) -> Result<PanelVersion, DataError> {
        self.validate_code_history()?;
        if self.fingerprint.is_empty() {
            return Err(record_error("panel version fingerprint must be non-empty"));
        }
        if !self
            .fields
            .windows(2)
            .all(|pair| pair[0].as_str() < pair[1].as_str())
        {
            return Err(record_error(
                "panel version fields must be strictly sorted and unique",
            ));
        }
        if self.inputs.is_empty()
            || !self.inputs.windows(2).all(|pair| {
                (
                    pair[0].instrument,
                    pair[0].version.dataset.as_str(),
                    pair[0].fields.as_slice(),
                    pair[0].version.schema_major,
                    pair[0].version.schema_minor,
                    pair[0].version.fingerprint.as_str(),
                    pair[0].version.created_at_micros,
                ) < (
                    pair[1].instrument,
                    pair[1].version.dataset.as_str(),
                    pair[1].fields.as_slice(),
                    pair[1].version.schema_major,
                    pair[1].version.schema_minor,
                    pair[1].version.fingerprint.as_str(),
                    pair[1].version.created_at_micros,
                )
            })
        {
            return Err(record_error(
                "panel version inputs must be strictly sorted and unique",
            ));
        }
        let fields: Vec<FieldName> = self
            .fields
            .iter()
            .map(|field| FieldName::new(field.clone()))
            .collect();
        let inputs = self
            .inputs
            .iter()
            .map(|input| {
                let fields = input
                    .fields
                    .iter()
                    .map(|field| FieldName::new(field.clone()))
                    .collect();
                Ok(PanelInputLineage::new(
                    InstrumentId::new(input.instrument),
                    fields,
                    input.version.try_into_version(registry)?,
                ))
            })
            .collect::<Result<Vec<_>, DataError>>()?;
        let universe = match &self.universe {
            None => None,
            Some(StableUniverseVersion::Published { version }) => Some(
                PoolSnapshotVersion::Published(version.try_into_version(registry)?),
            ),
            Some(StableUniverseVersion::ExplicitContract { fingerprint })
                if !fingerprint.is_empty() =>
            {
                Some(PoolSnapshotVersion::ExplicitContract {
                    fingerprint: fingerprint.clone(),
                })
            }
            Some(StableUniverseVersion::ExplicitContract { .. }) => {
                return Err(record_error(
                    "explicit pool contract fingerprint must be non-empty",
                ));
            }
        };
        if require_matching_channels && fields.len() != panel.channel_count {
            return Err(record_error("panel version fields/channel mismatch"));
        }
        let code_history = match &self.security_code_history {
            None => None,
            Some(val) => Some(serde_json::from_value(val.clone()).map_err(|e| {
                record_error(format!("invalid security_code_history payload: {e}"))
            })?),
        };
        let version = PanelVersion::try_new_for_axes_with_code_history(
            registry,
            fields,
            inputs,
            Timestamp::from_micros(self.as_of_micros),
            self.calendar.try_into_lineage()?,
            universe,
            self.price_basis.try_into_basis()?,
            &panel.dates,
            &panel.instruments,
            code_history,
        )?;
        if version.fingerprint() != self.fingerprint {
            return Err(record_error(format!(
                "panel version fingerprint mismatch: declared {}, recomputed {}",
                self.fingerprint,
                version.fingerprint()
            )));
        }
        panel.clone().try_into_core()?;
        Ok(version)
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorValueProvenance {
    pub revision: FactorRevisionChainWire,
    pub quality_marks: Vec<QualityMark>,
    pub deterministic_fingerprint: String,
}

impl FactorValueProvenance {
    fn from_value(value: &FactorValue) -> Result<Self, DataError> {
        let revision = FactorRevisionChainWire::from_version(&value.version)?;
        let quality_marks = value.marks.clone();
        let deterministic_fingerprint = record_hash(&(&revision, &quality_marks))?;
        Ok(Self {
            revision,
            quality_marks,
            deterministic_fingerprint,
        })
    }

    pub fn validate(&self) -> Result<(), DataError> {
        self.revision.validate()?;
        if record_hash(&(&self.revision, &self.quality_marks))? != self.deterministic_fingerprint {
            return Err(record_error("factor value provenance fingerprint mismatch"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorValueRecord {
    format_version: u16,
    id: u64,
    market: String,
    panel: PanelWire,
    input_version: StablePanelVersion,
    stable_input_version: FactorPanelLineage,
    version_seq: usize,
    provenance: FactorValueProvenance,
    direction: String,
    expression: String,
    normalization: String,
    lag_sessions: u8,
    raw_factor_fingerprint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    stable_release_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    stable_evaluation_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mask_fingerprint: Option<String>,
    deterministic_fingerprint: String,
}

impl FactorValueRecord {
    pub fn mask_fingerprint(&self) -> Option<String> {
        self.mask_fingerprint.clone()
    }

    pub fn panel_wire(&self) -> &PanelWire {
        &self.panel
    }

    pub(crate) fn panel_wire_mut(&mut self) -> &mut PanelWire {
        &mut self.panel
    }

    pub fn estimated_heap_bytes(&self) -> u64 {
        let cells = self.panel.values.capacity().max(self.panel.values.len()) as u64;
        let cell_bytes = cells.saturating_mul(
            (std::mem::size_of::<Option<f64>>() + std::mem::size_of::<Option<MissingReason>>())
                as u64,
        );
        let axes_bytes = (self.panel.dates.capacity() as u64)
            .saturating_mul(std::mem::size_of::<TradingDate>() as u64)
            .saturating_add(
                (self.panel.instruments.capacity() as u64)
                    .saturating_mul(std::mem::size_of::<InstrumentId>() as u64),
            );
        let lineage_entries =
            (self.input_version.inputs.len() + self.stable_input_version.inputs.len()) as u64;
        let lineage_bytes = lineage_entries.saturating_mul(512);
        cell_bytes
            .saturating_add(axes_bytes)
            .saturating_add(lineage_bytes)
    }

    pub fn clone_metadata_without_cells(&self) -> Self {
        let mut meta = Self {
            format_version: self.format_version,
            id: self.id,
            market: self.market.clone(),
            panel: PanelWire {
                schema_version: self.panel.schema_version.clone(),
                layout: self.panel.layout.clone(),
                channel_count: self.panel.channel_count,
                dates: self.panel.dates.clone(),
                instruments: self.panel.instruments.clone(),
                values: Vec::new(),
                missing: Vec::new(),
            },
            input_version: self.input_version.clone(),
            stable_input_version: self.stable_input_version.clone(),
            version_seq: self.version_seq,
            provenance: self.provenance.clone(),
            direction: self.direction.clone(),
            expression: self.expression.clone(),
            normalization: self.normalization.clone(),
            lag_sessions: self.lag_sessions,
            raw_factor_fingerprint: self.raw_factor_fingerprint.clone(),
            stable_release_id: self.stable_release_id.clone(),
            stable_evaluation_id: self.stable_evaluation_id.clone(),
            mask_fingerprint: self.mask_fingerprint.clone(),
            deterministic_fingerprint: self.deterministic_fingerprint.clone(),
        };
        meta.panel.values.shrink_to_fit();
        meta.panel.missing.shrink_to_fit();
        meta
    }

    pub fn attach_cached_cells(
        mut self,
        values: Vec<Option<f64>>,
        missing: Vec<Option<MissingReason>>,
    ) -> Result<Self, DataError> {
        let expected_cells = self
            .panel
            .dates
            .len()
            .checked_mul(self.panel.instruments.len())
            .ok_or_else(|| record_error("cached factor panel axis overflow"))?;
        if self.panel.channel_count != 1 {
            return Err(record_error(format!(
                "cached factor panel requires 1 channel, got {}",
                self.panel.channel_count
            )));
        }
        if values.len() != expected_cells || missing.len() != expected_cells {
            return Err(record_error(format!(
                "cached factor panel cell count mismatch: values={}, missing={}, expected={expected_cells}",
                values.len(),
                missing.len()
            )));
        }
        let format_ok = match (self.format_version, self.lag_sessions) {
            (2, 1) => self.stable_input_version.frequency_code == "1d",
            (3, 0) => self.stable_input_version.frequency_code == "1q",
            _ => false,
        };
        if !format_ok
            || self.raw_factor_fingerprint.is_empty()
            || self.deterministic_fingerprint.is_empty()
        {
            return Err(record_error(
                "cached factor record failed format/fingerprint structural validation",
            ));
        }
        self.panel.values = values;
        self.panel.missing = missing;
        Ok(self)
    }

    fn compute_deterministic_fingerprint(&self) -> Result<String, DataError> {
        let panel_digest = fast_panel_wire_digest(&self.panel);
        record_hash(&(
            ("fvr.v2", self.format_version),
            self.id,
            self.market.as_str(),
            panel_digest.as_str(),
            &self.input_version,
            &self.stable_input_version,
            self.version_seq,
            &self.provenance,
            self.direction.as_str(),
            self.expression.as_str(),
            self.normalization.as_str(),
            self.lag_sessions,
            self.raw_factor_fingerprint.as_str(),
            &self.stable_release_id,
            &self.stable_evaluation_id,
            &self.mask_fingerprint,
        ))
    }

    fn compute_legacy_json_fingerprint(&self) -> Result<String, DataError> {
        record_hash(&(
            self.format_version,
            self.id,
            self.market.as_str(),
            &self.panel,
            &self.input_version,
            &self.stable_input_version,
            self.version_seq,
            &self.provenance,
            self.direction.as_str(),
            self.expression.as_str(),
            self.normalization.as_str(),
            self.lag_sessions,
            self.raw_factor_fingerprint.as_str(),
            &self.stable_release_id,
            &self.stable_evaluation_id,
            &self.mask_fingerprint,
        ))
    }

    pub fn with_postprocessed_panel(
        &self,
        values: Vec<Option<f64>>,
        missing: Vec<Option<MissingReason>>,
        normalization: String,
    ) -> Result<Self, DataError> {
        let cells = self.panel.values.len();
        if values.len() != cells || missing.len() != cells {
            return Err(record_error(
                "postprocessed factor panel length does not match source factor",
            ));
        }
        let mut record = self.clone();
        record.panel.values = values;
        record.panel.missing = missing;
        record.normalization = if record.normalization.is_empty() || record.normalization == "none"
        {
            normalization
        } else {
            format!("{} -> {normalization}", record.normalization)
        };
        record.stable_release_id = None;
        record.stable_evaluation_id = None;
        record.deterministic_fingerprint = record.compute_deterministic_fingerprint()?;
        Ok(record)
    }

    pub fn from_value(
        value: &FactorValue,
        stable_input_version: FactorPanelLineage,
        registry: &DatasetRegistry,
        direction: String,
        expression: String,
        normalization: String,
        stable_binding: Option<(
            &alfars_contracts::domain_ids::expr::FactorReleaseId,
            &alfars_contracts::domain_ids::expr::FactorEvaluationId,
        )>,
    ) -> Result<Self, DataError> {
        let (panel, format_version, lag_sessions) = match value.input_version().frequency() {
            Frequency::D1 => (lag_panel_core_to_wire(value.panel())?, 2, 1),
            Frequency::Q1 => (value.panel().to_wire(), 3, 0),
            other => {
                return Err(record_error(format!(
                    "FactorRun record does not support {other:?} panels"
                )));
            }
        };
        let input_version = StablePanelVersion::from_version(value.input_version(), registry)?;
        input_version.try_into_version_for_axes(&panel, registry)?;
        stable_input_version
            .validate_code_history()
            .map_err(|error| {
                record_error(format!(
                    "stable input-version code-history context: {error}"
                ))
            })?;
        let expected_code_history = match value.input_version().security_code_history() {
            Some(snap) => Some(serde_json::to_value(snap).map_err(|e| {
                record_error(format!("security_code_history serialization failed: {e}"))
            })?),
            None => None,
        };
        if stable_input_version.security_code_history != expected_code_history
            || stable_input_version.fingerprint != value.input_version().fingerprint()
            || stable_input_version.dates != value.dates()
            || stable_input_version.instruments != value.instruments()
            || stable_input_version.market != value.market
            || stable_input_version.frequency_code
                != alfars_data::catalog_frequency_label(value.input_version().frequency())
        {
            return Err(record_error(
                "stable input-version wire does not match FactorValue",
            ));
        }
        let raw_factor_fingerprint = value.instance_fingerprint().to_string();
        let provenance = FactorValueProvenance::from_value(value)?;
        let mut record = Self {
            format_version,
            id: value.id.as_u64(),
            market: value.market.clone(),
            panel,
            input_version,
            stable_input_version,
            version_seq: value.version.seq,
            provenance,
            direction,
            expression,
            normalization,
            lag_sessions,
            raw_factor_fingerprint,
            stable_release_id: stable_binding.map(|(release, _)| release.as_str().to_string()),
            stable_evaluation_id: stable_binding
                .map(|(_, evaluation)| evaluation.as_str().to_string()),
            mask_fingerprint: value.mask_fingerprint(),
            deterministic_fingerprint: String::new(),
        };
        record.deterministic_fingerprint = record.compute_deterministic_fingerprint()?;
        Ok(record)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "custom-matrix constructor enforces axis, lag, direction, market, and calendar lineage"
    )]
    pub fn from_custom_matrix(
        dates: Vec<TradingDate>,
        instruments: Vec<InstrumentId>,
        raw_values: &[f64],
        name: String,
        direction: String,
        market: String,
        apply_lag: bool,
        as_of: Timestamp,
        calendar: &PanelCalendarLineage,
    ) -> Result<Self, DataError> {
        let n_dates = dates.len();
        let n_assets = instruments.len();
        if n_dates < 2 || n_assets == 0 {
            return Err(record_error(
                "from_custom_matrix requires >= 2 dates and >= 1 instrument",
            ));
        }
        let cells = n_dates
            .checked_mul(n_assets)
            .ok_or_else(|| record_error("from_custom_matrix shape overflow"))?;
        if raw_values.len() != cells {
            return Err(record_error(format!(
                "from_custom_matrix values length {} != dates({}) * instruments({})",
                raw_values.len(),
                n_dates,
                n_assets
            )));
        }
        if !matches!(direction.as_str(), "long" | "reverse") {
            return Err(record_error(format!(
                "from_custom_matrix direction must be \"long\"|\"reverse\" (got {direction:?})"
            )));
        }
        let sign = if direction == "reverse" { -1.0 } else { 1.0 };
        let mut values: Vec<Option<f64>> = vec![None; cells];
        let mut missing: Vec<Option<MissingReason>> = vec![None; cells];
        if apply_lag {
            missing[..n_assets].fill(Some(MissingReason::Missing));
            for t in 1..n_dates {
                let src_off = (t - 1) * n_assets;
                let dst_off = t * n_assets;
                for c in 0..n_assets {
                    let v = raw_values[src_off + c];
                    if v.is_finite() {
                        values[dst_off + c] = Some(sign * v);
                    } else {
                        missing[dst_off + c] = Some(MissingReason::Missing);
                    }
                }
            }
        } else {
            if raw_values[..n_assets].iter().any(|v| v.is_finite()) {
                return Err(record_error(
                    "from_custom_matrix with already_lagged=True requires row 0 to be all NaN \
                     (lag_sessions == 1 anti-lookahead guard)",
                ));
            }
            missing[..n_assets].fill(Some(MissingReason::Missing));
            for idx in n_assets..cells {
                let v = raw_values[idx];
                if v.is_finite() {
                    values[idx] = Some(sign * v);
                } else {
                    missing[idx] = Some(MissingReason::Missing);
                }
            }
        }
        let panel = PanelWire {
            schema_version: "panel.v1".to_string(),
            layout: "channel_date_instrument_row_major".to_string(),
            channel_count: 1,
            dates: dates.clone(),
            instruments: instruments.clone(),
            values,
            missing,
        };
        let panel_fp = record_hash(&(fast_panel_wire_digest(&panel), &name, as_of.micros()))?;
        let stable_cal = StableCalendarLineage::from_lineage(calendar);
        let input_version = StablePanelVersion {
            schema_version: "panel-version.v1".to_string(),
            fields: vec![name.clone()],
            inputs: Vec::new(),
            as_of_micros: as_of.micros(),
            calendar: stable_cal,
            universe: None,
            price_basis: StablePriceBasis::Raw,
            security_code_history: None,
            fingerprint: panel_fp.clone(),
        };
        let stable_input_version = FactorPanelLineage {
            schema_version: "stable-panel-version.v1".to_string(),
            market: market.clone(),
            frequency_code: "1d".to_string(),
            fields: vec![name.clone()],
            dates,
            instruments,
            inputs: Vec::new(),
            as_of_micros: as_of.micros(),
            calendar: FactorCalendarVersion::from_lineage(calendar),
            universe: None,
            participation_fingerprint: None,
            price_basis: FactorPanelPriceBasis::Raw,
            security_code_history: None,
            methodology_version: None,
            fingerprint: panel_fp.clone(),
        };
        let revision = FactorRevisionChainWire::from_version(&FactorVersion {
            seq: 1,
            reason: RevisionReason::Initial,
            supersedes: None,
        })?;
        let provenance_fp = record_hash(&(&revision, &Vec::<QualityMark>::new()))?;
        let provenance = FactorValueProvenance {
            revision,
            quality_marks: Vec::new(),
            deterministic_fingerprint: provenance_fp,
        };
        let mut record = Self {
            format_version: 2,
            id: 0,
            market,
            panel,
            input_version,
            stable_input_version,
            version_seq: 1,
            provenance,
            direction,
            expression: format!("custom:{name}"),
            normalization: if sign < 0.0 {
                "neg(custom)".to_string()
            } else {
                String::new()
            },
            lag_sessions: 1,
            raw_factor_fingerprint: panel_fp,
            stable_release_id: None,
            stable_evaluation_id: None,
            mask_fingerprint: None,
            deterministic_fingerprint: String::new(),
        };
        record.deterministic_fingerprint = record.compute_deterministic_fingerprint()?;
        Ok(record)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "signal-to-factor projection carries axes, values, missing mask, and calendar lineage"
    )]
    pub fn from_signal_values(
        dates: Vec<TradingDate>,
        instruments: Vec<InstrumentId>,
        raw_values: &[f64],
        raw_missing: &[Option<MissingReason>],
        name: String,
        market: String,
        as_of_micros: u64,
        calendar: StableCalendarLineage,
    ) -> Result<Self, DataError> {
        let n_dates = dates.len();
        let n_assets = instruments.len();
        let cells = n_dates
            .checked_mul(n_assets)
            .ok_or_else(|| record_error("from_signal_values shape overflow"))?;
        if cells == 0 || raw_values.len() != cells || raw_missing.len() != cells {
            return Err(record_error("from_signal_values shape mismatch"));
        }
        let mut values = Vec::with_capacity(cells);
        let mut missing = Vec::with_capacity(cells);
        for (&v, m) in raw_values.iter().zip(raw_missing.iter()) {
            if m.is_none() && v.is_finite() {
                values.push(Some(v));
                missing.push(None);
            } else {
                values.push(None);
                missing.push(m.clone().or(Some(MissingReason::Missing)));
            }
        }
        let panel = PanelWire {
            schema_version: "panel.v1".to_string(),
            layout: "channel_date_instrument_row_major".to_string(),
            channel_count: 1,
            dates: dates.clone(),
            instruments: instruments.clone(),
            values,
            missing,
        };
        let panel_fp = record_hash(&(fast_panel_wire_digest(&panel), &name, as_of_micros))?;
        let stable_calendar = FactorCalendarVersion::from_stable_calendar(&calendar);
        let input_version = StablePanelVersion {
            schema_version: "panel-version.v1".to_string(),
            fields: vec![name.clone()],
            inputs: Vec::new(),
            as_of_micros,
            calendar,
            universe: None,
            price_basis: StablePriceBasis::Raw,
            security_code_history: None,
            fingerprint: panel_fp.clone(),
        };
        let stable_input_version = FactorPanelLineage {
            schema_version: "stable-panel-version.v1".to_string(),
            market: market.clone(),
            frequency_code: "1d".to_string(),
            fields: vec![name.clone()],
            dates,
            instruments,
            inputs: Vec::new(),
            as_of_micros,
            calendar: stable_calendar,
            universe: None,
            participation_fingerprint: None,
            price_basis: FactorPanelPriceBasis::Raw,
            security_code_history: None,
            methodology_version: None,
            fingerprint: panel_fp.clone(),
        };
        let revision = FactorRevisionChainWire::from_version(&FactorVersion {
            seq: 1,
            reason: RevisionReason::Initial,
            supersedes: None,
        })?;
        let provenance_fp = record_hash(&(&revision, &Vec::<QualityMark>::new()))?;
        let provenance = FactorValueProvenance {
            revision,
            quality_marks: Vec::new(),
            deterministic_fingerprint: provenance_fp,
        };
        let mut record = Self {
            format_version: 2,
            id: 0,
            market,
            panel,
            input_version,
            stable_input_version,
            version_seq: 1,
            provenance,
            direction: "long".to_string(),
            expression: format!("strat:{name}"),
            normalization: String::new(),
            lag_sessions: 1,
            raw_factor_fingerprint: panel_fp,
            stable_release_id: None,
            stable_evaluation_id: None,
            mask_fingerprint: None,
            deterministic_fingerprint: String::new(),
        };
        record.deterministic_fingerprint = record.compute_deterministic_fingerprint()?;
        Ok(record)
    }

    pub fn decode(json: &str, registry: Option<&DatasetRegistry>) -> Result<Self, DataError> {
        Self::decode_inner(json, registry, true)
    }

    pub fn decode_committed(json: &str) -> Result<Self, DataError> {
        Self::decode_inner(json, None, false)
    }

    fn decode_inner(
        json: &str,
        registry: Option<&DatasetRegistry>,
        require_registry: bool,
    ) -> Result<Self, DataError> {
        let record: Self = serde_json::from_str(json).map_err(|error| {
            record_error(format!(
                "factor value record must be panel.v1 + panel-version.v1: {error}"
            ))
        })?;
        record.validate_decoded(registry, require_registry)
    }

    fn validate_decoded(
        self,
        registry: Option<&DatasetRegistry>,
        require_registry: bool,
    ) -> Result<Self, DataError> {
        let record = self;
        let cells = record
            .panel
            .dates
            .len()
            .checked_mul(record.panel.instruments.len())
            .ok_or_else(|| record_error("factor value panel shape overflow"))?;
        if record.panel.channel_count != 1
            || record.panel.dates.is_empty()
            || record.panel.instruments.is_empty()
            || record.panel.values.len() != cells
            || record.panel.missing.len() != cells
        {
            return Err(record_error(format!(
                "factor value panel must be non-empty, shape-valid and have one channel, got {}",
                record.panel.channel_count
            )));
        }
        let format_is_admitted = match (record.format_version, record.lag_sessions) {
            (2, 1) => record.stable_input_version.frequency_code == "1d",
            (3, 0) => record.stable_input_version.frequency_code == "1q",
            _ => false,
        };
        if !format_is_admitted || record.raw_factor_fingerprint.is_empty() {
            return Err(record_error(
                "FactorRun artifact requires format 2/lag 1 for \"1d\" panels or format 3/lag 0 \
                 for \"1q\" panels; recompute older records",
            ));
        }
        match (&record.stable_release_id, &record.stable_evaluation_id) {
            (None, None) => {}
            (Some(release), Some(evaluation))
                if alfars_contracts::domain_ids::expr::FactorReleaseId::parse(release.clone())
                    .is_ok()
                    && alfars_contracts::domain_ids::expr::FactorEvaluationId::parse(
                        evaluation.clone(),
                    )
                    .is_ok() => {}
            _ => {
                return Err(record_error(
                    "FactorRun stable release/evaluation binding is malformed",
                ));
            }
        }
        record.provenance.validate()?;
        if record.provenance.revision.entries.is_empty()
            || record
                .provenance
                .revision
                .entries
                .last()
                .map(|entry| entry.sequence)
                != u64::try_from(record.version_seq).ok()
        {
            return Err(record_error(
                "FactorRun revision chain must terminate at version_seq",
            ));
        }
        if let Some(registry) = registry {
            record
                .input_version
                .try_into_version_for_axes(&record.panel, registry)?;
        } else if require_registry {
            return Err(record_error(
                "panel.v1 factor artifact requires its DatasetRegistry",
            ));
        } else if record.input_version.fingerprint.is_empty()
            || record.input_version.inputs.is_empty()
            || record.input_version.calendar.source.is_empty()
        {
            return Err(record_error(
                "committed factor value has incomplete stable input lineage",
            ));
        }
        record.input_version.validate_code_history()?;
        record.stable_input_version.validate_code_history()?;
        if record.stable_input_version.security_code_history
            != record.input_version.security_code_history
            || record.stable_input_version.dates != record.panel.dates
            || record.stable_input_version.instruments != record.panel.instruments
            || record.stable_input_version.fingerprint != record.input_version.fingerprint
        {
            return Err(record_error(
                "factor stable panel version does not match panel.v1 artifact",
            ));
        }
        let expected_fingerprint = record.compute_deterministic_fingerprint()?;
        if expected_fingerprint != record.deterministic_fingerprint
            && record.compute_legacy_json_fingerprint()? != record.deterministic_fingerprint
        {
            return Err(record_error(
                "FactorRun lagged artifact fingerprint mismatch",
            ));
        }
        Ok(record)
    }

    pub(crate) fn validate_decoded_stage_cache(
        self,
        registry: &DatasetRegistry,
    ) -> Result<Self, DataError> {
        self.validate_decoded(Some(registry), true)
    }

    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn market(&self) -> &str {
        &self.market
    }

    pub fn stable_release_id(&self) -> Option<&str> {
        self.stable_release_id.as_deref()
    }

    pub fn stable_evaluation_id(&self) -> Option<&str> {
        self.stable_evaluation_id.as_deref()
    }

    pub fn dates(&self) -> &[TradingDate] {
        &self.panel.dates
    }

    pub fn instruments(&self) -> &[InstrumentId] {
        &self.panel.instruments
    }

    pub fn values(&self) -> &[Option<f64>] {
        &self.panel.values
    }

    pub fn missing(&self) -> Vec<Option<String>> {
        self.panel
            .missing
            .iter()
            .map(|reason| reason.as_ref().map(|reason| format!("{reason:?}")))
            .collect()
    }

    pub fn version_seq(&self) -> usize {
        self.version_seq
    }

    pub fn revision_chain(&self) -> &FactorRevisionChainWire {
        &self.provenance.revision
    }

    pub fn quality_marks(&self) -> &[QualityMark] {
        &self.provenance.quality_marks
    }

    pub fn provenance(&self) -> &FactorValueProvenance {
        &self.provenance
    }

    pub fn direction(&self) -> &str {
        &self.direction
    }

    pub fn expression(&self) -> &str {
        &self.expression
    }

    pub fn normalization(&self) -> &str {
        &self.normalization
    }

    pub fn lag_sessions(&self) -> u8 {
        self.lag_sessions
    }

    pub fn frequency_code(&self) -> &str {
        self.stable_input_version.frequency_code.as_str()
    }

    pub fn raw_factor_fingerprint(&self) -> &str {
        &self.raw_factor_fingerprint
    }

    pub fn deterministic_fingerprint(&self) -> &str {
        &self.deterministic_fingerprint
    }

    pub fn panel(&self) -> &PanelWire {
        &self.panel
    }

    pub fn input_version(&self) -> &StablePanelVersion {
        &self.input_version
    }

    pub fn stable_input_version(&self) -> &FactorPanelLineage {
        &self.stable_input_version
    }

    pub fn datasets(&self) -> Vec<String> {
        let mut datasets: Vec<String> = self
            .input_version
            .inputs
            .iter()
            .map(|input| input.version.dataset.clone())
            .collect();
        datasets.sort();
        datasets.dedup();
        datasets
    }

    pub fn data_versions(&self) -> HashMap<String, String> {
        self.input_version
            .inputs
            .iter()
            .map(|input| {
                (
                    input.version.dataset.clone(),
                    input.version.fingerprint.clone(),
                )
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Pure core panel resolution & assembly helpers (shared by factor_matrix &
// legacy task_graph::scheduler)
// ---------------------------------------------------------------------------

/// Checked direction wrapper shared by `factor_matrix` and `FactorRun`.
pub(crate) fn factor_direction_expression(
    base: CheckedExpr,
    direction: FactorDirection,
    operators: &OperatorRegistry,
) -> Result<CheckedExpr, LabError> {
    match direction {
        FactorDirection::Long => Ok(base),
        FactorDirection::Reverse => operators
            .check_expr(alfars_expr::ast::Expr::Unary {
                op: "neg".to_string(),
                expr: Arc::new(base.normalized().clone()),
            })
            .map_err(|e| LabError::Internal(format!("reverse expression check failed: {e:?}"))),
    }
}

/// Validated inputs of one shared factor panel group.
pub struct FactorPanelInputs {
    pub panel_inputs: Vec<PanelInput>,
    pub window: DateRange,
    pub has_derived_refs: bool,
    pub asof_fields: Vec<FieldName>,
    pub base_fields: Vec<FieldName>,
    pub expr_fields: Vec<FieldName>,
}

/// One assembled panel plus its aligned per-day participation mask.
pub struct FactorPanelAssembly {
    pub panel: Panel,
    pub participation: Option<alfars_expr::eval::Participation>,
    pub window: DateRange,
}

fn materialization_chunks_for_env(
    env: &LabDataEnv,
    window: DateRange,
    chunk_sessions: usize,
) -> Vec<DateRange> {
    if chunk_sessions == 0 {
        return vec![window];
    }
    let Ok(calendar) = env.env.bound_calendar() else {
        return vec![window];
    };
    let days: Vec<Date> = calendar
        .semantics()
        .trading_days_in(window)
        .iter()
        .copied()
        .filter_map(|day| Date::try_from(day).ok())
        .collect();
    chunk_trading_days(&days, chunk_sessions, window)
}

#[allow(
    clippy::too_many_arguments,
    reason = "on-demand chunked materialization carries audit, window, and budget bounds"
)]
pub(crate) fn materialize_on_demand_with_chunk_key(
    env: &mut LabDataEnv,
    handle: &DatasetHandle,
    window: DateRange,
    audit: &mut AuditEngine,
    audit_key: &str,
    cap: Option<u64>,
    chunk_sessions: usize,
) -> Result<(), LabError> {
    if env.env.registry.find(handle).is_some() {
        return materialize_physical_on_demand_key(
            env,
            handle,
            window,
            audit,
            audit_key,
            cap,
            chunk_sessions,
        );
    }
    let decl = env
        .env
        .registry
        .composite(handle)
        .ok_or_else(|| {
            LabError::Internal(format!(
                "on-demand materialization target {handle:?} is neither physical nor composite"
            ))
        })?
        .decl
        .clone();
    let mut members: Vec<DatasetHandle> = decl.fields.iter().map(|cf| cf.from).collect();
    members.sort_by_key(|h| h.0);
    members.dedup();
    for member in &members {
        if env.env.archive.try_current_version(member).is_none() {
            materialize_on_demand_with_chunk_key(
                env,
                member,
                window,
                audit,
                audit_key,
                cap,
                chunk_sessions,
            )?;
        }
    }
    let receipt = {
        let LabDataEnv { env, pool, .. } = env;
        env.feed
            .stitch_composite(pool, handle, Some(window))
            .map_err(|e| {
                LabError::Internal(format!(
                    "on-demand stitch failed for composite {handle:?}: {e:?}"
                ))
            })?
    };
    audit_materialization_key(audit, audit_key, &decl.name, window, &receipt.version)
}

#[allow(
    clippy::too_many_arguments,
    reason = "physical on-demand materialization carries audit, window, and budget bounds"
)]
fn materialize_physical_on_demand_key(
    env: &mut LabDataEnv,
    handle: &DatasetHandle,
    window: DateRange,
    audit: &mut AuditEngine,
    audit_key: &str,
    cap: Option<u64>,
    chunk_sessions: usize,
) -> Result<(), LabError> {
    let name = env.env.registry.descriptor(handle).name.clone();
    let started_unmaterialized = env.env.archive.try_current_version(handle).is_none();
    let chunks = materialization_chunks_for_env(env, window, chunk_sessions);
    let outcome = (|| -> Result<DataVersion, LabError> {
        let mut peak = 0_u64;
        let mut last_version: Option<DataVersion> = None;
        for chunk in &chunks {
            let before = env.pool.retained_data_bytes();
            let (_, receipt) = sync_dataset(env, &name, Some(*chunk), SyncMode::Incremental)?;
            let after = env.pool.retained_data_bytes();
            let growth = after.saturating_sub(before);
            let estimate = after.saturating_add(growth.saturating_mul(2));
            peak = peak.max(estimate);
            if let Some(cap) = cap
                && estimate > cap
            {
                return Err(LabError::ResourceLimit {
                    detail: format!(
                        "on-demand Data materialization for {name:?} needs at least {estimate} bytes (retained {after} + bounded {chunk_sessions}-session chunk transient); max_task_allocation_bytes is {cap}"
                    ),
                });
            }
            if !receipt.receipt.version.fingerprint.is_empty() {
                last_version = Some(receipt.receipt.version);
            }
        }
        let retained = env.pool.retained_data_bytes();
        let peak = peak.max(retained);
        env.data_materialization_peak_bytes =
            Some(env.data_materialization_peak_bytes.unwrap_or(0).max(peak));
        last_version
            .or_else(|| env.env.archive.try_current_version(handle))
            .ok_or_else(|| {
                LabError::Internal(format!(
                    "on-demand materialization for {name:?} published no version"
                ))
            })
    })();
    match outcome {
        Ok(version) => audit_materialization_key(audit, audit_key, &name, window, &version),
        Err(error) => {
            if started_unmaterialized && env.env.archive.try_current_version(handle).is_some() {
                env.pool.clear_rows(handle);
                let _ = env.env.archive.discard_dataset_versions(handle);
            }
            Err(error)
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "bounded PoolRef slice mirrors on-demand materialization bounds"
)]
fn pool_ref_slice_key(
    env: &mut LabDataEnv,
    pool_ref: &PoolRef,
    expr_fields: &[FieldName],
    audit: &mut AuditEngine,
    audit_key: &str,
    research_ctx: ResearchCtx,
    cap: Option<u64>,
    projected: bool,
    max_threads: Option<usize>,
) -> Result<ColumnSlice, LabError> {
    let start = parse_date(&pool_ref.window.0)?;
    let end = parse_date(&pool_ref.window.1)?;
    let window = DateRange::new(start, end)
        .ok_or_else(|| LabError::Internal("PoolRef window start > end".into()))?;
    let instrument = alfars_data::storage::sources::stable_instrument_id(&pool_ref.instrument);
    let handle = env.env.registry.resolve(&pool_ref.dataset).map_err(|e| {
        LabError::Internal(format!(
            "PoolRef dataset {:?} not registered: {e:?}",
            pool_ref.dataset
        ))
    })?;
    let physical = env.env.registry.find(&handle);
    for dep in expr_fields {
        let (_, name) = alfars_expr::ast::split_field(dep.as_str());
        if !pool_ref.columns.iter().any(|c| c == name) {
            return Err(LabError::Internal(format!(
                "PoolRef columns {:?} miss expression dependency {:?} (declared columns must cover the expression field dependencies)",
                pool_ref.dataset, name
            )));
        }
    }
    let columns: Vec<FieldName> = pool_ref
        .columns
        .iter()
        .map(|c| FieldName::new(c.clone()))
        .collect();
    let ctx = VisibilityCtx::Research(research_ctx);
    let retry_err = |e: DataError| {
        LabError::Internal(format!(
            "PoolRef slice failed for {:?} after on-demand materialization (retried once, no loop): {e:?}",
            pool_ref.dataset
        ))
    };
    if physical.is_some() {
        if projected {
            let proj_names: Vec<String> = expr_fields
                .iter()
                .map(|dep| alfars_expr::ast::split_field(dep.as_str()).1.to_string())
                .collect();
            materialize_dataset_columns_on_demand(
                env,
                &pool_ref.dataset,
                window,
                &proj_names,
                Some((audit, audit_key)),
                cap,
                max_threads,
            )?;
            return env
                .pool
                .slice(&ctx, &handle, instrument, window, &columns)
                .map_err(retry_err);
        }
        if env.env.archive.try_current_version(&handle).is_none() {
            materialize_on_demand_with_chunk_key(
                env,
                &handle,
                window,
                audit,
                audit_key,
                cap,
                ON_DEMAND_SYNC_CHUNK_SESSIONS,
            )?;
            return env
                .pool
                .slice(&ctx, &handle, instrument, window, &columns)
                .map_err(retry_err);
        }
    } else {
        match env.pool.slice(&ctx, &handle, instrument, window, &columns) {
            Ok(slice) => return Ok(slice),
            Err(DataError::Unmaterialized { .. } | DataError::StaleComposite { .. }) => {
                materialize_on_demand_with_chunk_key(
                    env,
                    &handle,
                    window,
                    audit,
                    audit_key,
                    cap,
                    ON_DEMAND_SYNC_CHUNK_SESSIONS,
                )?;
                return env
                    .pool
                    .slice(&ctx, &handle, instrument, window, &columns)
                    .map_err(retry_err);
            }
            Err(e) => {
                return Err(LabError::Internal(format!(
                    "PoolRef slice failed for {:?}: {e:?}",
                    pool_ref.dataset
                )));
            }
        }
    }
    env.pool
        .slice(&ctx, &handle, instrument, window, &columns)
        .map_err(|e| {
            LabError::Internal(format!(
                "PoolRef slice failed for {:?}: {e:?}",
                pool_ref.dataset
            ))
        })
}

#[allow(
    clippy::too_many_arguments,
    reason = "panel input resolution carries audit, frequency, cutoff, and budget parameters"
)]
pub(crate) fn resolve_factor_panel_inputs_key(
    env: &mut LabDataEnv,
    refs: &FactorDataRefs,
    referenced_fields: &[FieldName],
    frequency: Frequency,
    audit: &mut AuditEngine,
    audit_key: &str,
    research_ctx: ResearchCtx,
    allocation_cap: Option<u64>,
    projected: bool,
    max_threads: Option<usize>,
) -> Result<FactorPanelInputs, LabError> {
    let mut expr_fields: Vec<FieldName> = referenced_fields
        .iter()
        .filter_map(|field| {
            let (_, name) = alfars_expr::ast::split_field(field.as_str());
            (name != "symbol").then(|| FieldName::new(name))
        })
        .collect();
    if expr_fields.is_empty()
        && let Some(first_input) = refs.inputs.first()
    {
        for col in &first_input.pool.columns {
            expr_fields.push(FieldName::new(col));
        }
    }
    let asof_fields: Vec<FieldName> = expr_fields
        .iter()
        .filter(|field| field.as_str().ends_with("_asof"))
        .cloned()
        .collect();
    let base_fields: Vec<FieldName> = expr_fields
        .iter()
        .filter(|field| !field.as_str().ends_with("_asof"))
        .cloned()
        .collect();
    let base_has_adj_factor = frequency == Frequency::D1
        && refs.inputs.iter().any(|input| {
            env.env
                .registry
                .resolve(&input.pool.dataset)
                .ok()
                .filter(|handle| !env.env.registry.is_q1_asof(handle))
                .and_then(|handle| env.env.registry.panel_metadata(&handle).ok())
                .is_some_and(|meta| {
                    meta.contract
                        .fields
                        .iter()
                        .any(|field| field.name.as_str() == "adj_factor")
                })
        });
    let base_price_basis = if base_has_adj_factor {
        PanelPriceBasis::BackwardAdjusted {
            anchor: AdjustmentAnchor::Cumulative,
        }
    } else {
        PanelPriceBasis::Raw
    };
    let required_base_physical =
        alfars_data::required_physical_input_fields(&base_fields, base_price_basis);
    let mut has_derived_refs = false;
    let mut panel_inputs = Vec::new();
    let mut panel_window: Option<DateRange> = None;
    let mut probed_datasets: std::collections::HashSet<DatasetHandle> =
        std::collections::HashSet::new();
    for input in &refs.inputs {
        let pool_ref = &input.pool;
        let start = parse_date(&pool_ref.window.0)?;
        let end = parse_date(&pool_ref.window.1)?;
        let window = DateRange::new(start, end)
            .ok_or_else(|| LabError::Internal("FactorRun invalid PoolRef window".into()))?;
        if panel_window
            .replace(window)
            .is_some_and(|seen| seen != window)
        {
            return Err(LabError::Internal(
                "FactorRun PoolRef inputs must share one exact window".into(),
            ));
        }
        let dataset = env
            .env
            .registry
            .resolve(&pool_ref.dataset)
            .map_err(|error| {
                LabError::Internal(format!(
                    "FactorRun dataset {:?} not registered: {error:?}",
                    pool_ref.dataset
                ))
            })?;
        if frequency == Frequency::Q1 {
            let metadata = env.env.registry.panel_metadata(&dataset).map_err(|error| {
                LabError::Internal(format!(
                    "FactorRun dataset {:?} metadata: {error:?}",
                    pool_ref.dataset
                ))
            })?;
            if metadata.frequency != Frequency::Q1 {
                return Err(LabError::Internal(format!(
                    "FactorRun Q1 expression references non-Q1 dataset {:?} ({:?})",
                    pool_ref.dataset, metadata.frequency
                )));
            }
        }
        let derived_dataset = env.env.registry.is_q1_asof(&dataset);
        if derived_dataset {
            has_derived_refs = true;
        }
        if !derived_dataset
            && probed_datasets.insert(dataset)
            && !env.has_onboarding_inputs()
            && frequency != Frequency::Q1
        {
            let probe_fields: &[FieldName] = &required_base_physical;
            let _ = pool_ref_slice_key(
                env,
                pool_ref,
                probe_fields,
                audit,
                audit_key,
                research_ctx,
                allocation_cap,
                projected,
                max_threads,
            )?;
        }
        let symbol = pool_ref.instrument.clone();
        if refs.universe.is_none()
            && !env.universe_symbols.is_empty()
            && !env.universe_symbols.iter().any(|s| s == &symbol)
        {
            continue;
        }
        let instrument = alfars_data::storage::sources::stable_instrument_id(&symbol);
        let fields: Vec<FieldName> = pool_ref
            .columns
            .iter()
            .map(|field| {
                let (_, name) = alfars_expr::ast::split_field(field);
                FieldName::new(name)
            })
            .collect();
        let required_fields: &[FieldName] = if derived_dataset {
            &asof_fields
        } else {
            &required_base_physical
        };
        for required in required_fields {
            if !fields.iter().any(|field| field == required) {
                return Err(LabError::Internal(format!(
                    "FactorRun dataset {:?} does not cover expression field {:?}",
                    pool_ref.dataset,
                    required.as_str()
                )));
            }
        }
        panel_inputs.push(PanelInput::new(dataset, instrument, fields));
    }
    if asof_fields.is_empty() && has_derived_refs {
        return Err(LabError::Internal(
            "FactorRun q1_asof refs require at least one 1d:<field>_asof expression leaf".into(),
        ));
    }
    if !asof_fields.is_empty() && !has_derived_refs {
        return Err(LabError::Internal(
            "FactorRun expression uses 1d:<field>_asof leaves but no q1-as-of dataset ref was supplied"
                .into(),
        ));
    }
    let window = panel_window.ok_or_else(|| {
        LabError::Internal("FactorRun requires at least one PoolRef input".into())
    })?;
    if panel_inputs.is_empty() {
        return Err(LabError::Internal(
            "FactorRun universe intersection produced no panel inputs".into(),
        ));
    }
    Ok(FactorPanelInputs {
        panel_inputs,
        window,
        has_derived_refs,
        asof_fields,
        base_fields,
        expr_fields,
    })
}

/// Assemble one shared `Panel` and aligned per-day participation mask for a
/// resolved factor group.
pub fn assemble_factor_panel(
    env: &mut LabDataEnv,
    refs: &FactorDataRefs,
    resolved: FactorPanelInputs,
    market: &str,
    frequency: Frequency,
    research_ctx: ResearchCtx,
    panel_budget: Option<u64>,
) -> Result<FactorPanelAssembly, LabError> {
    let FactorPanelInputs {
        panel_inputs,
        window,
        has_derived_refs,
        asof_fields,
        base_fields,
        expr_fields,
    } = resolved;
    let calendar = env.env.bound_calendar().map_err(|error| {
        LabError::Internal(format!(
            "FactorRun requires the config-assembled BoundCalendar: {error:?}"
        ))
    })?;
    let universe = if let Some(mask) = &refs.mask {
        let members: Vec<InstrumentId> = mask
            .axis
            .iter()
            .map(|s| alfars_data::storage::sources::stable_instrument_id(s))
            .collect();
        Some(PoolContract {
            base: PoolBase::Explicit(members),
            include_delisted: false,
            permission_floor: Permission::Full,
            mask_fingerprint: Some(mask.fingerprint.clone()),
        })
    } else if refs.universe.is_some() {
        return Err(LabError::Internal(
            "FactorRun universe reference without a materialized mask — the injection is \
             incomplete (cr-066 fail-closed)"
                .into(),
        ));
    } else if env.universe_symbols.is_empty() {
        None
    } else {
        let mut members: Vec<InstrumentId> = env
            .env
            .symbol_ids
            .iter()
            .filter_map(|(id, symbol)| {
                env.universe_symbols
                    .iter()
                    .any(|candidate| candidate == symbol)
                    .then_some(InstrumentId::new(*id))
            })
            .collect();
        members.sort();
        members.dedup();
        Some(PoolContract {
            base: PoolBase::Explicit(members),
            include_delisted: false,
            permission_floor: Permission::Full,
            mask_fingerprint: None,
        })
    };
    let (as_of, ctx) = research_panel_query(research_ctx)?;
    let use_asof_panel = !asof_fields.is_empty() || has_derived_refs;
    let base_has_adj_factor = frequency == Frequency::D1
        && panel_inputs.iter().any(|input| {
            !env.env.registry.is_q1_asof(&input.dataset())
                && env
                    .env
                    .registry
                    .panel_metadata(&input.dataset())
                    .ok()
                    .is_some_and(|meta| {
                        meta.contract
                            .fields
                            .iter()
                            .any(|field| field.name.as_str() == "adj_factor")
                    })
        });
    let base_price_basis = if base_has_adj_factor {
        PanelPriceBasis::BackwardAdjusted {
            anchor: AdjustmentAnchor::Cumulative,
        }
    } else {
        PanelPriceBasis::Raw
    };
    let panel = if !use_asof_panel {
        let panel_spec = PanelSpec::try_new(
            &env.env.registry,
            &env.env.symbol_ids,
            market.to_string(),
            panel_inputs,
            expr_fields,
            window,
            as_of,
            frequency,
            universe,
            alfars_data::Usage::Research,
            base_price_basis,
        )
        .map_err(|error| LabError::Internal(format!("FactorRun panel spec invalid: {error:?}")))?;
        env.factor_panel(&ctx, &calendar, &panel_spec, panel_budget)
            .map_err(|error| {
                LabError::Internal(format!("FactorRun panel assembly failed: {error:?}"))
            })?
    } else {
        if env.has_onboarding_inputs() {
            return Err(LabError::Internal(
                "FactorRun with q1_asof leaves cannot consume daily onboarding inputs".into(),
            ));
        }
        let base_physical_fields =
            alfars_data::required_physical_input_fields(&base_fields, base_price_basis);
        let mut derived_inputs = Vec::new();
        let mut base_inputs = Vec::new();
        for input in panel_inputs {
            if env.env.registry.is_q1_asof(&input.dataset()) {
                derived_inputs.push(PanelInput::new(
                    input.dataset(),
                    input.instrument(),
                    asof_fields.clone(),
                ));
            } else {
                base_inputs.push(PanelInput::new(
                    input.dataset(),
                    input.instrument(),
                    base_physical_fields.clone(),
                ));
            }
        }
        if derived_inputs.is_empty() {
            return Err(LabError::Internal(
                "FactorRun expression uses 1d:<field>_asof leaves but no q1-as-of dataset input survives the universe filter"
                    .into(),
            ));
        }
        if base_inputs.is_empty() && !base_fields.is_empty() {
            return Err(LabError::Internal(
                "FactorRun expression mixes 1d:<field>_asof and physical D1 leaves but no physical D1 input survives the universe filter"
                    .into(),
            ));
        }
        if !base_inputs.is_empty() && base_fields.is_empty() {
            return Err(LabError::Internal(
                "FactorRun supplied a physical D1 dataset ref but the expression has no physical D1 leaf"
                    .into(),
            ));
        }
        let derived_spec = PanelSpec::try_new(
            &env.env.registry,
            &env.env.symbol_ids,
            market.to_string(),
            derived_inputs,
            asof_fields.clone(),
            window,
            as_of,
            Frequency::D1,
            universe.clone(),
            alfars_data::Usage::Research,
            PanelPriceBasis::Raw,
        )
        .map_err(|error| {
            LabError::Internal(format!("FactorRun q1_asof panel spec invalid: {error:?}"))
        })?;
        let derived_panel = env
            .factor_panel(&ctx, &calendar, &derived_spec, panel_budget)
            .map_err(|error| {
                LabError::Internal(format!(
                    "FactorRun q1_asof panel assembly failed: {error:?}"
                ))
            })?;
        if base_inputs.is_empty() {
            derived_panel
        } else {
            let base_spec = PanelSpec::try_new(
                &env.env.registry,
                &env.env.symbol_ids,
                market.to_string(),
                base_inputs,
                base_fields.clone(),
                window,
                as_of,
                Frequency::D1,
                universe,
                alfars_data::Usage::Research,
                base_price_basis,
            )
            .map_err(|error| {
                LabError::Internal(format!("FactorRun base D1 panel spec invalid: {error:?}"))
            })?;
            let base_panel = env
                .factor_panel(&ctx, &calendar, &base_spec, panel_budget)
                .map_err(|error| {
                    LabError::Internal(format!(
                        "FactorRun base D1 panel assembly failed: {error:?}"
                    ))
                })?;
            alfars_data::panel::align::quarterly::merge_q1_asof_d1_panel(
                &env.env.registry,
                base_panel,
                derived_panel,
            )
            .map_err(|error| {
                LabError::Internal(format!("FactorRun as-of panel merge failed: {error:?}"))
            })?
        }
    };
    let participation = match &refs.mask {
        _ if frequency == Frequency::Q1 => None,
        None => None,
        Some(mask) => {
            let mut by_day: std::collections::BTreeMap<
                Date,
                std::collections::BTreeSet<InstrumentId>,
            > = std::collections::BTreeMap::new();
            for (day, bits) in mask.days.iter().zip(mask.members.iter()) {
                let date = parse_date(day)?;
                let members: std::collections::BTreeSet<InstrumentId> = mask
                    .axis
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| bits.as_bytes().get(*i) == Some(&b'1'))
                    .map(|(_, s)| alfars_data::storage::sources::stable_instrument_id(s))
                    .collect();
                by_day.insert(date, members);
            }
            let members = panel
                .dates()
                .iter()
                .map(|&td| {
                    Date::try_from(td)
                        .ok()
                        .and_then(|d| by_day.get(&d).cloned())
                        .ok_or_else(|| {
                            LabError::Internal(
                                "participation mask day mismatch: panel date absent from the \
                                 mask axis (cr-066 calendar divergence)"
                                    .into(),
                            )
                        })
                })
                .collect::<Result<Vec<_>, _>>()?;
            Some(alfars_expr::eval::Participation {
                members,
                min_count: 0,
                fingerprint: mask.fingerprint.clone(),
            })
        }
    };
    Ok(FactorPanelAssembly {
        panel,
        participation,
        window,
    })
}
