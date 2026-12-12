//! Core data environment (`LabDataEnv`), date/universe helpers, on-demand column
//! materialization, and factor data reference carriers.

use std::any::Any;
use std::sync::Arc;

use alfars_audit::{AuditEngine, AuditEventKind, AuditPayload};
use alfars_core::ids::{DataVersion, DatasetHandle};
use alfars_core::time::{
    Date, DateRange, Frequency, ResearchCtx, ResearchCutoff, Timestamp, VisibilityCtx,
};
use alfars_data::{
    AssembledDataEnv, BoundCalendar, DataError, InstrumentSymbol, Panel, PanelSpec, Pool, SyncMode,
    SyncReceipt,
};
use chrono::Datelike;

use crate::error::LabError;

pub(super) const ON_DEMAND_SYNC_CHUNK_SESSIONS: usize = 20;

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
