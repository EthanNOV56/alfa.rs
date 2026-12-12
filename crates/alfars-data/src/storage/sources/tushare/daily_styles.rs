//! Bounded, source-owned inputs for the seven daily risk styles
//! (promoted to core L1 `alfars-data` in ADR-024 Stage 1).
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use chrono::Datelike;

use alfars_contracts::market::data_views::{
    DailyStyleInputView, DailyStyleObservationsView, DataViewError, EffectiveChannelView,
    IndustryMembershipView,
};
use alfars_core::time::{Date, DateRange, ResearchCutoff, Timestamp, TradingDate, VisibilityCtx};

use super::backup_listings;
use super::factor_state::{
    StateBenchmark, canonical_execution_set, daily_listing_dates, suspension_sets,
    suspension_source_symbols, whole_day_suspensions,
};
use super::pit_helpers::{PitQuery, SUSPEND_D_SUPPORT_START};
use super::pit_helpers::{compact_cutoff, inspect_file, pit_config, required_pit_snapshot};
use super::pit_neutral_snapshots::BenchmarkUniverseSnapshot;
use super::security_code_history::{SecurityCodeHistorySnapshot, hash_context, snapshot_bytes};
use super::style_inputs::{acquire_style_coverage, materialize_style_inputs};
use super::universe::{UniverseDefinition, shanghai_trading_date};
use super::{hive, legacy_industry};
use crate::{
    AdjustmentAnchor, AssembledDataEnv, DataError, FieldName, InstrumentId, MissingReason, Panel,
    PanelPriceBasis, Pool, Sha256Hasher,
};

pub use alfars_contracts::market::data_views::EffectiveChannelView as EffectiveChannel;

#[derive(Debug)]
pub struct DailyStyleInput {
    pub(crate) observations: DailyStyleObservations,
    pub(crate) benchmark_universe: BenchmarkUniverseSnapshot,
}

#[derive(Debug)]
pub struct DailyStyleObservations {
    pub(crate) at: Timestamp,
    pub(crate) panel: Panel,
    pub(crate) symbols: Vec<String>,
    pub(crate) index_close: Vec<f64>,
    pub(crate) fingerprint: String,
    pub(crate) estimated_allocation_bytes: usize,
    pub(crate) suspension_support: Option<DailyStyleSuspensions>,
    pub(crate) security_code_history: Option<SecurityCodeHistorySnapshot>,
}

#[derive(Debug)]
pub struct DailyStyleSuspensions {
    pub whole_day: Vec<bool>,
    pub before_listing: Vec<bool>,
    pub known: Vec<bool>,
    pub(crate) fingerprint: String,
    pub(crate) allocation_bytes: usize,
    pub(crate) security_code_history: Option<SecurityCodeHistorySnapshot>,
}

impl DailyStyleSuspensions {
    pub fn security_code_history(&self) -> Option<&SecurityCodeHistorySnapshot> {
        self.security_code_history.as_ref()
    }
    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }
    pub fn retained_bytes(&self) -> usize {
        self.whole_day.capacity()
            + self.before_listing.capacity()
            + self.known.capacity()
            + self.fingerprint.capacity()
            + std::mem::size_of::<Self>()
            + snapshot_bytes(self.security_code_history())
    }
}

pub(crate) fn style_suspension_support(
    env: &AssembledDataEnv,
    source: &str,
    dates: &[TradingDate],
    symbols: &[String],
    as_of: Timestamp,
    cap: usize,
    partial: bool,
) -> Result<DailyStyleSuspensions, DataError> {
    let context_budget = env.code_history_budget(source, 2, cap as u64)? as usize;
    let bytes = dates
        .len()
        .checked_mul(symbols.len())
        .and_then(|v| v.checked_mul(3))
        .and_then(|v| v.checked_add(symbols.len() * 1024 + dates.len() * 64 + 65536))
        .and_then(|v| v.checked_add(context_budget))
        .ok_or_else(|| invalid("suspension support allocation overflow"))?;
    if bytes > cap {
        return Err(DataError::ResourceLimit {
            detail: "suspension support exceeds allocation cap".into(),
        });
    }
    let root = env.strict_tushare_root(source)?;
    let security_code_history = env.code_history_snapshot(source, Some(as_of))?;
    let code_history = env.security_code_history(source).map(AsRef::as_ref);
    let cutoff = compact_cutoff(as_of.micros())?;
    let diagnostic_text_bytes = (78_usize + 11 + 36)
        .checked_add(cutoff.len())
        .ok_or_else(|| invalid("suspension diagnostic allocation overflow"))?;
    let diagnostic_bytes = diagnostic_text_bytes
        .checked_add(std::mem::size_of::<String>())
        .and_then(|v| v.checked_add(std::mem::size_of::<DataError>()))
        .and_then(|v| {
            v.checked_add(std::mem::size_of::<(
                &str,
                &std::path::Path,
                &String,
                &usize,
                &usize,
            )>())
        })
        .and_then(|v| v.checked_add(std::mem::size_of::<Option<&str>>()))
        .and_then(|v| v.checked_add(std::mem::size_of::<&str>()))
        .and_then(|v| v.checked_add(std::mem::size_of::<&mut String>()))
        .and_then(|v| v.checked_add(std::mem::size_of::<&str>()))
        .and_then(|v| v.checked_add(3 * std::mem::size_of::<usize>()))
        .ok_or_else(|| invalid("suspension diagnostic allocation overflow"))?;
    let bytes = bytes
        .checked_add(diagnostic_bytes)
        .ok_or_else(|| invalid("suspension support allocation overflow"))?;
    if bytes > cap {
        return Err(DataError::ResourceLimit {
            detail: "suspension support exceeds allocation cap".into(),
        });
    }
    let cfg = pit_config(root.to_str().ok_or_else(|| invalid("non-UTF8 Data root"))?);
    let mut hash = Sha256Hasher::new();
    hash.update(b"alfars.daily-style-suspensions.v1\0");
    hash_context(
        &mut hash,
        "style-suspensions-code-history.v1",
        security_code_history.as_ref(),
    )?;
    hash.update(as_of.micros().to_le_bytes());
    let support_start = SUSPEND_D_SUPPORT_START;
    if partial {
        hash.update(b"qualified-before-table-start.v1\0");
        hash.update(support_start.to_le_bytes());
    }
    let preflight = |table: &str,
                     logical: &std::path::Path,
                     digest: &mut Sha256Hasher|
     -> Result<usize, DataError> {
        let (_, path) = hive::pit_file_as_of(&cfg.join("pit"), table, logical, &cutoff)
            .map_err(|e| invalid(e.to_string()))?
            .ok_or_else(|| {
                let logical = logical.to_string_lossy();
                let mut detail = String::with_capacity(diagnostic_text_bytes);
                detail.push_str("daily styles: ");
                detail.push_str(table);
                detail.push_str(" source not observed by cutoff; logical=");
                detail.push_str(&logical);
                detail.push_str("; cutoff=");
                detail.push_str(&cutoff);
                detail.push_str("; resolver=None");
                DataError::Contract { detail }
            })?;
        let bound = inspect_file(&path, table, digest, (cap - bytes) as u64)?;
        usize::try_from(bound).map_err(|e| invalid(e.to_string()))
    };
    let listing_logical =
        hive::full_logical_path("stock_basic").map_err(|e| invalid(e.to_string()))?;
    let mut peak = preflight("stock_basic", &listing_logical, &mut hash)?;
    let (listing, identity) = daily_listing_dates(&root, &cutoff, (cap - bytes) as u64, false)?;
    if let Some(context) = code_history {
        context.validate_primary_listing_dates(&listing)?;
    }
    let known = symbols
        .iter()
        .map(|s| listing.get(s).map(|d| d.0))
        .collect::<Vec<_>>();
    let missing = symbols
        .iter()
        .zip(&known)
        .filter(|(_, d)| d.is_none())
        .map(|(s, _)| s.clone())
        .collect::<BTreeSet<_>>();
    drop(listing);
    let supplementary = if missing.is_empty() {
        BTreeMap::new()
    } else {
        let (dates, identity, bound) =
            backup_listings::missing_listing_dates(&root, &cutoff, &missing, cap - bytes)?;
        peak = peak.max(bound);
        hash.update(identity.as_bytes());
        dates
    };
    let listed = symbols
        .iter()
        .zip(known)
        .map(|(s, known)| {
            known
                .or_else(|| supplementary.get(s).copied())
                .ok_or_else(|| invalid(format!("stock_basic lacks {s}")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    drop(supplementary);
    let selected = symbols.iter().cloned().collect::<BTreeSet<_>>();
    hash.update(
        serde_json::to_vec(&(source, symbols, identity)).map_err(|e| invalid(e.to_string()))?,
    );
    let mut whole_day = Vec::with_capacity(dates.len() * symbols.len());
    let mut before_listing = Vec::with_capacity(whole_day.capacity());
    let mut known = Vec::with_capacity(whole_day.capacity());
    for day in dates {
        let date = Date::try_from(*day)
            .and_then(chrono::NaiveDate::try_from)
            .map_err(|e| invalid(e.to_string()))?;
        let number =
            i64::from(date.year()) * 10000 + i64::from(date.month()) * 100 + i64::from(date.day());
        let ymd = number.to_string();
        if partial && number < support_start {
            for listed in &listed {
                whole_day.push(false);
                before_listing.push(number < *listed);
                known.push(false);
            }
            hash.update(ymd.as_bytes());
            hash.update(b"unknown-before-registered-support\0");
            continue;
        }
        let logical =
            hive::partition_logical_path("trade_date", &ymd).map_err(|e| invalid(e.to_string()))?;
        peak = peak.max(preflight("suspend_d", &logical, &mut hash)?);
        let query = PitQuery::partition("suspend_d", "trade_date", &ymd, &cutoff)
            .map_err(|e| invalid(e.to_string()))?;
        let (batch, identity, _) = required_pit_snapshot(
            query,
            &cfg,
            &format!("suspend_d/trade_date={ymd}/{ymd}.parquet"),
            true,
        )?;
        if batch.num_rows() > 0 {
            use arrow::datatypes::DataType;
            if !batch.column_by_name("suspend_timing").is_some_and(|v| {
                matches!(
                    v.data_type(),
                    DataType::Null | DataType::Utf8 | DataType::LargeUtf8
                )
            }) {
                return Err(invalid("suspend_d lacks supported timing column"));
            }
        }
        let source_symbols = suspension_source_symbols(&selected, code_history)?;
        suspension_sets(&batch, source_symbols, &ymd, StateBenchmark::Close)?;
        let suspended =
            canonical_execution_set(whole_day_suspensions(&batch, source_symbols), code_history);
        for (symbol, listed) in symbols.iter().zip(&listed) {
            let before = number < *listed;
            if before && suspended.contains(symbol) {
                return Err(invalid(format!(
                    "suspension precedes listing for {symbol} on {ymd}"
                )));
            }
            whole_day.push(suspended.contains(symbol));
            before_listing.push(before);
            known.push(true);
        }
        hash.update(serde_json::to_vec(&(ymd, identity)).map_err(|e| invalid(e.to_string()))?);
    }
    hash.update((whole_day.len() as u64).to_le_bytes());
    for flags in [&whole_day, &before_listing] {
        for chunk in flags.chunks(4096) {
            let mut buffer = [0_u8; 4096];
            for (out, &value) in buffer.iter_mut().zip(chunk) {
                *out = u8::from(value);
            }
            hash.update(&buffer[..chunk.len()]);
        }
    }
    if let Some(context) = code_history {
        context.validate_sources()?;
    }
    Ok(DailyStyleSuspensions {
        whole_day,
        before_listing,
        known,
        fingerprint: hash.finalize_hex(),
        allocation_bytes: bytes + peak,
        security_code_history,
    })
}

impl DailyStyleInput {
    pub fn observations(&self) -> &DailyStyleObservations {
        &self.observations
    }
    pub fn at(&self) -> Timestamp {
        self.observations.at()
    }
    pub fn panel(&self) -> &Panel {
        self.observations.panel()
    }
    pub fn benchmark_universe(&self) -> &BenchmarkUniverseSnapshot {
        &self.benchmark_universe
    }
    pub fn symbols(&self) -> &[String] {
        self.observations.symbols()
    }
    pub fn index_close(&self) -> &[f64] {
        self.observations.index_close()
    }
    pub fn fingerprint(&self) -> &str {
        self.observations.fingerprint()
    }
    pub fn estimated_allocation_bytes(&self) -> usize {
        self.observations.estimated_allocation_bytes()
    }
}

impl DailyStyleObservations {
    pub fn security_code_history(&self) -> Option<&SecurityCodeHistorySnapshot> {
        self.security_code_history.as_ref()
    }
    pub fn suspension_support(&self) -> Option<&DailyStyleSuspensions> {
        self.suspension_support.as_ref()
    }
    pub fn at(&self) -> Timestamp {
        self.at
    }
    pub fn panel(&self) -> &Panel {
        &self.panel
    }
    pub fn symbols(&self) -> &[String] {
        &self.symbols
    }
    pub fn index_close(&self) -> &[f64] {
        &self.index_close
    }
    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }
    pub fn estimated_allocation_bytes(&self) -> usize {
        self.estimated_allocation_bytes
    }
}

pub(super) fn invalid(detail: impl Into<String>) -> DataError {
    DataError::Contract {
        detail: format!("daily styles: {}", detail.into()),
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "daily style input acquisition takes explicit pool, visibility, universe, rebalance time, history window, suspension policy, and memory budget"
)]
pub(super) fn daily_style_input_impl(
    env: &mut AssembledDataEnv,
    pool: &Pool,
    visibility: &VisibilityCtx,
    universe: &UniverseDefinition,
    at: Timestamp,
    history_sessions: usize,
    verified_suspensions: bool,
    max_task_allocation_bytes: usize,
) -> Result<DailyStyleInput, DataError> {
    let as_of = match visibility {
        VisibilityCtx::Research(ctx) => match ctx.cutoff() {
            ResearchCutoff::Instant(bound) => bound
                .micros()
                .checked_sub(1)
                .map(Timestamp::from_micros)
                .ok_or_else(|| invalid("empty cutoff"))?,
            _ => return Err(invalid("an instant Research cutoff is required")),
        },
        _ => return Err(invalid("Research visibility is required")),
    };
    visibility
        .check_query_point(at)
        .map_err(|e| invalid(e.to_string()))?;
    if !(2..=1503).contains(&history_sessions) {
        return Err(invalid("history_sessions must be in 2..=1503"));
    }
    if max_task_allocation_bytes < 64 * 1024 * 1024 {
        return Err(DataError::ResourceLimit {
            detail: "daily styles require at least 64 MiB".into(),
        });
    }
    let day = shanghai_trading_date(at).map_err(|e| invalid(e.to_string()))?;
    let day_date = Date::try_from(day).map_err(|e| invalid(e.to_string()))?;
    let calendar = env.bound_calendar()?;
    let dates = calendar.semantics().trading_days_in(
        DateRange::new(Date::from_days(0), day_date)
            .ok_or_else(|| invalid("invalid rebalance date"))?,
    );
    let Some((&last, prior)) = dates.split_last() else {
        return Err(invalid("rebalance date is not a trading session"));
    };
    if last != day {
        return Err(invalid("rebalance date is not a trading session"));
    }
    let dates = &prior[prior.len().saturating_sub(history_sessions)..];
    if dates.len() < 2 {
        return Err(invalid("at least two prior trading dates are required"));
    }
    let (Some(first_date), Some(last_date)) = (dates.first(), dates.last()) else {
        return Err(invalid("at least two prior trading dates are required"));
    };
    let window = DateRange::new(
        Date::try_from(*first_date).map_err(|e| invalid(e.to_string()))?,
        Date::try_from(*last_date).map_err(|e| invalid(e.to_string()))?,
    )
    .ok_or_else(|| invalid("invalid style history window"))?;
    let lake = env.universe_lake_as_of(Some(as_of))?;
    let selection = lake
        .resolve_selection(universe)
        .map_err(|e| invalid(e.to_string()))?;
    if selection.resolved_base() != "000300.SH" || !selection.sorted_excludes().is_empty() {
        return Err(invalid("requires historical CSI 300 without exclusions"));
    }
    let members: BTreeSet<_> = lake
        .members("000300.SH", &[], day_date)
        .map_err(|e| invalid(e.to_string()))?
        .into_iter()
        .collect();
    if members.is_empty() || members.len() > 5000 {
        return Err(invalid("invalid constituent count"));
    }
    let required: BTreeMap<_, _> = [
        ("close", "CNY"),
        ("adj_factor", "1"),
        ("total_mv", "CNY"),
        ("turnover_rate", "1"),
        ("pb", "1"),
    ]
    .into_iter()
    .map(|(f, u)| (f.into(), u.into()))
    .collect();
    let cap = max_task_allocation_bytes as u64;
    let coverage = acquire_style_coverage(env, universe, &required, window, cap, as_of)?;
    let inputs = materialize_style_inputs(
        env, &coverage, &required, window, as_of, visibility, cap, &members,
    )?;
    let decode_grant = cap
        .checked_sub(inputs.retained_allocation_bytes)
        .and_then(|bytes| usize::try_from(bytes).ok())
        .ok_or_else(|| DataError::ResourceLimit {
            detail: "benchmark decoding has no remaining allocation grant".into(),
        })?;
    benchmark_budget(env, &coverage.source, as_of, &[day], decode_grant)?;
    let lake = env.universe_lake_as_of(Some(as_of))?;
    let benchmark_universe = lake
        .historical_benchmark_universe(pool, visibility, &selection, at)
        .map_err(|e| invalid(e.to_string()))?;
    let ids = &benchmark_universe.pool_snapshot().members;
    let symbols = ids
        .iter()
        .map(|id| {
            env.symbol_ids
                .get(&id.as_u64())
                .cloned()
                .ok_or_else(|| invalid("benchmark symbol missing from Data authority"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if symbols.iter().cloned().collect::<BTreeSet<_>>() != members {
        return Err(invalid(
            "benchmark constituents changed during input acquisition",
        ));
    }
    let metadata = benchmark_universe
        .logical_owner_bytes()
        .map_err(|e| invalid(e.to_string()))?
        + symbols
            .iter()
            .map(|s| s.len() + std::mem::size_of::<String>())
            .sum::<usize>()
        + 4096
        + dates.len() * 64
        + ids.len() * 2048
        + 2 * snapshot_bytes(inputs.security_code_history());
    let remaining = cap
        .checked_sub(inputs.retained_allocation_bytes)
        .and_then(|v| v.checked_sub(metadata as u64))
        .ok_or_else(|| DataError::ResourceLimit {
            detail: "daily style source owners exceed allocation cap".into(),
        })?;
    let fields: Vec<_> = ["close", "total_mv", "turnover_rate", "pb"]
        .map(FieldName::new)
        .into();
    let panel = inputs.research_execution_panel(
        env,
        &fields,
        PanelPriceBasis::BackwardAdjusted {
            anchor: AdjustmentAnchor::FirstValid,
        },
        window,
        ids,
        remaining / 2,
    )?;
    let index = inputs.research_index_close(env, &coverage.source, panel.dates(), remaining / 2)?;
    let mut estimated_allocation_bytes = metadata
        + panel.dates().len()
            * ids.len()
            * 4
            * (std::mem::size_of::<f64>() + std::mem::size_of::<Option<MissingReason>>());
    if estimated_allocation_bytes > max_task_allocation_bytes {
        return Err(DataError::ResourceLimit {
            detail: "daily style input exceeds allocation cap".into(),
        });
    }
    let suspension_support = if verified_suspensions {
        let available = max_task_allocation_bytes
            .checked_sub(estimated_allocation_bytes)
            .and_then(|v| v.checked_sub(inputs.retained_allocation_bytes as usize))
            .ok_or_else(|| DataError::ResourceLimit {
                detail: "style suspension support has no remaining grant".into(),
            })?;
        let support = style_suspension_support(
            env,
            &coverage.source,
            panel.dates(),
            &symbols,
            as_of,
            available,
            false,
        )?;
        estimated_allocation_bytes += support.allocation_bytes;
        Some(support)
    } else {
        None
    };
    let mut hash = Sha256Hasher::new();
    hash.update(b"alfars.daily-style-input.v1\0");
    let security_code_history = inputs.security_code_history().cloned();
    if benchmark_universe.security_code_history() != security_code_history.as_ref()
        || suspension_support.as_ref().is_some_and(|support| {
            support.security_code_history() != security_code_history.as_ref()
        })
    {
        return Err(invalid(
            "style input components have different code-history contexts",
        ));
    }
    hash_context(
        &mut hash,
        "style-input-code-history.v1",
        security_code_history.as_ref(),
    )?;
    hash.update(at.micros().to_le_bytes());
    hash.update(panel.version().fingerprint().as_bytes());
    hash.update(benchmark_universe.fingerprint().as_bytes());
    hash.update(index.content_fingerprint.as_bytes());
    if let Some(support) = &suspension_support {
        hash.update(support.fingerprint.as_bytes());
    }
    Ok(DailyStyleInput {
        observations: DailyStyleObservations {
            at,
            panel,
            symbols,
            index_close: index.close,
            fingerprint: hash.finalize_hex(),
            estimated_allocation_bytes,
            suspension_support,
            security_code_history,
        },
        benchmark_universe,
    })
}

impl DailyStyleObservationsView for DailyStyleObservations {
    fn at(&self) -> Timestamp {
        self.at()
    }

    fn instruments(&self) -> &[InstrumentId] {
        self.panel().instruments()
    }

    fn dates(&self) -> &[TradingDate] {
        self.panel().dates()
    }

    fn observation_cutoff(&self) -> Timestamp {
        self.panel().version().as_of()
    }

    fn symbols(&self) -> &[String] {
        self.symbols()
    }

    fn index_close(&self) -> &[f64] {
        self.index_close()
    }

    fn fingerprint(&self) -> &str {
        self.fingerprint()
    }

    fn estimated_allocation_bytes(&self) -> usize {
        self.estimated_allocation_bytes()
    }

    fn has_suspension_support(&self) -> bool {
        self.suspension_support().is_some()
    }

    fn suspension_whole_day(&self) -> Option<&[bool]> {
        self.suspension_support()
            .map(|support| support.whole_day.as_slice())
    }

    fn suspension_before_listing(&self) -> Option<&[bool]> {
        self.suspension_support()
            .map(|support| support.before_listing.as_slice())
    }

    fn suspension_known(&self) -> Option<&[bool]> {
        self.suspension_support()
            .map(|support| support.known.as_slice())
    }

    fn field_values(&self, name: &str) -> Result<&[f64], DataViewError> {
        self.panel()
            .field_values(&FieldName::new(name))
            .map_err(|e| DataViewError::new(e.to_string()))
    }

    fn field_missing(&self, name: &str) -> Result<&[Option<MissingReason>], DataViewError> {
        self.panel()
            .field_missing(&FieldName::new(name))
            .map_err(|e| DataViewError::new(e.to_string()))
    }

    fn effective_channel(&self, name: &str) -> Result<EffectiveChannelView<'_>, DataViewError> {
        effective_channel(self, name).map_err(|e| DataViewError::new(e.to_string()))
    }
}

impl DailyStyleInputView for DailyStyleInput {
    fn observations_view(&self) -> &dyn DailyStyleObservationsView {
        self.observations()
    }

    fn industries_view(&self) -> &dyn IndustryMembershipView {
        self.benchmark_universe().industries()
    }

    fn estimated_allocation_bytes(&self) -> usize {
        self.estimated_allocation_bytes()
    }
}

pub fn effective_channel<'a>(
    input: &'a DailyStyleObservations,
    name: &str,
) -> Result<EffectiveChannel<'a>, DataError> {
    let panel = input.panel();
    let field = FieldName::new(name);
    let source = panel
        .field_values(&field)
        .map_err(|e| invalid(e.to_string()))?;
    let source_missing = panel
        .field_missing(&field)
        .map_err(|e| invalid(e.to_string()))?;
    let mut result = EffectiveChannel {
        values: Cow::Borrowed(source),
        missing: Cow::Borrowed(source_missing),
        derived: Vec::new(),
    };
    let Some(support) = input.suspension_support() else {
        return Ok(result);
    };
    if support.whole_day.len() != source.len()
        || support.before_listing.len() != source.len()
        || support.known.len() != source.len()
    {
        return Err(invalid("suspension source axes differ"));
    }
    result.derived.resize(source.len(), false);
    let n = panel.instruments().len();
    for i in 0..n {
        let mut previous = None;
        for t in 0..panel.dates().len() {
            let j = t * n + i;
            if support.before_listing[j] {
                previous = None;
            } else if source_missing[j].is_none() {
                previous = Some(source[j]);
            } else if support.known[j] && support.whole_day[j] {
                let value = if name == "turnover_rate" {
                    Some(0.0)
                } else {
                    previous
                };
                if let Some(value) = value {
                    result.values.to_mut()[j] = value;
                    result.missing.to_mut()[j] = None;
                    result.derived[j] = true;
                }
            } else {
                previous = None;
            }
        }
    }
    Ok(result)
}

fn limited(detail: impl Into<String>) -> DataError {
    DataError::ResourceLimit {
        detail: detail.into(),
    }
}

/// Account for decoded benchmark sources before entering the benchmark owner constructor.
pub(crate) fn benchmark_budget(
    env: &AssembledDataEnv,
    source: &str,
    as_of: Timestamp,
    dates: &[TradingDate],
    cap: usize,
) -> Result<usize, DataError> {
    let root = env.strict_tushare_root(source)?;
    let cutoff = compact_cutoff(as_of.micros())?;
    let cfg = pit_config(root.to_str().ok_or_else(|| invalid("non-UTF8 root"))?);
    let mut budget =
        512 * 1024 * 1024usize + env.code_history_budget(source, 4, cap as u64)? as usize;
    if budget > cap {
        return Err(limited("benchmark source workspace exceeds cap"));
    }
    let mut hash = Sha256Hasher::new();
    let mut inspect = |table: &str, logical: std::path::PathBuf| -> Result<(), DataError> {
        let (_, path) = hive::pit_file_as_of(&cfg.join("pit"), table, &logical, &cutoff)
            .map_err(|e| invalid(e.to_string()))?
            .ok_or_else(|| invalid(format!("missing benchmark source {table}/{logical:?}")))?;
        let bound = inspect_file(&path, table, &mut hash, (cap - budget) as u64)?;
        budget = budget
            .checked_add(usize::try_from(bound).map_err(|e| limited(e.to_string()))?)
            .filter(|b| *b <= cap)
            .ok_or_else(|| limited("benchmark source workspace exceeds cap"))?;
        Ok(())
    };
    inspect(
        "index_weight",
        hive::checkpoint_logical_path("000300.SH").map_err(|e| invalid(e.to_string()))?,
    )?;
    let sw2021_cutoff =
        Date::from_civil(2021, 7, 30).ok_or_else(|| invalid("invalid SW2021 cutoff date"))?;
    for (is_sw2014, taxonomy, table, src) in [
        (true, "index_classify_sw2014", "index_member", "SW2014"),
        (false, "index_classify", "index_member_all", "SW2021"),
    ] {
        if !dates
            .iter()
            .any(|day| (*day < TradingDate::from(sw2021_cutoff)) == is_sw2014)
        {
            continue;
        }
        inspect(
            taxonomy,
            hive::full_logical_path(taxonomy).map_err(|e| invalid(e.to_string()))?,
        )?;
        let snapshot = PitQuery::full(taxonomy, &cutoff)
            .map_err(|e| invalid(e.to_string()))?
            .run(&cfg)
            .map_err(|e| invalid(e.to_string()))?
            .ok_or_else(|| invalid("missing taxonomy"))?;
        let level_rows = hive::bucket_indices(&snapshot.batch, "level")
            .map_err(|e| invalid(e.to_string()))?
            .into_iter()
            .filter(|(level, _)| level.eq_ignore_ascii_case("L2"))
            .flat_map(|(_, rows)| rows)
            .collect::<BTreeSet<_>>();
        let source_rows = hive::bucket_indices(&snapshot.batch, "src")
            .map_err(|e| invalid(e.to_string()))?
            .into_iter()
            .filter(|(name, _)| name.eq_ignore_ascii_case(src))
            .flat_map(|(_, rows)| rows)
            .collect::<BTreeSet<_>>();
        let mut codes = BTreeSet::new();
        for (code, rows) in hive::bucket_indices(&snapshot.batch, "index_code")
            .map_err(|e| invalid(e.to_string()))?
        {
            if !rows
                .iter()
                .any(|row| level_rows.contains(row) && source_rows.contains(row))
            {
                continue;
            }
            codes.insert(code);
        }
        if is_sw2014 {
            legacy_industry::extend_codes(&mut codes);
        }
        for code in codes {
            for status in ["N", "Y"] {
                inspect(
                    table,
                    hive::checkpoint_logical_path(&format!("l2_{code}_{status}"))
                        .map_err(|e| invalid(e.to_string()))?,
                )?;
            }
        }
    }
    Ok(budget)
}

impl DailyStyleInput {
    pub fn daily_returns(
        &self,
        lookback: usize,
        minimum: usize,
        cap: usize,
    ) -> Result<super::pit_neutral_snapshots::DailyReturnSnapshot, DataError> {
        check_style_return_budget(self.observations(), self.estimated_allocation_bytes(), cap)?;
        let assets: Vec<_> = self
            .panel()
            .instruments()
            .iter()
            .map(|id| id.as_u64())
            .collect();
        self.daily_returns_for_assets(&assets, lookback, minimum, cap)
    }
    pub fn daily_returns_for_assets(
        &self,
        assets: &[u64],
        lookback: usize,
        minimum: usize,
        cap: usize,
    ) -> Result<super::pit_neutral_snapshots::DailyReturnSnapshot, DataError> {
        style_returns_for_assets(
            self.observations(),
            self.fingerprint(),
            self.benchmark_universe().fingerprint(),
            self.estimated_allocation_bytes(),
            assets,
            lookback,
            minimum,
            cap,
        )
    }
}

fn check_style_return_budget(
    input: &DailyStyleObservations,
    owner_bytes: usize,
    cap: usize,
) -> Result<(), DataError> {
    let n = input.panel().instruments().len();
    let bytes = input
        .panel()
        .dates()
        .len()
        .checked_mul(n)
        .and_then(|v| v.checked_mul(64))
        .and_then(|v| v.checked_add(n.checked_mul(2 * size_of::<u64>())?))
        .and_then(|v| v.checked_add(owner_bytes))
        .ok_or_else(|| DataError::ResourceLimit {
            detail: "style-return allocation overflow".into(),
        })?;
    if bytes > cap {
        return Err(DataError::ResourceLimit {
            detail: "style-return owners exceed cap".into(),
        });
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "PIT neutral snapshot owner boundary requires complete explicit lineage parameters"
)]
pub(crate) fn style_returns_for_assets(
    input: &DailyStyleObservations,
    parent_fingerprint: &str,
    universe_fingerprint: &str,
    owner_bytes: usize,
    assets: &[u64],
    lookback: usize,
    minimum: usize,
    cap: usize,
) -> Result<super::pit_neutral_snapshots::DailyReturnSnapshot, DataError> {
    let invalid = |reason: &str| DataError::PriceUnavailable {
        reason: reason.into(),
    };
    let panel = input.panel();
    let n = panel.instruments().len();
    let h = panel.dates().len();
    check_style_return_budget(input, owner_bytes, cap)?;
    if assets.is_empty() || !assets.windows(2).all(|p| p[0] < p[1]) {
        return Err(invalid(
            "style return subset must be nonempty and strictly ordered",
        ));
    }
    let selected = assets
        .iter()
        .map(|key| {
            panel
                .instruments()
                .binary_search_by_key(key, |id| id.as_u64())
                .map_err(|_| invalid("style return asset is absent from its Data owner"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if minimum < 2 || minimum != lookback || lookback > 1250 || h <= lookback || n == 0 {
        return Err(invalid(
            "style returns require a complete declared prior window",
        ));
    }
    let at_day = shanghai_trading_date(input.at()).map_err(|e| invalid(&e.to_string()))?;
    if panel.dates().last().is_none_or(|d| *d >= at_day) {
        return Err(invalid("style return observations must precede decision"));
    }
    let channel = effective_channel(input, "close")?;
    let complete = |t: usize| {
        selected.iter().all(|&i| {
            let j = t * n + i;
            channel.missing[j].is_none() && channel.values[j].is_finite() && channel.values[j] > 0.0
        })
    };
    let available = (1..h)
        .rev()
        .take_while(|&t| complete(t) && complete(t - 1))
        .count();
    if available < lookback {
        return Err(invalid(&format!(
            "insufficient consecutive complete effective returns: available={available}, required={lookback}"
        )));
    }
    let start = h - lookback;
    let mut values = Vec::with_capacity(lookback * selected.len());
    let mut flags = Vec::with_capacity(lookback * selected.len());
    for t in start..h {
        for &i in &selected {
            let j = t * n + i;
            values.push(channel.values[j] / channel.values[j - n] - 1.0);
            flags.push(
                !channel.derived.is_empty() && (channel.derived[j] || channel.derived[j - n]),
            );
        }
    }
    let lineage = panel
        .version()
        .inputs()
        .first()
        .ok_or_else(|| invalid("empty return source lineage"))?;
    if panel
        .version()
        .inputs()
        .iter()
        .any(|v| v.version().dataset != lineage.version().dataset)
    {
        return Err(invalid("style returns require a single authentic dataset"));
    }
    let mut owner =
        super::pit_neutral_snapshots::DailyReturnSnapshot::from_owner_values_with_lineage(
            panel.dates()[start..].to_vec(),
            assets.to_vec(),
            values,
            input.at(),
            available,
            lookback,
            minimum,
            universe_fingerprint,
            lineage.version().dataset,
            &lineage.version().fingerprint,
            universe_fingerprint,
            &panel.version().as_of().micros().to_string(),
            panel.version().fingerprint(),
            panel.version().calendar().content_fingerprint(),
            input.security_code_history().cloned(),
        )?;
    owner.with_style_suspension_lineage(parent_fingerprint, flags)?;
    Ok(owner)
}
