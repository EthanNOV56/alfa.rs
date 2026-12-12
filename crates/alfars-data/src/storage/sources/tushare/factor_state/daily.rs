//! Daily tradable-state cell synthesis, execution coverage inspection, and `AssembledDataEnv` hook (L1).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

#[cfg(test)]
use alfars_core::time::Date;
use alfars_core::time::Timestamp;
use arrow::record_batch::RecordBatch;
use chrono::Datelike;

use super::super::pit_helpers;
#[cfg(test)]
use super::resolve::{
    cell_str, daily_listing_dates, listing_civil_date, published_limit_for_cell,
    source_configuration_fingerprint, suspension_row_blocks_benchmark, timing_blocks_benchmark,
};
use super::resolve::{
    execution_listing_dates, is_delisted_on, parquet, published_limit_map,
    published_limit_snapshot, published_limit_with_listing, suspension_sets, trading_day_micros,
    whole_day_suspensions,
};
#[cfg(test)]
use super::types::{
    CalendarAnnualization, CanonicalDailyTradableState, PublishedLimitSide, PublishedLimitSnapshot,
    StablePanelVersion, payload_hash,
};
use super::types::{
    CnListedSecurityScope, DailyCutoff, DailyTradableCell, DailyTradableState, ListingSnapshot,
    MarketTradableState, ParticipationState, PublishedLimitCell, PublishedLimitObservation,
    PublishedLimitSourceCaliber, StablePriceBasis, StateBenchmark, TerminalEvidenceSource,
    TerminalEvidenceUnavailableReason, VersionedPanelInput, daily_state_owner_bound, state_error,
    state_resource, state_vec,
};
use crate::storage::config::AssembledDataEnv;
use crate::storage::sources::tushare::hive::partition_file;
use crate::{DataError, Sha256Hasher};

// One cell decoder for coverage and execution. Exterior instruments may still
// be held while liquidation is pending, so their market state is not skipped.
#[allow(
    clippy::too_many_arguments,
    reason = "factor state builder preserves exact PIT lineage and budget arguments"
)]
fn market_state_for_cell(
    symbol: &str,
    ymd: &str,
    listing: &BTreeMap<String, (i64, Option<i64>)>,
    participation: ParticipationState,
    observation: &PublishedLimitObservation,
    suspended: &BTreeSet<String>,
    price: f64,
) -> Result<Option<MarketTradableState>, DataError> {
    let (list_date, delist_date) = listing
        .get(symbol)
        .ok_or_else(|| state_error(format!("stock_basic lacks listing row for {symbol}")))?;
    let numeric_day = ymd
        .parse::<i64>()
        .map_err(|error| state_error(format!("invalid trading date {ymd}: {error}")))?;
    if numeric_day < *list_date {
        if participation == ParticipationState::InUniverse {
            return Err(state_error(format!(
                "in-universe cell predates listing for {symbol} on {ymd}"
            )));
        }
        return Ok(None);
    }
    if is_delisted_on(numeric_day, *delist_date) {
        return Ok(Some(MarketTradableState::Delisted));
    }
    if suspended.contains(symbol) {
        return Ok(Some(MarketTradableState::Suspended));
    }
    if !price.is_finite() || price <= 0.0 {
        return if participation == ParticipationState::OutsideParticipation {
            Ok(None)
        } else {
            Err(state_error(format!(
                "raw state benchmark missing/invalid for {symbol} on {ymd}"
            )))
        };
    }
    let PublishedLimitObservation::Published { up, down } = observation else {
        // CR-199: the NotRequired* observations exist to say this cell needs no
        // limit. Outside participation that is the whole story: no tradable
        // state, no error. A universe member still fails closed, because the
        // per-day universe guarantees it is older than the listing window.
        if participation == ParticipationState::OutsideParticipation {
            return Ok(None);
        }
        return Err(state_error(format!(
            "participating cell lacks published limits for {symbol} on {ymd}"
        )));
    };
    Ok(Some(
        if up
            .bound()
            .is_some_and(|bound| price.to_bits() == bound.to_bits())
        {
            MarketTradableState::LimitUp
        } else if down
            .bound()
            .is_some_and(|bound| price.to_bits() == bound.to_bits())
        {
            MarketTradableState::LimitDown
        } else {
            MarketTradableState::Normal
        },
    ))
}

/// Published limits use each admitted issuer's source-supplier rule.
pub(crate) fn execution_source_symbols<'a>(
    symbols: &'a BTreeSet<String>,
    ymd: &str,
    context: Option<&super::super::security_code_history::SecurityCodeHistory>,
) -> Result<std::borrow::Cow<'a, BTreeSet<String>>, DataError> {
    let Some(context) = context else {
        return Ok(std::borrow::Cow::Borrowed(symbols));
    };
    let naive =
        chrono::NaiveDate::parse_from_str(ymd, "%Y%m%d").map_err(|e| state_error(e.to_string()))?;
    let date =
        alfars_core::time::Date::from_civil(naive.year(), naive.month() as u8, naive.day() as u8)
            .ok_or_else(|| state_error("invalid execution source date"))?;
    if symbols
        .iter()
        .any(|symbol| context.canonical_symbol(symbol) != symbol)
    {
        return Err(state_error(
            "execution axis contains a previous security code",
        ));
    }
    Ok(std::borrow::Cow::Owned(
        symbols
            .iter()
            .map(|symbol| context.limit_symbol(symbol, date).to_owned())
            .collect(),
    ))
}

/// Suspension history uses canonical source codes on every original date.
pub(crate) fn suspension_source_symbols<'a>(
    symbols: &'a BTreeSet<String>,
    context: Option<&super::super::security_code_history::SecurityCodeHistory>,
) -> Result<&'a BTreeSet<String>, DataError> {
    if context.is_some_and(|context| {
        symbols
            .iter()
            .any(|symbol| !context.suspension_symbol_is_selected(symbol))
    }) {
        return Err(state_error(
            "suspension axis contains a previous security code",
        ));
    }
    Ok(symbols)
}

pub(crate) fn canonical_execution_set(
    selected: BTreeSet<String>,
    context: Option<&super::super::security_code_history::SecurityCodeHistory>,
) -> BTreeSet<String> {
    match context {
        None => selected,
        Some(context) => selected
            .into_iter()
            .map(|symbol| context.canonical_symbol(&symbol).to_owned())
            .collect(),
    }
}

fn canonical_execution_map<T>(
    selected: BTreeMap<String, T>,
    context: Option<&super::super::security_code_history::SecurityCodeHistory>,
) -> Result<BTreeMap<String, T>, DataError> {
    let Some(context) = context else {
        return Ok(selected);
    };
    let mut result = BTreeMap::new();
    for (symbol, value) in selected {
        if result
            .insert(context.canonical_symbol(&symbol).to_owned(), value)
            .is_some()
        {
            return Err(state_error("duplicate canonical execution source row"));
        }
    }
    Ok(result)
}

fn resolved_published_limit_map(
    limits: &RecordBatch,
    symbols: &BTreeSet<String>,
    ymd: &str,
    code_history: Option<&super::super::security_code_history::SecurityCodeHistory>,
    code_change_catalog: Option<&crate::CodeChangeCatalog>,
) -> Result<BTreeMap<String, PublishedLimitObservation>, DataError> {
    if code_history.is_some() {
        let source_symbols = execution_source_symbols(symbols, ymd, code_history)?;
        return canonical_execution_map(
            published_limit_map(limits, &source_symbols, ymd)?,
            code_history,
        );
    }
    if let Some(catalog) = code_change_catalog {
        let numeric_day = ymd
            .parse::<i64>()
            .map_err(|error| state_error(format!("invalid trading date {ymd}: {error}")))?;
        let query_symbols = catalog.limit_query_symbols(symbols, numeric_day)?;
        let raw = published_limit_map(limits, &query_symbols, ymd)?;
        return catalog.resolve_limit_map(raw, symbols, numeric_day, ymd);
    }
    published_limit_map(limits, symbols, ymd)
}

pub fn inspect_daily_execution_coverage(
    root: &Path,
    ymd: &str,
    members: &BTreeSet<String>,
    symbols: &BTreeSet<String>,
    open_prices: &BTreeMap<String, f64>,
    listing: &BTreeMap<String, (i64, Option<i64>)>,
    code_history: Option<&super::super::security_code_history::SecurityCodeHistory>,
) -> Result<(), DataError> {
    let hive = root.join("hive");
    let suspend_path = partition_file(&hive, "suspend_d", "trade_date", ymd)
        .map_err(|e| state_error(e.to_string()))?;
    let suspended = parquet(&suspend_path, "suspend_d")?;
    let limit_path = partition_file(&hive, "stk_limit", "trade_date", ymd)
        .map_err(|e| state_error(e.to_string()))?;
    let limits = parquet(&limit_path, "stk_limit")?;
    let suspension_symbols = suspension_source_symbols(symbols, code_history)?;
    let suspended_at_open = canonical_execution_set(
        suspension_sets(&suspended, suspension_symbols, ymd, StateBenchmark::Open)?.0,
        code_history,
    );
    let whole_day = canonical_execution_set(
        whole_day_suspensions(&suspended, suspension_symbols),
        code_history,
    );
    let limits = resolved_published_limit_map(&limits, symbols, ymd, code_history, None)?;
    for symbol in symbols {
        let participation = if members.contains(symbol) {
            ParticipationState::InUniverse
        } else {
            ParticipationState::OutsideParticipation
        };
        let observation = published_limit_with_listing(
            &limits,
            symbol,
            participation,
            ymd,
            listing,
            whole_day.contains(symbol) && suspended_at_open.contains(symbol),
        )?;
        market_state_for_cell(
            symbol,
            ymd,
            listing,
            participation,
            &observation,
            &suspended_at_open,
            open_prices.get(symbol).copied().unwrap_or(f64::NAN),
        )?;
    }
    Ok(())
}

pub(crate) trait FactorStateEnvImpl {
    fn validate_state_panel_custody(
        &self,
        raw: &VersionedPanelInput,
        cap: u64,
    ) -> Result<(), DataError>;

    fn strict_tushare_root_impl(&self, source_name: &str) -> Result<PathBuf, DataError>;

    fn daily_tradable_state_impl(
        &self,
        raw_benchmark: &VersionedPanelInput,
        participation: &[ParticipationState],
        state_benchmark: StateBenchmark,
        allocation_budget_bytes: u64,
    ) -> Result<DailyTradableState, DataError>;

    fn daily_tradable_state_under_lease_impl(
        &self,
        raw_benchmark: &VersionedPanelInput,
        participation: &[ParticipationState],
        state_benchmark: StateBenchmark,
        allocation_budget_bytes: u64,
        lease: &pit_helpers::FetchLock,
    ) -> Result<DailyTradableState, DataError>;
}

impl FactorStateEnvImpl for AssembledDataEnv {
    fn validate_state_panel_custody(
        &self,
        raw: &VersionedPanelInput,
        cap: u64,
    ) -> Result<(), DataError> {
        let source = &raw.version.calendar.source_name;
        // Existing version clone allowance covers reconstruction, sorted
        // lineage keys and native temporaries. Three extra snapshots cover
        // query comparison, state publication and source revalidation.
        let context_bytes = self.code_history_budget(source, 3, cap)?;
        let required = (daily_state_owner_bound(raw)? as u64)
            .checked_add(context_bytes)
            .ok_or_else(|| state_resource("state custody allocation overflow"))?;
        if required > cap {
            return Err(state_resource(format!(
                "state custody requires {required} bytes; grant {cap}"
            )));
        }
        raw.version.validate_code_history()?;
        if self.code_history_snapshot(
            source,
            Some(Timestamp::from_micros(raw.version.as_of_micros)),
        )? != raw.version.security_code_history
        {
            return Err(state_error(
                "daily state/input code-history context differs",
            ));
        }
        raw.version.try_into_version_for_axes(
            raw.core.dates(),
            raw.core.instruments(),
            &self.registry,
        )?;
        Ok(())
    }

    fn strict_tushare_root_impl(&self, source_name: &str) -> Result<PathBuf, DataError> {
        self.tushare_roots
            .get(source_name)
            .map(PathBuf::from)
            .ok_or_else(|| {
                state_error(format!(
                    "benchmark calendar source {source_name:?} is not one registered Tushare source"
                ))
            })
    }

    /// Materialize the CN daily tradability state from the real Tushare
    /// lake. Timed suspensions cover the declared Open/Close benchmark
    /// inclusively; timed resumptions remain ambiguous and reject.
    fn daily_tradable_state_impl(
        &self,
        raw_benchmark: &VersionedPanelInput,
        participation: &[ParticipationState],
        state_benchmark: StateBenchmark,
        allocation_budget_bytes: u64,
    ) -> Result<DailyTradableState, DataError> {
        if allocation_budget_bytes == 0 {
            return Err(state_resource(
                "daily_tradable_state allocation budget must be positive",
            ));
        }
        self.validate_state_panel_custody(raw_benchmark, allocation_budget_bytes)?;
        let root = self.strict_tushare_root(&raw_benchmark.version.calendar.source_name)?;
        let lease = pit_helpers::FetchLock::acquire(&root)
            .map_err(|e| state_error(format!("daily state source is busy: {e}")))?;
        <Self as FactorStateEnvImpl>::daily_tradable_state_under_lease_impl(
            self,
            raw_benchmark,
            participation,
            state_benchmark,
            allocation_budget_bytes,
            &lease,
        )
    }

    fn daily_tradable_state_under_lease_impl(
        &self,
        raw_benchmark: &VersionedPanelInput,
        participation: &[ParticipationState],
        state_benchmark: StateBenchmark,
        allocation_budget_bytes: u64,
        lease: &pit_helpers::FetchLock,
    ) -> Result<DailyTradableState, DataError> {
        self.validate_state_panel_custody(raw_benchmark, allocation_budget_bytes)?;
        if allocation_budget_bytes == 0 {
            return Err(state_resource(
                "daily_tradable_state allocation budget must be positive",
            ));
        }
        if !matches!(raw_benchmark.version.price_basis, StablePriceBasis::Raw) {
            return Err(state_error(
                "daily tradable-state benchmark must have Raw price basis",
            ));
        }
        let dates = raw_benchmark.core.dates();
        let instruments = raw_benchmark.core.instruments();
        let cells = dates
            .len()
            .checked_mul(instruments.len())
            .ok_or_else(|| state_error("daily tradable-state D*N overflow"))?;
        if participation.len() != cells {
            return Err(state_error(
                "daily tradable-state participation shape mismatch",
            ));
        }
        // Retain native output, metadata and context allowances for public and
        // already-leased callers alike; canonical hashing borrows the output.
        let source_name = raw_benchmark.version.calendar.source_name.as_str();
        let context_budget = self.code_history_budget(source_name, 3, allocation_budget_bytes)?;
        let required = daily_state_owner_bound(raw_benchmark)?
            .checked_add(context_budget as usize)
            .ok_or_else(|| state_resource("state code-history allocation overflow"))?;
        if required as u64 > allocation_budget_bytes {
            return Err(state_resource(format!(
                "daily tradable-state requires {required} bytes, allocation budget is {allocation_budget_bytes}"
            )));
        }
        let prices = raw_benchmark.core.channel_values(0)?;
        let security_code_history = self.code_history_snapshot(
            source_name,
            Some(Timestamp::from_micros(raw_benchmark.version.as_of_micros)),
        )?;
        raw_benchmark.version.validate_code_history()?;
        if security_code_history != raw_benchmark.version.security_code_history {
            return Err(state_error(
                "daily state/input code-history context differs",
            ));
        }
        let code_history = self.security_code_history(source_name).map(AsRef::as_ref);
        let code_change_catalog = self.code_change_catalog(source_name).map(AsRef::as_ref);
        let root = self.strict_tushare_root(source_name)?;
        lease
            .ensure_root(&root)
            .map_err(|e| state_error(e.to_string()))?;
        let hive = root.join("hive");
        let limit_source = published_limit_snapshot(
            &root,
            source_name,
            dates,
            raw_benchmark.version.as_of_micros,
        )?;
        let cutoff = pit_helpers::compact_cutoff(raw_benchmark.version.as_of_micros)?;
        let symbols = instruments
            .iter()
            .map(|instrument| {
                self.symbol_ids
                    .get(&instrument.as_u64())
                    .cloned()
                    .ok_or_else(|| {
                        state_error(format!(
                            "daily tradable-state instrument {:?} has no symbol binding",
                            instrument
                        ))
                    })
            })
            .collect::<Result<Vec<_>, DataError>>()?;
        let symbol_set = symbols.iter().cloned().collect::<BTreeSet<_>>();
        let resolved = execution_listing_dates(
            &root,
            (&cutoff, Some(raw_benchmark.version.as_of_micros)),
            source_name,
            &symbol_set,
            allocation_budget_bytes - required as u64,
            false,
            code_history,
        )?;
        let source_grant = allocation_budget_bytes
            .checked_sub(required as u64)
            .and_then(|n| n.checked_sub(resolved.retained_bytes))
            .ok_or_else(|| state_resource("daily state listing owners exceed source grant"))?;
        let listing_source = ListingSnapshot {
            source_name: source_name.to_string(),
            observed_at: resolved
                .primary_identity
                .0
                .strip_prefix("stock_basic/stock_basic.parquet@")
                .ok_or_else(|| state_error("unexpected listing product identity"))?
                .to_string(),
            run_cutoff_micros: raw_benchmark.version.as_of_micros,
            content_fingerprint: resolved.primary_identity.1,
        };
        let listing = resolved.dates;
        let historical_listing_source = resolved.historical;
        let mut output = state_vec(cells, "daily tradable-state cells")?;
        let mut published_limits = state_vec(cells, "published limit cells")?;
        let mut cutoffs = state_vec(dates.len(), "daily state cutoffs")?;
        for (t, date) in dates.iter().enumerate() {
            let publication_micros = trading_day_micros(*date, 8, 40)?;
            let decision_cutoff_micros = trading_day_micros(*date, 9, 30)?;
            if publication_micros >= decision_cutoff_micros
                || publication_micros > limit_source.run_cutoff_micros
            {
                return Err(state_error(format!(
                    "stk_limit publication is not visible by the decision/run cutoff on {:?}",
                    date
                )));
            }
            let naive = alfars_core::time::Date::try_from(*date)
                .and_then(chrono::NaiveDate::try_from)
                .map_err(|e| state_error(e.to_string()))?;
            let ymd =
                (naive.year() as i64 * 10_000 + naive.month() as i64 * 100 + naive.day() as i64)
                    .to_string();
            let suspend_path = partition_file(&hive, "suspend_d", "trade_date", &ymd)
                .map_err(|e| state_error(e.to_string()))?;
            let limit_path = partition_file(&hive, "stk_limit", "trade_date", &ymd)
                .map_err(|e| state_error(e.to_string()))?;
            if !suspend_path.exists() || !limit_path.exists() {
                return Err(state_error(format!(
                    "daily state partition missing for {ymd}: suspend={} limit={}",
                    suspend_path.exists(),
                    limit_path.exists()
                )));
            }
            let mut daily_hash = Sha256Hasher::new();
            let suspended_bound = pit_helpers::inspect_file(
                &suspend_path,
                "state suspend_d",
                &mut daily_hash,
                source_grant,
            )?;
            let limit_grant = source_grant
                .checked_sub(suspended_bound)
                .ok_or_else(|| state_resource("suspension decoder exceeds state grant"))?;
            pit_helpers::inspect_file(
                &limit_path,
                "state stk_limit",
                &mut daily_hash,
                limit_grant,
            )?;
            let suspend = parquet(&suspend_path, "suspend_d")?;
            let limits = parquet(&limit_path, "stk_limit")?;
            let suspension_symbols = suspension_source_symbols(&symbol_set, code_history)?;
            let suspended = canonical_execution_set(
                suspension_sets(&suspend, suspension_symbols, &ymd, state_benchmark)?.0,
                code_history,
            );
            let whole_day = canonical_execution_set(
                whole_day_suspensions(&suspend, suspension_symbols),
                code_history,
            );
            let limit_by_symbol = resolved_published_limit_map(
                &limits,
                &symbol_set,
                &ymd,
                code_history,
                code_change_catalog,
            )?;
            for (i, symbol) in symbols.iter().enumerate() {
                let cell = t * instruments.len() + i;
                let participation_state = participation[cell];
                let observation = published_limit_with_listing(
                    &limit_by_symbol,
                    symbol,
                    participation_state,
                    &ymd,
                    &listing,
                    whole_day.contains(symbol) && suspended.contains(symbol),
                )?;
                let market = market_state_for_cell(
                    symbol,
                    &ymd,
                    &listing,
                    participation_state,
                    &observation,
                    &suspended,
                    prices[cell],
                )?;
                published_limits.push(PublishedLimitCell {
                    date: *date,
                    instrument: instruments[i],
                    observation,
                });
                output.push(DailyTradableCell {
                    market,
                    participation: participation_state,
                });
            }
            cutoffs.push(DailyCutoff {
                date: *date,
                cutoff_micros: decision_cutoff_micros,
                calendar_fingerprint: raw_benchmark.version.calendar.content_fingerprint.clone(),
            });
        }
        drop(listing);
        if historical_listing_source.is_some() || code_history.is_some() {
            let reopened = execution_listing_dates(
                &root,
                (&cutoff, Some(raw_benchmark.version.as_of_micros)),
                source_name,
                &symbol_set,
                allocation_budget_bytes - required as u64,
                false,
                code_history,
            )?;
            if reopened.historical != historical_listing_source
                || reopened.primary_identity.1 != listing_source.content_fingerprint
                || reopened.primary_identity.0
                    != format!(
                        "stock_basic/stock_basic.parquet@{}",
                        listing_source.observed_at
                    )
            {
                return Err(state_error(
                    "execution listing evidence changed during state materialization",
                ));
            }
        }
        if let Some(context) = code_history {
            context.validate_sources()?;
        }
        let mut wire = DailyTradableState {
            schema_version: "daily-tradable-state.v1".into(),
            state_rule_version: if security_code_history.is_some() {
                "cn-listed-stock-state.v6"
            } else if historical_listing_source.is_some() {
                "cn-listed-stock-state.v5"
            } else {
                "cn-listed-stock-state.v4"
            }
            .into(),
            market: "CN".into(),
            security_scope: CnListedSecurityScope::SseSzseBseListedStock,
            frequency_code: "1d".into(),
            dates: dates.to_vec(),
            instruments: instruments.to_vec(),
            decision_cutoffs: cutoffs,
            cells: output,
            limit_source,
            listing_source: Some(listing_source),
            historical_listing_source,
            security_code_history,
            limit_source_caliber: PublishedLimitSourceCaliber::ReconstructedHistoryAtRunCutoff,
            published_limits,
            mandatory_exit_source: TerminalEvidenceSource::Unavailable {
                reason: TerminalEvidenceUnavailableReason::NotRegisteredForRun,
            },
            terminal_recovery_source: TerminalEvidenceSource::Unavailable {
                reason: TerminalEvidenceUnavailableReason::NotRegisteredForRun,
            },
            delisting_evidence: Vec::new(),
            state_benchmark,
            input_version: raw_benchmark.version.clone(),
            participation_fingerprint: raw_benchmark
                .version
                .participation_fingerprint
                .clone()
                .unwrap_or_else(|| "full-axis".into()),
            payload_fingerprint: String::new(),
        };
        wire.payload_fingerprint = wire.computed_payload_fingerprint()?;
        wire.validate_axes()?;
        Ok(wire)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    fn test_suspended_symbols_at_close(
        batch: &RecordBatch,
        symbols: &[String],
        ymd: &str,
    ) -> Result<Vec<String>, DataError> {
        let mut out = Vec::new();
        for row in 0..batch.num_rows() {
            let Some(code) = super::super::super::universe::cell_str(batch, "ts_code", row) else {
                return Err(state_error(format!("suspend_d row {row} lacks ts_code")));
            };
            if !symbols.iter().any(|s| s == &code) {
                continue;
            }
            let timing = super::super::super::universe::cell_str(batch, "suspend_timing", row);
            let stype = super::super::super::universe::cell_str(batch, "suspend_type", row);
            if suspension_row_blocks_benchmark(
                stype.as_deref(),
                timing.as_deref(),
                &code,
                ymd,
                StateBenchmark::Close,
            )? {
                out.push(code);
            }
        }
        out.sort_unstable();
        out.dedup();
        Ok(out)
    }

    use crate::{FieldName, Master, PanelInput, PanelPriceBasis, PanelSpec, Pool, SyncMode, Usage};
    use alfars_core::time::{Frequency, ProdCtx, VisibilityCtx};
    use serde::de::DeserializeOwned;

    struct RealStateFixture {
        env: AssembledDataEnv,
        pool: Pool,
        input: VersionedPanelInput,
        participation: Vec<ParticipationState>,
    }

    fn real_state_fixture(anchor: &str) -> RealStateFixture {
        real_state_from_daily_fixture(
            anchor,
            crate::testkit::tushare_daily_two_symbols_three_days(anchor).unwrap(),
        )
    }

    fn real_state_from_daily_fixture(
        anchor: &str,
        daily: crate::testkit::TushareDailyFixture,
    ) -> RealStateFixture {
        let crate::testkit::TushareDailyFixture {
            mut env,
            source,
            table,
            factor_table: _,
            symbols,
            window,
            calendar,
            as_of,
        } = daily;
        let (input, pool) = {
            let master = Master::new(&env.archive, &env.registry);
            let pool = env.pool(&master);
            env.feed
                .sync(
                    &pool,
                    &source,
                    &table.1,
                    SyncMode::FullBaseline,
                    Some(window),
                )
                .unwrap_or_else(|error| panic!("{anchor}: real Tushare sync failed: {error:?}"));
            let output_fields = vec![FieldName::new("open")];
            let inputs = symbols
                .iter()
                .map(|symbol| {
                    PanelInput::new(
                        table.1,
                        crate::storage::sources::stable_instrument_id(symbol),
                        output_fields.clone(),
                    )
                })
                .collect::<Vec<_>>();
            let spec = PanelSpec::try_new(
                &env.registry,
                &env.symbol_ids,
                "CN".into(),
                inputs,
                output_fields,
                window,
                as_of,
                Frequency::D1,
                None,
                Usage::Research,
                PanelPriceBasis::Raw,
            )
            .expect("real state PanelSpec");
            let panel = pool
                .panel(&VisibilityCtx::Prod(ProdCtx), calendar.as_ref(), &spec)
                .expect("real state raw-open panel");
            let version = StablePanelVersion::from_runtime(
                panel.version(),
                panel.dates(),
                panel.instruments(),
                &env.registry,
                "1d",
                Some("real-state-participation.v1".into()),
                Some("raw-state-benchmark.v1".into()),
            )
            .expect("stable real panel version");
            (
                VersionedPanelInput {
                    core: panel.core().clone(),
                    version,
                },
                pool,
            )
        };
        let participation = vec![
            ParticipationState::InUniverse;
            input.core.dates().len() * input.core.instruments().len()
        ];
        RealStateFixture {
            env,
            pool,
            input,
            participation,
        }
    }

    fn materialize(fixture: &RealStateFixture) -> DailyTradableState {
        fixture
            .env
            .daily_tradable_state(
                &fixture.input,
                &fixture.participation,
                StateBenchmark::Open,
                128 * 1024 * 1024,
            )
            .expect("real daily state")
    }

    fn canonical_state_parity(state: &DailyTradableState) {
        // The previous implementation is retained only as a small genuine-wire
        // regression reference, never in production resource accounting.
        let mut previous = state.clone();
        previous.payload_fingerprint.clear();
        let expected = serde_json::to_vec(&previous).unwrap();
        assert_eq!(
            serde_json::to_vec(&CanonicalDailyTradableState(state)).unwrap(),
            expected
        );
        assert_eq!(
            state.computed_payload_fingerprint().unwrap(),
            Sha256Hasher::digest_hex(&expected)
        );
    }

    fn genuine_state_suffix(fixture: &RealStateFixture, first: usize) -> VersionedPanelInput {
        let original = &fixture.input;
        let dates = original.core.dates();
        assert!(first > 0 && first < dates.len());
        let fields = vec![FieldName::new("open")];
        let inputs = original
            .version
            .inputs
            .iter()
            .map(|input| {
                PanelInput::new(
                    fixture
                        .env
                        .registry
                        .resolve(&input.source.current.dataset_key)
                        .unwrap(),
                    input.instrument,
                    fields.clone(),
                )
            })
            .collect();
        let spec = PanelSpec::try_new(
            &fixture.env.registry,
            &fixture.env.symbol_ids,
            "CN".into(),
            inputs,
            fields,
            alfars_core::time::DateRange::new(
                Date::try_from(dates[first]).unwrap(),
                Date::try_from(*dates.last().unwrap()).unwrap(),
            )
            .unwrap(),
            Timestamp::from_micros(original.version.as_of_micros),
            Frequency::D1,
            None,
            Usage::Research,
            PanelPriceBasis::Raw,
        )
        .unwrap();
        let calendar = fixture.env.bound_calendar().unwrap();
        // Archive lineage does not retain the Pool's row buffers. Reuse the
        // already synchronized Pool as well as its genuine archive revision.
        let panel = fixture
            .pool
            .panel(&VisibilityCtx::Prod(ProdCtx), calendar.as_ref(), &spec)
            .unwrap();
        assert_eq!(panel.dates(), &dates[first..]);
        assert_eq!(panel.instruments(), original.core.instruments());
        let offset = first
            .checked_mul(original.core.instruments().len())
            .unwrap();
        assert_eq!(
            panel.core().channel_values(0).unwrap().len(),
            original.core.channel_values(0).unwrap()[offset..].len()
        );
        for (actual, expected) in panel
            .core()
            .channel_values(0)
            .unwrap()
            .iter()
            .zip(&original.core.channel_values(0).unwrap()[offset..])
        {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
        assert_eq!(
            panel.core().channel_missing(0).unwrap(),
            &original.core.channel_missing(0).unwrap()[offset..]
        );
        let version = StablePanelVersion::from_runtime(
            panel.version(),
            panel.dates(),
            panel.instruments(),
            &fixture.env.registry,
            "1d",
            original.version.participation_fingerprint.clone(),
            original.version.methodology_version.clone(),
        )
        .unwrap();
        assert_eq!(version.inputs, original.version.inputs);
        assert_eq!(version.calendar, original.version.calendar);
        assert_eq!(version.as_of_micros, original.version.as_of_micros);
        assert_eq!(
            version.security_code_history,
            original.version.security_code_history
        );
        assert_ne!(version.fingerprint, original.version.fingerprint);
        VersionedPanelInput {
            core: panel.core().clone(),
            version,
        }
    }

    fn historical_state_fixture(anchor: &str) -> RealStateFixture {
        historical_state_fixture_on_days(
            anchor,
            [
                Date::from_civil(2011, 1, 4).unwrap(),
                Date::from_civil(2011, 1, 5).unwrap(),
                Date::from_civil(2011, 1, 6).unwrap(),
            ],
        )
    }

    fn historical_state_fixture_on_days(anchor: &str, dates: [Date; 3]) -> RealStateFixture {
        let mut daily = crate::testkit::tushare_daily_historical_symbols_window(
            anchor,
            dates[0],
            dates[2],
            Some(dates.len()),
            &["000001.SZ", "000022.SZ", "000043.SZ", "300114.SZ"],
        )
        .unwrap();
        // The explicit research cutoff admits the retained October observations;
        // the calendar's earlier fetch time is not the research cutoff.
        daily.as_of = Timestamp::from_civil_utc(2026, 10, 4, 3, 22, 30, 0).unwrap();
        let fixture = real_state_from_daily_fixture(anchor, daily);
        assert_eq!(
            fixture
                .input
                .core
                .dates()
                .iter()
                .map(|date| Date::try_from(*date).unwrap())
                .collect::<Vec<_>>(),
            dates,
            "{anchor}: bound panel dates must match the fixed genuine source window"
        );
        fixture
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn daily_state_historical_listing_real() {
        let fixture = historical_state_fixture("daily_state_historical_listing_real");
        let state = materialize(&fixture);
        let suffix_input = genuine_state_suffix(&fixture, 1);
        assert_eq!(state.state_rule_version, "cn-listed-stock-state.v5");
        let requested: BTreeSet<_> = ["000001.SZ", "000022.SZ", "000043.SZ", "300114.SZ"]
            .into_iter()
            .map(crate::storage::sources::stable_instrument_id)
            .collect();
        assert_eq!(
            state.instruments.iter().copied().collect::<BTreeSet<_>>(),
            requested
        );
        assert_eq!(state.dates.len(), 3);
        let supplement = state.historical_listing_source.as_ref().unwrap();
        let expected = BTreeMap::from([
            ("000022.SZ", Date::from_civil(1993, 5, 5).unwrap()),
            ("000043.SZ", Date::from_civil(1994, 9, 28).unwrap()),
            ("300114.SZ", Date::from_civil(2010, 8, 27).unwrap()),
        ]);
        assert_eq!(supplement.dates.len(), expected.len());
        for record in &supplement.dates {
            assert_eq!(record.listing_date, expected[record.symbol.as_str()]);
        }
        let root = fixture
            .env
            .strict_tushare_root(&supplement.source_name)
            .unwrap();
        let symbols: BTreeSet<_> = fixture.env.symbol_ids.values().cloned().collect();
        let cutoff = pit_helpers::compact_cutoff(fixture.input.version.as_of_micros).unwrap();
        let primary = daily_listing_dates(&root, &cutoff, 8 * 1024 * 1024, false).unwrap();
        for symbol in expected.keys() {
            assert!(!primary.0.contains_key(*symbol));
        }
        let coverage_resolution = execution_listing_dates(
            &root,
            (
                &state.listing_source.as_ref().unwrap().observed_at,
                Some(fixture.input.version.as_of_micros),
            ),
            &supplement.source_name,
            &symbols,
            256 * 1024 * 1024,
            true,
            None,
        )
        .unwrap();
        assert_eq!(coverage_resolution.historical.as_ref(), Some(supplement));
        assert_eq!(
            coverage_resolution.dates["000001.SZ"],
            primary.0["000001.SZ"]
        );
        assert!(coverage_resolution.peak_bytes <= 256 * 1024 * 1024);
        let prices = fixture.input.core.channel_values(0).unwrap();
        let m = state.instruments.len();
        for (row, date) in state.dates.iter().enumerate() {
            let ymd = Date::try_from(*date)
                .and_then(chrono::NaiveDate::try_from)
                .unwrap()
                .format("%Y%m%d")
                .to_string();
            let members = symbols.clone();
            let opens = state
                .instruments
                .iter()
                .enumerate()
                .map(|(i, id)| {
                    (
                        fixture.env.symbol_ids[&id.as_u64()].clone(),
                        prices[row * m + i],
                    )
                })
                .collect();
            inspect_daily_execution_coverage(
                &root,
                &ymd,
                &members,
                &symbols,
                &opens,
                &coverage_resolution.dates,
                None,
            )
            .unwrap();
        }
        let exclusive_writer = pit_helpers::FetchLock::acquire_exclusive(&root).unwrap();
        assert!(
            fixture
                .env
                .daily_tradable_state(
                    &fixture.input,
                    &fixture.participation,
                    StateBenchmark::Open,
                    256 * 1024 * 1024
                )
                .is_err(),
            "public entry must fail closed when an exclusive writer holds _fetch.lock"
        );
        drop(exclusive_writer);
        let lease = pit_helpers::FetchLock::acquire(&root).unwrap();
        assert!(
            fixture
                .env
                .daily_tradable_state(
                    &fixture.input,
                    &fixture.participation,
                    StateBenchmark::Open,
                    256 * 1024 * 1024
                )
                .is_ok(),
            "concurrent shared PIT readers must not exclude each other"
        );
        let state_resolution = execution_listing_dates(
            &root,
            (&cutoff, Some(fixture.input.version.as_of_micros)),
            &supplement.source_name,
            &symbols,
            256 * 1024 * 1024,
            false,
            None,
        )
        .unwrap();
        let mut daily_peak = 0;
        for day in &state.dates {
            let ymd = Date::try_from(*day)
                .and_then(chrono::NaiveDate::try_from)
                .unwrap()
                .format("%Y%m%d")
                .to_string();
            let mut hash = Sha256Hasher::new();
            let mut pair = 0;
            for table in ["suspend_d", "stk_limit"] {
                pair += super::super::super::pit_helpers::inspect_file(
                    &partition_file(&root.join("hive"), table, "trade_date", &ymd).unwrap(),
                    table,
                    &mut hash,
                    256 * 1024 * 1024,
                )
                .unwrap();
            }
            daily_peak = daily_peak.max(pair);
        }
        let exact = daily_state_owner_bound(&fixture.input).unwrap() as u64
            + state_resolution
                .peak_bytes
                .max(state_resolution.retained_bytes + daily_peak);
        let borrowed = fixture
            .env
            .daily_tradable_state_under_lease_impl(
                &fixture.input,
                &fixture.participation,
                StateBenchmark::Open,
                exact,
                &lease,
            )
            .unwrap();
        assert_eq!(
            borrowed, state,
            "public and borrowed-lease paths must be exact"
        );
        let suffix_grant = daily_state_owner_bound(&suffix_input).unwrap() as u64
            + state_resolution
                .peak_bytes
                .max(state_resolution.retained_bytes + daily_peak);
        let suffix = fixture
            .env
            .daily_tradable_state_under_lease_impl(
                &suffix_input,
                &fixture.participation[m..],
                StateBenchmark::Open,
                suffix_grant,
                &lease,
            )
            .unwrap();
        assert_eq!(suffix.dates, state.dates[1..]);
        assert_eq!(suffix.instruments, state.instruments);
        assert_eq!(suffix.decision_cutoffs, state.decision_cutoffs[1..]);
        assert_eq!(suffix.cells, state.cells[m..]);
        assert_eq!(suffix.published_limits, state.published_limits[m..]);
        assert_eq!(suffix.listing_source, state.listing_source);
        assert_eq!(
            suffix.historical_listing_source,
            state.historical_listing_source
        );
        assert_eq!(suffix.security_code_history, state.security_code_history);
        assert_eq!(
            suffix.limit_source.source_name,
            state.limit_source.source_name
        );
        assert_eq!(
            suffix.limit_source.source_configuration_fingerprint,
            state.limit_source.source_configuration_fingerprint
        );
        assert_eq!(
            suffix.limit_source.run_cutoff_micros,
            state.limit_source.run_cutoff_micros
        );
        assert_eq!(suffix.limit_source.product, state.limit_source.product);
        assert_eq!(
            suffix.limit_source.source_schema_major,
            state.limit_source.source_schema_major
        );
        assert_eq!(
            suffix.limit_source.source_schema_minor,
            state.limit_source.source_schema_minor
        );
        assert_eq!(suffix.limit_source_caliber, state.limit_source_caliber);
        assert_eq!(suffix.input_version, suffix_input.version);
        assert_ne!(suffix.payload_fingerprint, state.payload_fingerprint);
        canonical_state_parity(&state);
        canonical_state_parity(&suffix);
        assert!(
            daily_state_owner_bound(&suffix_input).unwrap()
                < daily_state_owner_bound(&fixture.input).unwrap()
        );
        assert!(
            matches!(
                fixture.env.daily_tradable_state_under_lease_impl(
                    &fixture.input,
                    &fixture.participation,
                    StateBenchmark::Open,
                    exact - 1,
                    &lease
                ),
                Err(DataError::ResourceLimit { .. })
            ),
            "one byte below actual genuine admission boundary must reject"
        );
        let wrong_root = tempfile::tempdir().unwrap();
        let wrong_lease = pit_helpers::FetchLock::acquire(wrong_root.path()).unwrap();
        assert!(
            fixture
                .env
                .daily_tradable_state_under_lease_impl(
                    &fixture.input,
                    &fixture.participation,
                    StateBenchmark::Open,
                    exact,
                    &wrong_lease
                )
                .is_err()
        );
        if let Some(output) = std::env::var_os("ALFARS_TEST_HISTORICAL_LISTING_DIR") {
            let output = PathBuf::from(output);
            std::fs::create_dir_all(&output).unwrap();
            std::fs::write(
                output.join("state.json"),
                serde_json::to_vec_pretty(&state).unwrap(),
            )
            .unwrap();
            std::fs::write(
                output.join("raw-open.json"),
                serde_json::to_vec(&prices).unwrap(),
            )
            .unwrap();
            std::fs::write(
                output.join("symbols.json"),
                serde_json::to_vec(&fixture.env.symbol_ids).unwrap(),
            )
            .unwrap();
            std::fs::write(output.join("allocation.json"), serde_json::to_vec_pretty(&serde_json::json!({
                "exact_bytes":exact, "one_byte_short_rejected":true,
                "source_peak":state_resolution.peak_bytes,"listing_retained":state_resolution.retained_bytes,
                "daily_pair_peak":daily_peak,"owner_bound":daily_state_owner_bound(&fixture.input).unwrap()
            })).unwrap()).unwrap();
        }
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn daily_state_historical_listing_wire_real() {
        let fixture = historical_state_fixture("daily_state_historical_listing_wire_real");
        let state = materialize(&fixture);
        canonical_state_parity(&state);
        let bytes = serde_json::to_vec(&state).unwrap();
        let reopened: DailyTradableState = serde_json::from_slice(&bytes).unwrap();
        reopened.validate_axes().unwrap();
        assert_eq!(serde_json::to_vec(&reopened).unwrap(), bytes);
        for version in 1..=4 {
            let mut wrong = state.clone();
            wrong.state_rule_version = format!("cn-listed-stock-state.v{version}");
            if version < 3 {
                wrong.listing_source = None;
            }
            wrong.payload_fingerprint = wrong.computed_payload_fingerprint().unwrap();
            assert!(
                wrong.validate_axes().is_err(),
                "old version accepted historical evidence"
            );
        }
        let mut unknown = serde_json::to_value(&state).unwrap();
        unknown["historical_listing_source"]["delist_date"] = serde_json::json!(20190101);
        assert!(serde_json::from_value::<DailyTradableState>(unknown).is_err());
        let old_fixture = real_state_fixture("historical_listing_primary_lower_bound");
        let old = materialize(&old_fixture);
        canonical_state_parity(&old);
        assert_eq!(old.state_rule_version, "cn-listed-stock-state.v4");
        assert!(old.historical_listing_source.is_none());
        assert!(
            !serde_json::to_string(&old)
                .unwrap()
                .contains("historical_listing_source")
        );
        // The historical genuine v6 carrier retains its original v1 history
        // rule and must be rejected by the current strict snapshot validator.
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(
            ".artifacts/verification/security-code-history/consumers-round2/consumers-artifacts/state.json",
        );
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .expect("historical genuine v6 state carrier is required")
            .take(1024 * 1024 + 1)
            .read_to_end(&mut bytes)
            .unwrap();
        assert!(bytes.len() <= 1024 * 1024);
        let historical: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(historical["state_rule_version"], "cn-listed-stock-state.v6");
        assert_eq!(
            historical["security_code_history"]["rule_version"],
            "tushare-security-code-history.v1"
        );
        assert!(serde_json::from_slice::<DailyTradableState>(&bytes).is_err());

        // The separately acquired genuine current carrier is mandatory. Its
        // stored identities are validated unchanged before canonical parity.
        let path = std::env::var_os("ALFARS_TEST_CURRENT_V6_STATE")
            .expect("ALFARS_TEST_CURRENT_V6_STATE must name the genuine current v6 carrier");
        bytes.clear();
        std::fs::File::open(PathBuf::from(path))
            .expect("genuine current v6 state carrier is required")
            .take(1024 * 1024 + 1)
            .read_to_end(&mut bytes)
            .unwrap();
        assert!(bytes.len() <= 1024 * 1024);
        let v6: DailyTradableState = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v6.state_rule_version, "cn-listed-stock-state.v6");
        assert_eq!(
            v6.security_code_history
                .as_ref()
                .unwrap()
                .profile_for_canonical("001914.SZ")
                .unwrap()
                .rule_version(),
            "tushare-security-code-history.v2"
        );
        v6.validate_axes().unwrap();
        canonical_state_parity(&v6);
        assert_eq!(
            v6.computed_payload_fingerprint().unwrap(),
            v6.payload_fingerprint
        );
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn daily_state_historical_listing_rejections_real() {
        // Genuine archived listing evidence cannot replace an absent raw price.
        // Retain the original failed window as a production rejection anchor.
        {
            let missing = historical_state_fixture_on_days(
                "daily_state_historical_listing_missing_price_real",
                [
                    Date::from_civil(2018, 1, 2).unwrap(),
                    Date::from_civil(2018, 1, 3).unwrap(),
                    Date::from_civil(2018, 1, 4).unwrap(),
                ],
            );
            let error = match missing.env.daily_tradable_state(
                &missing.input,
                &missing.participation,
                StateBenchmark::Open,
                128 * 1024 * 1024,
            ) {
                Err(DataError::Internal { reason }) => reason,
                other => panic!("expected genuine missing-price rejection, got {other:?}"),
            };
            assert_eq!(
                error,
                "raw state benchmark missing/invalid for 000022.SZ on 20180102"
            );
            if let Some(output) = std::env::var_os("ALFARS_TEST_HISTORICAL_LISTING_DIR") {
                let output = PathBuf::from(output);
                std::fs::create_dir_all(&output).unwrap();
                let dates = missing
                    .input
                    .core
                    .dates()
                    .iter()
                    .map(|date| Date::try_from(*date).unwrap().days())
                    .collect::<Vec<_>>();
                std::fs::write(
                    output.join("missing-price-rejection.json"),
                    serde_json::to_vec_pretty(&serde_json::json!({
                        "dates": dates, "symbol": "000022.SZ", "error": error
                    }))
                    .unwrap(),
                )
                .unwrap();
            }
        }
        let fixture = historical_state_fixture("daily_state_historical_listing_rejections_real");
        let state = materialize(&fixture);
        for mutation in 0..10 {
            let mut bad = state.clone();
            let evidence = bad.historical_listing_source.as_mut().unwrap();
            let instrument = evidence.dates[0].instrument;
            match mutation {
                0 => evidence.dates.push(evidence.dates[0].clone()),
                1 => evidence.run_cutoff_micros += 1,
                2 => evidence.latest_observation_micros = evidence.run_cutoff_micros + 1,
                3 => evidence.source_name.push_str("_different"),
                4 => {
                    evidence.dates[0].instrument =
                        crate::storage::sources::stable_instrument_id("000001.SZ")
                }
                5 => evidence.dates[0].listing_date = Date::from_civil(2027, 1, 1).unwrap(),
                6 => evidence.dates.clear(),
                7 => evidence.product = "daily".into(),
                8 | 9 => {
                    let index = bad.instruments.binary_search(&instrument).unwrap();
                    bad.cells[index].market = Some(MarketTradableState::Delisted);
                    if mutation == 9 {
                        bad.published_limits[index].observation =
                            PublishedLimitObservation::NotRequiredDelisted {
                                delist_date: Date::try_from(bad.dates[0]).unwrap(),
                            };
                    }
                }
                _ => unreachable!(),
            }
            bad.payload_fingerprint = bad.computed_payload_fingerprint().unwrap();
            assert!(
                bad.validate_axes().is_err(),
                "mutation {mutation} accepted after rehash"
            );
        }
        // Structural corruption of genuine wire metadata, not alternative
        // authoritative listing facts or fabricated market observations.
        let record_index = state
            .historical_listing_source
            .as_ref()
            .unwrap()
            .dates
            .iter()
            .position(|record| {
                let column = state.instruments.binary_search(&record.instrument).unwrap();
                state.cells[column].participation == ParticipationState::InUniverse
                    && state.cells[column].market.is_some()
            })
            .expect("genuine historical first-row participation witness");
        let mut before = state.clone();
        before.historical_listing_source.as_mut().unwrap().dates[record_index].listing_date =
            Date::try_from(state.dates[1]).unwrap();
        before.payload_fingerprint = before.computed_payload_fingerprint().unwrap();
        assert!(
            matches!(before.validate_axes(), Err(DataError::Internal { reason })
            if reason == "historical listing cannot establish terminal or pre-listing participation")
        );
        let mut equal = state.clone();
        equal.historical_listing_source.as_mut().unwrap().dates[record_index].listing_date =
            Date::try_from(state.dates[0]).unwrap();
        equal.payload_fingerprint = equal.computed_payload_fingerprint().unwrap();
        equal
            .validate_axes()
            .expect("structural listing-day equality uses strict before comparison");
        let mut invalid = state.clone();
        invalid.historical_listing_source.as_mut().unwrap().dates[record_index].listing_date =
            Date::from_days(u32::MAX);
        invalid.payload_fingerprint = invalid.computed_payload_fingerprint().unwrap();
        assert!(
            matches!(invalid.validate_axes(), Err(DataError::Internal { reason })
            if reason == "historical listing civil date is invalid")
        );
        let root = fixture
            .env
            .strict_tushare_root(&state.limit_source.source_name)
            .unwrap();
        let requested = ["000022.SZ".to_owned()].into();
        let primary_cutoff = &state.listing_source.as_ref().unwrap().observed_at;
        assert!(matches!(
            execution_listing_dates(
                &root,
                (primary_cutoff, Some(fixture.input.version.as_of_micros)),
                &state.limit_source.source_name,
                &requested,
                1,
                false,
                None,
            ),
            Err(DataError::ResourceLimit { .. })
        ));
        let legacy = execution_listing_dates(
            &root,
            (primary_cutoff, None),
            &state.limit_source.source_name,
            &requested,
            128 * 1024 * 1024,
            false,
            None,
        )
        .unwrap();
        assert!(legacy.historical.is_none());
        assert!(!legacy.dates.contains_key("000022.SZ"));
        let before_archive = pit_helpers::observed_at_micros(primary_cutoff).unwrap();
        assert!(
            execution_listing_dates(
                &root,
                (primary_cutoff, Some(before_archive)),
                &state.limit_source.source_name,
                &requested,
                128 * 1024 * 1024,
                false,
                None,
            )
            .is_err()
        );
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn data_streamed_state_hash_matches_genuine_wire() {
        let fixture = real_state_fixture("data_streamed_state_hash_matches_genuine_wire");
        let mut state = materialize(&fixture);
        canonical_state_parity(&state);
        let expected = state.payload_fingerprint.clone();
        state.payload_fingerprint.clear();
        assert_eq!(
            expected,
            Sha256Hasher::digest_hex(serde_json::to_vec(&state).unwrap())
        );
        assert_eq!(payload_hash(&state).unwrap(), expected);
        for input in &fixture.input.version.inputs {
            assert_eq!(
                payload_hash(&input.source).unwrap(),
                Sha256Hasher::digest_hex(serde_json::to_vec(&input.source).unwrap())
            );
        }
    }

    fn assert_wire<T: serde::Serialize + DeserializeOwned + Clone>() {}

    #[test]
    fn data_stable_wire_public_shape_compiles() {
        assert_wire::<StablePanelVersion>();
        assert_wire::<CalendarAnnualization>();
        assert_wire::<DailyTradableState>();
        assert_wire::<PublishedLimitSnapshot>();
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn data_persisted_wire_excludes_runtime_carriers() {
        let fixture = real_state_fixture("data_persisted_wire_excludes_runtime_carriers");
        let encoded = serde_json::to_string(&materialize(&fixture)).expect("state encode");
        for forbidden in [
            ["Dataset", "Handle"].concat(),
            ["Data", "Version"].concat(),
            ["Panel", "Version"].concat(),
            ["Frequency", "::"].concat(),
        ] {
            assert!(
                !encoded.contains(&forbidden),
                "runtime carrier leaked: {forbidden}"
            );
        }
    }

    #[test]
    fn daily_state_public_signature_shape_compiles() {
        let call: fn(
            &AssembledDataEnv,
            &VersionedPanelInput,
            &[ParticipationState],
            StateBenchmark,
            u64,
        ) -> Result<DailyTradableState, DataError> = AssembledDataEnv::daily_tradable_state;
        let _ = call;
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn daily_state_source_axis_and_dependency_real_data() {
        let fixture = real_state_fixture("daily_state_source_axis_and_dependency_real_data");
        let state = materialize(&fixture);
        assert_eq!(state.dates, fixture.input.core.dates());
        assert_eq!(state.instruments, fixture.input.core.instruments());
        assert_eq!(
            state.cells.len(),
            state.dates.len() * state.instruments.len()
        );
        assert_eq!(state.input_version, fixture.input.version);
        assert_eq!(
            state.limit_source.source_name,
            state.input_version.calendar.source_name
        );
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn daily_state_wire_stable_lineage_roundtrip_real_data() {
        let fixture = real_state_fixture("daily_state_wire_stable_lineage_roundtrip_real_data");
        let state = materialize(&fixture);
        let encoded = serde_json::to_string(&state).expect("state encode");
        let decoded: DailyTradableState = serde_json::from_str(&encoded).expect("state decode");
        assert_eq!(decoded, state);
        decoded.validate_axes().expect("decoded state validates");
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn panel_version_wire_calendar_universe_lower_bound_real_data() {
        let fixture =
            real_state_fixture("panel_version_wire_calendar_universe_lower_bound_real_data");
        let version = &fixture.input.version;
        assert_eq!(version.schema_version, "panel-version.v1");
        assert_eq!(version.calendar.source_name, "tushare_daily");
        assert_eq!(version.calendar.market, "CN");
        assert_eq!(
            version.participation_fingerprint.as_deref(),
            Some("real-state-participation.v1")
        );
        let value = serde_json::to_value(version).expect("panel version value");
        assert!(
            value.get("universe").is_some(),
            "stable wire retains universe lineage slot"
        );
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn suspend_resume_timing_real_data() {
        let fixture = real_state_fixture("suspend_resume_timing_real_data");
        let root = fixture
            .env
            .strict_tushare_root("tushare_daily")
            .expect("registered source root");
        let hive = root.join("hive");
        let suspended_batch = parquet(
            &partition_file(&hive, "suspend_d", "trade_date", "20220406").unwrap(),
            "suspend_d",
        )
        .expect("real suspension partition");
        let suspended_symbols = ["000065.SZ".to_string()].into_iter().collect();
        let (suspended, resumed) = suspension_sets(
            &suspended_batch,
            &suspended_symbols,
            "20220406",
            StateBenchmark::Open,
        )
        .expect("real suspension decode");
        assert!(suspended.contains("000065.SZ"));
        assert!(resumed.is_empty());

        let resumed_batch = parquet(
            &partition_file(&hive, "suspend_d", "trade_date", "20130812").unwrap(),
            "suspend_d",
        )
        .expect("real resumption partition");
        let resumed_symbols = ["000719.SZ".to_string()].into_iter().collect();
        let (suspended, resumed) = suspension_sets(
            &resumed_batch,
            &resumed_symbols,
            "20130812",
            StateBenchmark::Open,
        )
        .expect("real resumption decode");
        assert!(suspended.is_empty());
        assert!(resumed.contains("000719.SZ"));

        let intraday_batch = parquet(
            &partition_file(&hive, "suspend_d", "trade_date", "20230615").unwrap(),
            "suspend_d",
        )
        .expect("real intraday suspension partition");
        let intraday_symbols = ["688065.SH".to_string()].into_iter().collect();
        let (open_suspended, _) = suspension_sets(
            &intraday_batch,
            &intraday_symbols,
            "20230615",
            StateBenchmark::Open,
        )
        .expect("real intraday open decode");
        let (close_suspended, _) = suspension_sets(
            &intraday_batch,
            &intraday_symbols,
            "20230615",
            StateBenchmark::Close,
        )
        .expect("real intraday close decode");
        assert!(open_suspended.is_empty());
        assert!(close_suspended.contains("688065.SH"));
        // A genuine timed halt at Close cannot excuse a missing price-limit
        // observation. Remove only the copied real limit entry for this probe.
        assert!(whole_day_suspensions(&intraday_batch, &intraday_symbols).is_empty());
        let real_limits = parquet(
            &partition_file(&hive, "stk_limit", "trade_date", "20230615").unwrap(),
            "stk_limit",
        )
        .unwrap();
        let mut limits = published_limit_map(&real_limits, &intraday_symbols, "20230615").unwrap();
        assert!(limits.remove("688065.SH").is_some());
        let cutoff = pit_helpers::compact_cutoff(fixture.input.version.as_of_micros).unwrap();
        let (listing, _) = daily_listing_dates(&root, &cutoff, 8 * 1024 * 1024, false).unwrap();
        assert!(
            published_limit_with_listing(
                &limits,
                "688065.SH",
                ParticipationState::InUniverse,
                "20230615",
                &listing,
                whole_day_suspensions(&intraday_batch, &intraday_symbols).contains("688065.SH")
                    && close_suspended.contains("688065.SH"),
            )
            .is_err()
        );

        let actual_full_day = parquet(
            &partition_file(&hive, "suspend_d", "trade_date", "20140425").unwrap(),
            "suspend_d",
        )
        .unwrap();
        let full_day_symbols = BTreeSet::from(["000061.SZ".to_owned()]);
        assert!(whole_day_suspensions(&actual_full_day, &full_day_symbols).contains("000061.SZ"));
        let timing_column = actual_full_day.schema().index_of("suspend_timing").unwrap();
        let missing_column = actual_full_day
            .project(
                &(0..actual_full_day.num_columns())
                    .filter(|i| *i != timing_column)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        assert!(whole_day_suspensions(&missing_column, &full_day_symbols).is_empty());

        // Authentic early partitions can infer the Null type when every
        // provider timing is null. This is distinct from an absent column.
        let null_timing = parquet(
            &partition_file(&hive, "suspend_d", "trade_date", "20110503").unwrap(),
            "suspend_d",
        )
        .unwrap();
        assert_eq!(
            null_timing
                .column_by_name("suspend_timing")
                .unwrap()
                .data_type(),
            &arrow::datatypes::DataType::Null
        );
        let null_symbols = BTreeSet::from(["000059.SZ".to_owned()]);
        assert_eq!(
            whole_day_suspensions(&null_timing, &null_symbols),
            null_symbols
        );
        let null_limits = published_limit_map(
            &parquet(
                &partition_file(&hive, "stk_limit", "trade_date", "20110503").unwrap(),
                "stk_limit",
            )
            .unwrap(),
            &null_symbols,
            "20110503",
        )
        .unwrap();
        assert!(!null_limits.contains_key("000059.SZ"));
        for benchmark in [StateBenchmark::Open, StateBenchmark::Close] {
            let (suspended, _) =
                suspension_sets(&null_timing, &null_symbols, "20110503", benchmark).unwrap();
            assert!(suspended.contains("000059.SZ"));
            assert_eq!(
                published_limit_with_listing(
                    &null_limits,
                    "000059.SZ",
                    ParticipationState::InUniverse,
                    "20110503",
                    &listing,
                    true,
                )
                .unwrap(),
                PublishedLimitObservation::NotRequiredSuspended
            );
        }

        let resumed_with_halt_batch = parquet(
            &partition_file(&hive, "suspend_d", "trade_date", "20240605").unwrap(),
            "suspend_d",
        )
        .expect("real resumed-with-halt partition");
        let resumed_with_halt_symbols = ["600647.SH".to_string()].into_iter().collect();
        let (suspended, resumed) = suspension_sets(
            &resumed_with_halt_batch,
            &resumed_with_halt_symbols,
            "20240605",
            StateBenchmark::Open,
        )
        .expect("real resumed-with-halt decode");
        assert!(suspended.contains("600647.SH"));
        assert!(resumed.contains("600647.SH"));

        // GAC announcement 2026-049 confirms suspension on this date:
        // https://static.cninfo.com.cn/finalpage/2026-09-15/1225564444.PDF
        let coexist_batch = parquet(
            &partition_file(&hive, "suspend_d", "trade_date", "20260915").unwrap(),
            "suspend_d",
        )
        .expect("authentic null S/R partition");
        let coexist_symbols = BTreeSet::from(["601238.SH".to_string()]);
        let coexist_rows = (0..coexist_batch.num_rows())
            .filter(|row| cell_str(&coexist_batch, "ts_code", *row) == Some("601238.SH"))
            .collect::<Vec<_>>();
        assert_eq!(coexist_rows.len(), 2);
        assert!(
            coexist_rows
                .iter()
                .all(|row| { cell_str(&coexist_batch, "suspend_timing", *row).is_none() })
        );
        assert_eq!(
            coexist_rows
                .iter()
                .map(|row| cell_str(&coexist_batch, "suspend_type", *row).unwrap())
                .collect::<BTreeSet<_>>(),
            BTreeSet::from(["R", "S"])
        );
        for benchmark in [StateBenchmark::Open, StateBenchmark::Close] {
            let decoded = suspension_sets(&coexist_batch, &coexist_symbols, "20260915", benchmark)
                .expect("issuer-backed same-day S/R decode");
            assert_eq!(decoded, (coexist_symbols.clone(), coexist_symbols.clone()));
            // Reorder and repeat only genuine observations; no invented rows.
            let indices = arrow::array::UInt32Array::from(
                coexist_rows
                    .iter()
                    .rev()
                    .chain(coexist_rows.iter())
                    .map(|row| u32::try_from(*row).unwrap())
                    .collect::<Vec<_>>(),
            );
            let repeated = arrow::compute::take_record_batch(&coexist_batch, &indices)
                .expect("permute authentic suspension rows");
            assert_eq!(
                suspension_sets(&repeated, &coexist_symbols, "20260915", benchmark)
                    .expect("order and repetition invariant"),
                decoded
            );
        }
        for (batch, symbols, date) in [
            (&suspended_batch, &suspended_symbols, "20220406"),
            (&resumed_batch, &resumed_symbols, "20130812"),
            (&intraday_batch, &intraday_symbols, "20230615"),
            (
                &resumed_with_halt_batch,
                &resumed_with_halt_symbols,
                "20240605",
            ),
            (&coexist_batch, &coexist_symbols, "20260915"),
        ] {
            let (expected, _) = suspension_sets(batch, symbols, date, StateBenchmark::Close)
                .expect("factor Close state");
            let account = test_suspended_symbols_at_close(
                batch,
                &symbols.iter().cloned().collect::<Vec<_>>(),
                date,
            )
            .expect("account Close state");
            assert_eq!(account, expected.into_iter().collect::<Vec<_>>());
        }

        // Parser protocol checks are not fabricated market observations.
        for (timing, open, close) in [
            ("09:30-15:00", true, true),
            ("09:30-10:00", true, false),
            ("15:01-15:30", false, false),
            ("09:30:00-09:30:00,15:00-15:00", true, true),
        ] {
            for (benchmark, expected) in
                [(StateBenchmark::Open, open), (StateBenchmark::Close, close)]
            {
                assert_eq!(
                    timing_blocks_benchmark(timing, benchmark).unwrap(),
                    expected
                );
                assert!(
                    !suspension_row_blocks_benchmark(
                        Some("R"),
                        None,
                        "601238.SH",
                        "20260915",
                        benchmark
                    )
                    .unwrap()
                );
                assert!(
                    suspension_row_blocks_benchmark(
                        Some("R"),
                        Some(timing),
                        "601238.SH",
                        "20260915",
                        benchmark
                    )
                    .is_err()
                );
            }
        }
        for malformed in [
            "",
            "15:30-09:30",
            "09:30-15:00,invalid",
            "09:30-15:00,24:00-25:00",
        ] {
            for benchmark in [StateBenchmark::Open, StateBenchmark::Close] {
                assert!(timing_blocks_benchmark(malformed, benchmark).is_err());
            }
        }
        for suspend_type in [None, Some("unknown")] {
            assert!(
                suspension_row_blocks_benchmark(
                    suspend_type,
                    None,
                    "601238.SH",
                    "20260915",
                    StateBenchmark::Open
                )
                .is_err()
            );
        }
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn terminal_evidence_role_unavailable_fingerprinted_real_data() {
        let fixture =
            real_state_fixture("terminal_evidence_role_unavailable_fingerprinted_real_data");
        let state = materialize(&fixture);
        assert!(matches!(
            state.mandatory_exit_source,
            TerminalEvidenceSource::Unavailable {
                reason: TerminalEvidenceUnavailableReason::NotRegisteredForRun
            }
        ));
        assert!(matches!(
            state.terminal_recovery_source,
            TerminalEvidenceSource::Unavailable {
                reason: TerminalEvidenceUnavailableReason::NotRegisteredForRun
            }
        ));
        assert!(state.delisting_evidence.is_empty());
        assert_eq!(
            state.payload_fingerprint,
            state.computed_payload_fingerprint().unwrap()
        );
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn limit_state_published_values_real_data() {
        let fixture = real_state_fixture("limit_state_published_values_real_data");
        let state = materialize(&fixture);
        let root = fixture.env.strict_tushare_root("tushare_daily").unwrap();
        let hive = root.join("hive");
        let first_date = Date::try_from(state.dates[0])
            .and_then(chrono::NaiveDate::try_from)
            .unwrap();
        let ymd = format!(
            "{:04}{:02}{:02}",
            first_date.year(),
            first_date.month(),
            first_date.day()
        );
        let batch = parquet(
            &partition_file(&hive, "stk_limit", "trade_date", &ymd).unwrap(),
            "stk_limit",
        )
        .expect("real limit partition");
        let symbols = state
            .instruments
            .iter()
            .map(|instrument| fixture.env.symbol_ids[&instrument.as_u64()].clone())
            .collect::<BTreeSet<_>>();
        let source = published_limit_map(&batch, &symbols, &ymd).expect("real published map");
        for (index, instrument) in state.instruments.iter().enumerate() {
            let symbol = &fixture.env.symbol_ids[&instrument.as_u64()];
            assert_eq!(&state.published_limits[index].observation, &source[symbol]);
        }

        let sentinel_batch = parquet(
            &partition_file(&hive, "stk_limit", "trade_date", "20211115").unwrap(),
            "stk_limit",
        )
        .expect("real sentinel partition");
        let sentinel_symbols = ["920932.BJ".to_string()].into_iter().collect();
        let sentinel = published_limit_map(&sentinel_batch, &sentinel_symbols, "20211115")
            .expect("real sentinel row");
        assert!(matches!(
            sentinel["920932.BJ"],
            PublishedLimitObservation::Published {
                up: PublishedLimitSide::Bound { raw_price },
                down: PublishedLimitSide::SourceSentinel { raw_value: 0.0 }
            } if raw_price.to_bits() == 99_999.99_f64.to_bits()
        ));
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn limit_state_has_no_st_or_rule_dependency() {
        let fixture = real_state_fixture("limit_state_has_no_st_or_rule_dependency");
        let encoded = serde_json::to_string(&materialize(&fixture)).expect("state encode");
        for forbidden in [
            ["name", "change"].concat(),
            ["venue", "_rule"].concat(),
            ["st", "_status"].concat(),
            ["tick", "_size"].concat(),
        ] {
            assert!(
                !encoded.contains(&forbidden),
                "forbidden reconstruction leaked: {forbidden}"
            );
        }
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn limit_source_missing_in_universe_reject_real_data() {
        let fixture = real_state_fixture("limit_source_missing_in_universe_reject_real_data");
        let state = materialize(&fixture);
        let root = fixture.env.strict_tushare_root("tushare_daily").unwrap();
        let first_date = Date::try_from(state.dates[0])
            .and_then(chrono::NaiveDate::try_from)
            .unwrap();
        let ymd = format!(
            "{:04}{:02}{:02}",
            first_date.year(),
            first_date.month(),
            first_date.day()
        );
        let batch = parquet(
            &partition_file(&root.join("hive"), "stk_limit", "trade_date", &ymd).unwrap(),
            "stk_limit",
        )
        .expect("real limit partition");
        let symbol = fixture.env.symbol_ids[&state.instruments[0].as_u64()].clone();
        let symbols = [symbol.clone()].into_iter().collect();
        let mut limits = published_limit_map(&batch, &symbols, &ymd).expect("real source row");
        assert!(
            limits.remove(&symbol).is_some(),
            "real row removed for negative probe"
        );
        let original =
            published_limit_for_cell(&limits, &symbol, ParticipationState::InUniverse, &ymd)
                .unwrap_err();
        let cutoff = pit_helpers::compact_cutoff(state.input_version.as_of_micros).unwrap();
        let (listing, _) = daily_listing_dates(&root, &cutoff, 8 * 1024 * 1024, false).unwrap();
        let contextual = published_limit_with_listing(
            &limits,
            &symbol,
            ParticipationState::InUniverse,
            &ymd,
            &listing,
            false,
        )
        .unwrap_err();
        assert_eq!(format!("{contextual:?}"), format!("{original:?}"));
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn limit_state_registered_source_visibility_real_data() {
        let fixture = real_state_fixture("limit_state_registered_source_visibility_real_data");
        let state = materialize(&fixture);
        assert_eq!(
            state.limit_source.source_name,
            state.input_version.calendar.source_name
        );
        assert!(
            fixture
                .env
                .tushare_roots
                .contains_key(&state.limit_source.source_name)
        );
        assert_eq!(
            state.limit_source.source_configuration_fingerprint,
            source_configuration_fingerprint(
                &state.limit_source.source_name,
                state.limit_source.source_schema_major,
                state.limit_source.source_schema_minor,
            )
            .unwrap()
        );
        assert!(
            state
                .decision_cutoffs
                .iter()
                .all(|cutoff| cutoff.cutoff_micros <= state.limit_source.run_cutoff_micros)
        );
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn daily_state_listing_pit_correction_real_data() {
        use crate::storage::sources::tushare::hive;
        let root =
            crate::testkit::require_tushare_root("daily_state_listing_pit_correction_real_data")
                .unwrap();
        let old_cutoff = "20260820T000000000000000Z";
        let new_cutoff = "20260921T000000000000000Z";
        let cap = 8 * 1024 * 1024;
        let (old_dates, old_identity) = daily_listing_dates(&root, old_cutoff, cap, false).unwrap();
        let (new_dates, new_identity) = daily_listing_dates(&root, new_cutoff, cap, false).unwrap();
        assert!(matches!(
            daily_listing_dates(&root, old_cutoff, 1, false),
            Err(DataError::ResourceLimit { .. })
        ));
        assert_ne!(
            old_identity, new_identity,
            "two genuine retained stock-master observations"
        );
        assert_eq!(old_dates.len(), 5886);
        assert_eq!(new_dates.len(), 5904);
        let logical = hive::full_logical_path("stock_basic").unwrap();
        let isolated = tempfile::tempdir().unwrap();
        let mut versions = Vec::new();
        for identity in [&old_identity, &new_identity] {
            let observed = identity
                .0
                .strip_prefix("stock_basic/stock_basic.parquet@")
                .unwrap();
            let source =
                hive::pit_version_file(&root.join("pit"), "stock_basic", &logical, observed)
                    .unwrap();
            let target = hive::pit_version_file(
                &isolated.path().join("pit"),
                "stock_basic",
                &logical,
                observed,
            )
            .unwrap();
            std::fs::create_dir_all(target.parent().unwrap()).unwrap();
            std::fs::copy(&source, target).unwrap();
            versions.push(source);
        }
        let current = hive::full_product(&isolated.path().join("hive"), "stock_basic").unwrap();
        std::fs::create_dir_all(current.parent().unwrap()).unwrap();
        std::fs::copy(&versions[0], &current).unwrap();
        assert_eq!(
            daily_listing_dates(isolated.path(), old_cutoff, cap, true).unwrap(),
            (old_dates.clone(), old_identity.clone())
        );
        let held = ListingSnapshot {
            source_name: "tushare_daily".into(),
            observed_at: old_identity
                .0
                .strip_prefix("stock_basic/stock_basic.parquet@")
                .unwrap()
                .to_string(),
            run_cutoff_micros: pit_helpers::observed_at_micros(old_cutoff).unwrap(),
            content_fingerprint: old_identity.1.clone(),
        };
        let recorded = serde_json::to_vec(&held).unwrap();
        std::fs::copy(&versions[1], &current).unwrap();
        assert_eq!(
            daily_listing_dates(isolated.path(), old_cutoff, cap, false).unwrap(),
            (old_dates, old_identity)
        );
        assert_eq!(
            daily_listing_dates(isolated.path(), new_cutoff, cap, true).unwrap(),
            (new_dates, new_identity)
        );
        let reopened: ListingSnapshot = serde_json::from_slice(&recorded).unwrap();
        assert!(
            daily_listing_dates(isolated.path(), old_cutoff, cap, true).is_err(),
            "coverage rejects mismatched current publication"
        );
        assert_eq!(reopened, held);
        assert_eq!(serde_json::to_vec(&reopened).unwrap(), recorded);
        let absent = tempfile::tempdir().unwrap();
        let hive_only = hive::full_product(&absent.path().join("hive"), "stock_basic").unwrap();
        std::fs::create_dir_all(hive_only.parent().unwrap()).unwrap();
        std::fs::copy(&versions[1], hive_only).unwrap();
        assert!(
            daily_listing_dates(absent.path(), new_cutoff, cap, false).is_err(),
            "no current-Hive fallback"
        );
        assert!(listing_civil_date(20250230).is_err());
        assert!(listing_civil_date(-1).is_err());
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn daily_state_wire_v1_roundtrip_and_tamper_real_data() {
        let fixture = real_state_fixture("daily_state_wire_v1_roundtrip_and_tamper_real_data");
        let state = materialize(&fixture);
        let encoded = serde_json::to_string(&state).expect("state encode");
        let decoded: DailyTradableState = serde_json::from_str(&encoded).expect("state decode");
        decoded.validate_axes().expect("untampered state validates");
        assert_eq!(decoded.schema_version, "daily-tradable-state.v1");
        assert_eq!(decoded.state_rule_version, "cn-listed-stock-state.v4");
        let mut v3 = decoded.clone();
        v3.state_rule_version = "cn-listed-stock-state.v3".into();
        v3.payload_fingerprint = v3.computed_payload_fingerprint().unwrap();
        v3.validate_axes().unwrap();
        canonical_state_parity(&v3);
        let v3_bytes = serde_json::to_vec(&v3).unwrap();
        let reopened_v3: DailyTradableState = serde_json::from_slice(&v3_bytes).unwrap();
        reopened_v3.validate_axes().unwrap();
        assert_eq!(serde_json::to_vec(&reopened_v3).unwrap(), v3_bytes);
        let mut prior = decoded.clone();
        prior.state_rule_version = "cn-listed-stock-state.v1".into();
        assert!(
            prior.validate_axes().is_err(),
            "version tampering changes identity"
        );
        // This unchanged real-data fixture was accepted under the V1 rule.
        // Reconstruct its prior envelope without altering any observation.
        prior.listing_source = None;
        prior.payload_fingerprint = prior.computed_payload_fingerprint().unwrap();
        prior
            .validate_axes()
            .expect("intact recorded V1 remains valid");
        canonical_state_parity(&prior);
        assert_ne!(prior.payload_fingerprint, decoded.payload_fingerprint);
        let prior_bytes = serde_json::to_vec(&prior).unwrap();
        let reopened: DailyTradableState = serde_json::from_slice(&prior_bytes).unwrap();
        reopened
            .validate_axes()
            .expect("reopen historical V1 owner");
        assert_eq!(reopened, prior);
        assert_eq!(serde_json::to_vec(&reopened).unwrap(), prior_bytes);
        assert!(
            !String::from_utf8(prior_bytes)
                .unwrap()
                .contains("listing_source")
        );
        prior.state_rule_version = "cn-listed-stock-state.v2".into();
        prior.payload_fingerprint = prior.computed_payload_fingerprint().unwrap();
        prior.validate_axes().unwrap();
        canonical_state_parity(&prior);
        let v2_bytes = serde_json::to_vec(&prior).unwrap();
        let v2: DailyTradableState = serde_json::from_slice(&v2_bytes).unwrap();
        v2.validate_axes().unwrap();
        assert_eq!(serde_json::to_vec(&v2).unwrap(), v2_bytes);
        let mut old_with_listing = v2.clone();
        old_with_listing.listing_source = decoded.listing_source.clone();
        old_with_listing.payload_fingerprint =
            old_with_listing.computed_payload_fingerprint().unwrap();
        assert!(old_with_listing.validate_axes().is_err());
        let mut unsupported = prior;
        unsupported.state_rule_version = "cn-listed-stock-state.unknown".into();
        unsupported.payload_fingerprint = unsupported.computed_payload_fingerprint().unwrap();
        assert!(
            unsupported.validate_axes().is_err(),
            "unknown rules reject even with a matching hash"
        );
        let mut tampered = decoded;
        tampered.limit_source.content_fingerprint.push('0');
        assert!(tampered.validate_axes().is_err());
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn daily_state_evidence_membership_tamper_real_data() {
        let fixture = real_state_fixture("daily_state_evidence_membership_tamper_real_data");
        let mut state = materialize(&fixture);
        state.published_limits[0].observation =
            PublishedLimitObservation::NotRequiredOutsideParticipation;
        state.payload_fingerprint = state.computed_payload_fingerprint().unwrap();
        assert!(state.validate_axes().is_err());
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn daily_state_preacceptance_layout_rejects_old_draft() {
        let fixture = real_state_fixture("daily_state_preacceptance_layout_rejects_old_draft");
        let state = materialize(&fixture);
        let mut value = serde_json::to_value(state).expect("state value");
        value
            .as_object_mut()
            .expect("state object")
            .insert("venue_rules".into(), serde_json::json!([]));
        assert!(serde_json::from_value::<DailyTradableState>(value).is_err());
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn daily_state_allocation_budget_preflight() {
        let fixture = real_state_fixture("daily_state_allocation_budget_preflight");
        assert!(
            fixture
                .env
                .daily_tradable_state(
                    &fixture.input,
                    &fixture.participation,
                    StateBenchmark::Open,
                    1,
                )
                .is_err()
        );
    }
}

#[cfg(test)]
mod outside_participation_limit_tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::{
        MarketTradableState, ParticipationState, PublishedLimitObservation, PublishedLimitSide,
        market_state_for_cell,
    };

    fn listing() -> BTreeMap<String, (i64, Option<i64>)> {
        BTreeMap::from([("688033.SH".to_string(), (20190722, None))])
    }

    fn published() -> PublishedLimitObservation {
        PublishedLimitObservation::Published {
            up: PublishedLimitSide::Bound { raw_price: 56.0 },
            down: PublishedLimitSide::Bound { raw_price: 28.3 },
        }
    }

    #[test]
    fn outside_participation_without_a_limit_has_no_state() {
        let state = market_state_for_cell(
            "688033.SH",
            "20190722",
            &listing(),
            ParticipationState::OutsideParticipation,
            &PublishedLimitObservation::NotRequiredOutsideParticipation,
            &BTreeSet::new(),
            40.08,
        )
        .expect("outside participation must not abort");
        assert_eq!(state, None);
    }

    #[test]
    fn outside_participation_with_a_published_limit_keeps_its_state() {
        let state = market_state_for_cell(
            "688033.SH",
            "20190722",
            &listing(),
            ParticipationState::OutsideParticipation,
            &published(),
            &BTreeSet::new(),
            40.08,
        )
        .expect("published limits keep the existing state");
        assert_eq!(state, Some(MarketTradableState::Normal));
    }

    #[test]
    fn in_universe_without_a_limit_still_fails_closed() {
        let error = market_state_for_cell(
            "688033.SH",
            "20190722",
            &listing(),
            ParticipationState::InUniverse,
            &PublishedLimitObservation::NotRequiredOutsideParticipation,
            &BTreeSet::new(),
            40.08,
        )
        .expect_err("a universe member without a limit is a data defect");
        assert!(format!("{error:?}").contains("lacks published limits"));
    }

    #[test]
    fn in_universe_with_a_published_limit_still_gets_its_state() {
        let state = market_state_for_cell(
            "688033.SH",
            "20190722",
            &listing(),
            ParticipationState::InUniverse,
            &published(),
            &BTreeSet::new(),
            40.08,
        )
        .expect("a published limit yields the existing state");
        assert_eq!(state, Some(MarketTradableState::Normal));
    }
}

#[cfg(test)]
mod cr_203_generalized_state_tests {
    use super::*;
    use crate::{FieldName, Master, PanelInput, PanelPriceBasis, PanelSpec, SyncMode, Usage};
    use alfars_core::time::{DateRange, Frequency, ProdCtx, VisibilityCtx};

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn suspend_timing_open_ended_and_overnight_generalized_real_data() {
        // Parser protocol checks for CR-203 open-ended and overnight-to-next-open intervals.
        for (timing, open, close) in [
            ("09:30-", true, true),
            ("09:30:00-", true, true),
            ("10:30:00-", false, true),
            ("10:37-", false, true),
            ("15:00-", false, true),
            ("15:01-", false, false),
            ("13:00-9:30", false, true),
            ("13:00-09:30", false, true),
            ("10:00-09:30", false, true),
            ("15:00-09:00", false, true),
            ("09:30-09:40,13:00-9:30", true, true),
        ] {
            assert_eq!(
                timing_blocks_benchmark(timing, StateBenchmark::Open).unwrap(),
                open,
                "open for {timing}"
            );
            assert_eq!(
                timing_blocks_benchmark(timing, StateBenchmark::Close).unwrap(),
                close,
                "close for {timing}"
            );
        }

        // Fail-closed controls: post-close reversals, ambiguous intraday swaps (end > 09:30),
        // missing start, trailing malformed intervals after a covering interval.
        for rejected in [
            "",
            "-09:30",
            "-",
            "15:30-09:30",
            "15:01-09:30",
            "10:00-09:45",
            "14:00-13:00",
            "09:30-10:00,15:30-09:30",
            "09:30-10:00,10:00-09:45",
            "09:30-10:00,",
        ] {
            for benchmark in [StateBenchmark::Open, StateBenchmark::Close] {
                assert!(
                    timing_blocks_benchmark(rejected, benchmark).is_err(),
                    "expected error for {rejected:?} at {benchmark:?}"
                );
            }
        }

        // Real TuShare hive partitions for all 3 non-standard rows across 2014..2026.
        let root = crate::testkit::require_tushare_root(
            "suspend_timing_open_ended_and_overnight_generalized_real_data",
        )
        .unwrap();
        let hive = root.join("hive");
        for (ymd, symbol) in [
            ("20150320", "000078.SZ"),
            ("20180828", "000979.SZ"),
            ("20260109", "603056.SH"),
        ] {
            let batch = parquet(
                &partition_file(&hive, "suspend_d", "trade_date", ymd).unwrap(),
                "suspend_d",
            )
            .unwrap();
            let symbols = BTreeSet::from([symbol.to_owned()]);
            let (open_susp, _) =
                suspension_sets(&batch, &symbols, ymd, StateBenchmark::Open).unwrap();
            let (close_susp, _) =
                suspension_sets(&batch, &symbols, ymd, StateBenchmark::Close).unwrap();
            assert!(
                !open_susp.contains(symbol),
                "{symbol} on {ymd} traded at open and must not block Open"
            );
            assert!(
                close_susp.contains(symbol),
                "{symbol} on {ymd} halted intraday through close and must block Close"
            );
        }
    }

    fn tushare_state_env(
        root: &Path,
        symbols: &[&str],
        catalog_param: Option<&str>,
    ) -> AssembledDataEnv {
        let extra = catalog_param
            .map(|value| format!(", code_change_catalog = '{value}'"))
            .unwrap_or_default();
        let sym_list = symbols
            .iter()
            .map(|s| format!("'{s}'"))
            .collect::<Vec<_>>()
            .join(", ");
        let sym_blocks = format!("[instrument]\nsymbols = [{sym_list}]\n");
        let toml_text = format!(
            r#"version = 1
[env]
scope = "research"

[data]
calendar_source = "tushare_daily"

[data.routes]
"1d" = "stock_daily"

[[data.sources]]
name = "tushare_daily"
kind = "tushare"
transport = "FileScan"
params = {{ root = '{}'{} }}

[data.sources.rename]
ts_code = "symbol"
trade_date = "trade_date"
open = "open"
high = "high"
low = "low"
close = "close"
pre_close = "prev_close"
vol = "volume"
amount = "amount"
adj_factor = "adj_factor"

[[data.datasets]]
name = "stock_daily"
source = "tushare_daily"
frequency = "1d"

{sym_blocks}
"#,
            root.display(),
            extra
        );
        let config = crate::parse_config(&toml_text).expect("parse config");
        crate::assemble(&config).expect("assemble env")
    }

    fn run_real_state(
        root: &Path,
        symbol: &str,
        start: (i32, u8, u8),
        end: (i32, u8, u8),
        catalog_param: Option<&str>,
    ) -> Result<DailyTradableState, DataError> {
        let mut env = tushare_state_env(root, &[symbol], catalog_param);
        let source = env.sources[0].1;
        let dataset = env.datasets[0].1;
        let calendar = env.bound_calendar().expect("bound calendar");
        let window = DateRange::new(
            Date::from_civil(start.0, start.1, start.2).unwrap(),
            Date::from_civil(end.0, end.1, end.2).unwrap(),
        )
        .unwrap();
        let as_of = Timestamp::from_micros(
            chrono::DateTime::parse_from_rfc3339("2026-11-23T00:00:00Z")
                .unwrap()
                .timestamp_micros() as u64,
        );
        let master = Master::new(&env.archive, &env.registry);
        let pool = env.pool(&master);
        env.feed
            .sync(
                &pool,
                &source,
                &dataset,
                SyncMode::FullBaseline,
                Some(window),
            )
            .expect("sync real tushare");
        let id = crate::storage::sources::stable_instrument_id(symbol);
        let output_fields = vec![FieldName::new("open")];
        let spec = PanelSpec::try_new(
            &env.registry,
            &env.symbol_ids,
            "CN".into(),
            vec![PanelInput::new(dataset, id, output_fields.clone())],
            output_fields,
            window,
            as_of,
            Frequency::D1,
            None,
            Usage::Research,
            PanelPriceBasis::Raw,
        )
        .expect("spec");
        let panel = pool
            .panel_bounded(
                &VisibilityCtx::Prod(ProdCtx),
                calendar.as_ref(),
                &spec,
                64 * 1024 * 1024,
            )
            .expect("panel_bounded must remain allowed with code_change_catalog");
        let version = StablePanelVersion::from_runtime(
            panel.version(),
            panel.dates(),
            panel.instruments(),
            &env.registry,
            "1d",
            Some("cr203-participation.v1".into()),
            Some("cr203-raw-open.v1".into()),
        )
        .expect("stable version");
        let input = VersionedPanelInput {
            core: panel.core().clone(),
            version,
        };
        let participation = vec![
            ParticipationState::InUniverse;
            input.core.dates().len() * input.core.instruments().len()
        ];
        env.daily_tradable_state(
            &input,
            &participation,
            StateBenchmark::Open,
            128 * 1024 * 1024,
        )
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn daily_state_code_change_catalog_real_data() {
        let root =
            crate::testkit::require_tushare_root("daily_state_code_change_catalog_real_data")
                .unwrap();

        // 1. Unconfigured source remains strictly fail-closed for 001914.SZ on 2014-07-01.
        let unconfigured =
            run_real_state(&root, "001914.SZ", (2014, 7, 1), (2014, 7, 1), None).unwrap_err();
        assert!(
            format!("{unconfigured:?}")
                .contains("stk_limit lacks authoritative row for 001914.SZ on 20140701"),
            "unexpected error: {unconfigured:?}"
        );

        // 2. With builtin cn_ashare_v1, 001914.SZ resolves 000043.SZ limits on 2014-07-01
        //    and transitions cleanly across its 2019-12-16 effective date.
        let s2014 = run_real_state(
            &root,
            "001914.SZ",
            (2014, 7, 1),
            (2014, 7, 1),
            Some("cn_ashare_v1"),
        )
        .expect("001914.SZ on 20140701 via cn_ashare_v1");
        assert_eq!(s2014.cells[0].market, Some(MarketTradableState::Normal));
        assert_eq!(
            s2014.published_limits[0].observation,
            PublishedLimitObservation::Published {
                up: PublishedLimitSide::Bound { raw_price: 5.3 },
                down: PublishedLimitSide::Bound { raw_price: 4.34 },
            }
        );

        let s2019 = run_real_state(
            &root,
            "001914.SZ",
            (2019, 12, 13),
            (2019, 12, 16),
            Some("cn_ashare_v1"),
        )
        .expect("001914.SZ across 2019-12-16 boundary");
        assert_eq!(s2019.dates.len(), 2);
        assert_eq!(
            s2019.published_limits[0].observation,
            PublishedLimitObservation::Published {
                up: PublishedLimitSide::Bound { raw_price: 21.85 },
                down: PublishedLimitSide::Bound { raw_price: 17.87 },
            }
        );
        assert_eq!(
            s2019.published_limits[1].observation,
            PublishedLimitObservation::Published {
                up: PublishedLimitSide::Bound { raw_price: 22.28 },
                down: PublishedLimitSide::Bound { raw_price: 18.23 },
            }
        );

        // 3. 001872.SZ and 302132.SZ pass dual-row bitwise agreement before effective date
        //    and canonical lookup on/after effective date.
        let s2018 = run_real_state(
            &root,
            "001872.SZ",
            (2018, 12, 18),
            (2018, 12, 26),
            Some("cn_ashare_v1"),
        )
        .expect("001872.SZ across 2018-12-26");
        assert!(!s2018.cells.is_empty());

        let s2025 = run_real_state(
            &root,
            "302132.SZ",
            (2025, 2, 14),
            (2025, 2, 17),
            Some("cn_ashare_v1"),
        )
        .expect("302132.SZ across 2025-02-17");
        assert_eq!(s2025.dates.len(), 2);
        assert_eq!(
            s2025.published_limits[0].observation,
            PublishedLimitObservation::Published {
                up: PublishedLimitSide::Bound { raw_price: 86.76 },
                down: PublishedLimitSide::Bound { raw_price: 57.84 },
            }
        );
        assert_eq!(
            s2025.published_limits[1].observation,
            PublishedLimitObservation::Published {
                up: PublishedLimitSide::Bound { raw_price: 86.62 },
                down: PublishedLimitSide::Bound { raw_price: 57.74 },
            }
        );

        // 4. Config validation rejects fund product, empty spec, and mixing with legacy history.
        let fund_toml = format!(
            r#"version = 1
[env]
scope = "research"
[data]
calendar_source = "tushare_fund"
[data.routes]
"1d" = "fund_daily"
[[data.sources]]
name = "tushare_fund"
kind = "tushare"
transport = "FileScan"
params = {{ root = '{}', product = 'fund', code_change_catalog = 'cn_ashare_v1' }}
[data.sources.rename]
ts_code = "symbol"
trade_date = "trade_date"
open = "open"
high = "high"
low = "low"
close = "close"
pre_close = "prev_close"
vol = "volume"
amount = "amount"
adj_factor = "adj_factor"
[[data.datasets]]
name = "fund_daily"
source = "tushare_fund"
frequency = "1d"
"#,
            root.display()
        );
        assert!(crate::parse_config(&fund_toml).is_err());

        let mixed_toml = format!(
            r#"version = 1
[env]
scope = "research"
[data]
calendar_source = "tushare_daily"
[data.routes]
"1d" = "stock_daily"
[[data.sources]]
name = "tushare_daily"
kind = "tushare"
transport = "FileScan"
params = {{ root = '{}', code_change_catalog = 'cn_ashare_v1', security_code_history = 'm.json', security_code_history_sha256 = 'abc' }}
[data.sources.rename]
ts_code = "symbol"
trade_date = "trade_date"
open = "open"
high = "high"
low = "low"
close = "close"
pre_close = "prev_close"
vol = "volume"
amount = "amount"
adj_factor = "adj_factor"
[[data.datasets]]
name = "stock_daily"
source = "tushare_daily"
frequency = "1d"
"#,
            root.display()
        );
        assert!(crate::parse_config(&mixed_toml).is_err());
    }
}
