//! Bounded Tushare daily style-input acquisition and rank-membership budget helpers
//! (promoted & slimmed from legacy `factor_coverage`/`factor_inputs` in ADR-024 Stage 1).

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};

use arrow::record_batch::RecordBatch;
use sha2::{Digest, Sha256};

use alfars_core::time::{Date, DateRange, Frequency, Timestamp, TradingDate, VisibilityCtx};

use super::factor_state::{execution_listing_dates, inspect_daily_execution_coverage};
use super::hive::{
    checkpoint_logical_path, full_product, latest_pit_observed_at, partition_file,
    pit_version_file, read_parquet,
};
use super::pit_helpers::{FetchLock, inspect_file};
use super::research_index::{ResearchIndexClose, read_index_close};
use super::security_code_history::{
    SNAPSHOT_OWNER_MAX_BYTES, SecurityCodeHistorySnapshot, hash_context, inclusive_research_cutoff,
    validate_context_symbols,
};
use super::source::{TushareHiveSource, required_date_text};
use super::state::{FetchState, get_str};
use super::universe::{UniverseDefinition, UniverseLake, cell_f64, cell_str};
use super::universe_listing::ListingSource;
use crate::{
    AssembledDataEnv, CleanRows, DataError, DataVersion, DatasetDescriptor, DatasetRegistry,
    FieldDType, FieldName, InstrumentId, MissingReason, Panel, PanelCore, PanelInputLineage,
    PanelPriceBasis, PanelVersion, Permission, PitRule, PoolBase, PoolContract,
    PoolSnapshotVersion, SchemaVersion, SourceCapabilities, TypedValue, ZoneBasis,
};

fn coverage_err(message: impl Into<String>) -> DataError {
    DataError::Contract {
        detail: format!("factor coverage: {}", message.into()),
    }
}

fn input_err(reason: impl Into<String>) -> DataError {
    DataError::Internal {
        reason: format!("bounded factor inputs: {}", reason.into()),
    }
}

struct CoverageHashWriter<'a>(&'a mut Sha256);

impl Write for CoverageHashWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.update(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Bound the rank resolver's decode, strings and sorting scratch before it opens `daily_basic`.
pub(crate) fn ranked_members_budget(
    root: &Path,
    dates: &[Date],
    retained_members: usize,
    cap: u64,
) -> Result<(), DataError> {
    let retained = (retained_members as u64)
        .checked_mul(128)
        .and_then(|n| n.checked_add(65536))
        .ok_or_else(|| coverage_err("rank membership allocation overflow"))?;
    let available = cap
        .checked_sub(retained)
        .ok_or_else(|| DataError::ResourceLimit {
            detail: "rank membership owner exceeds cap".into(),
        })?;
    let mut digest = Sha256::new();
    for day in dates {
        let ymd = chrono::NaiveDate::try_from(*day)
            .map_err(|e| coverage_err(e.to_string()))?
            .format("%Y%m%d")
            .to_string();
        let path = partition_file(&root.join("hive"), "daily_basic", "trade_date", &ymd);
        inspect_file(&path, "rank daily_basic", &mut digest, available)?;
        let batch = read_parquet(&path).map_err(|e| coverage_err(e.to_string()))?;
        validate_rank_partition(&batch, &ymd)?;
    }
    Ok(())
}

fn ranked_symbol_union(
    lake: &UniverseLake,
    root: &Path,
    base: &str,
    excludes: &[String],
    dates: &[TradingDate],
    cap: u64,
) -> Result<BTreeSet<String>, DataError> {
    let mut symbols = BTreeSet::new();
    for date in dates {
        let retained = symbols
            .len()
            .checked_add(4000)
            .ok_or_else(|| coverage_err("rank union allocation overflow"))?;
        let civil = Date::try_from(*date).map_err(|e| coverage_err(e.to_string()))?;
        ranked_members_budget(root, &[civil], retained, cap)?;
        symbols.extend(
            lake.members(base, excludes, civil)
                .map_err(|e| coverage_err(e.to_string()))?,
        );
    }
    Ok(symbols)
}

fn validate_rank_partition(batch: &RecordBatch, ymd: &str) -> Result<(), DataError> {
    use arrow::datatypes::DataType;
    for name in ["close", "free_share"] {
        let column = batch
            .column_by_name(name)
            .ok_or_else(|| coverage_err(format!("rank daily_basic lacks {name}")))?;
        if !matches!(
            column.data_type(),
            DataType::Float32 | DataType::Float64 | DataType::Null
        ) {
            return Err(coverage_err(format!(
                "rank daily_basic {name} is not a floating-point column"
            )));
        }
    }
    let symbols = batch
        .column_by_name("ts_code")
        .ok_or_else(|| coverage_err("rank daily_basic lacks ts_code"))?;
    if !matches!(symbols.data_type(), DataType::Utf8 | DataType::LargeUtf8) {
        return Err(coverage_err("rank daily_basic ts_code is not text"));
    }
    let mut seen = BTreeSet::new();
    for row in 0..batch.num_rows() {
        let symbol = cell_str(batch, "ts_code", row)
            .ok_or_else(|| coverage_err("rank daily_basic has a null symbol"))?;
        if symbol.len() != 9
            || !symbol.as_bytes()[..6].iter().all(u8::is_ascii_digit)
            || ![".SH", ".SZ", ".BJ"]
                .iter()
                .any(|suffix| symbol.ends_with(suffix))
            || !seen.insert(symbol)
        {
            return Err(coverage_err(
                "rank daily_basic has an invalid or duplicate symbol",
            ));
        }
        if batch.column_by_name("trade_date").is_some()
            && required_date_text(batch, "trade_date", row).map_err(coverage_err)? != ymd
        {
            return Err(coverage_err(
                "rank daily_basic date differs from its partition",
            ));
        }
        let close = cell_f64(batch, "close", row);
        let shares = cell_f64(batch, "free_share", row);
        if close.is_some_and(|v| !v.is_finite())
            || shares.is_some_and(|v| !v.is_finite())
            || close.zip(shares).is_some_and(|(c, s)| !(c * s).is_finite())
        {
            return Err(coverage_err(
                "rank daily_basic has a nonfinite ranking input",
            ));
        }
    }
    Ok(())
}

fn coverage_needs_basic(capabilities: &SourceCapabilities, ranked: bool) -> bool {
    ranked
        || capabilities.schema_map.entries.iter().any(|field| {
            !matches!(
                field.source_column.as_str(),
                "ts_code"
                    | "trade_date"
                    | "open"
                    | "high"
                    | "low"
                    | "close"
                    | "pre_close"
                    | "vol"
                    | "amount"
                    | "adj_factor"
            )
        })
}

fn fetch_state_snapshot(
    root: &Path,
    tables: &[&str],
) -> Result<BTreeMap<String, String>, DataError> {
    let state = FetchState::load(&root.join("_fetch_state.json"))
        .map_err(|e| coverage_err(e.to_string()))?;
    tables
        .iter()
        .map(|table| {
            let entry = state
                .tables
                .get(*table)
                .ok_or_else(|| coverage_err(format!("{table} has no committed fetch state")))?;
            if entry.contains_key("pending_run") {
                return Err(coverage_err(format!(
                    "{table} has a pending fetch; finish it before planning"
                )));
            }
            let version = get_str(entry, "last_observed_at")
                .ok_or_else(|| coverage_err(format!("{table} lacks observation time")))?;
            Ok((table.to_string(), version))
        })
        .collect()
}

fn selected_index_path(root: &Path) -> Result<(String, PathBuf), DataError> {
    let logical = checkpoint_logical_path("000300.SH").map_err(|e| coverage_err(e.to_string()))?;
    let observed = latest_pit_observed_at(&root.join("pit"), "index_weight", &logical)
        .map_err(|e| coverage_err(e.to_string()))?
        .ok_or_else(|| coverage_err("CSI 300 has no per-code PIT observation"))?;
    let version = pit_version_file(&root.join("pit"), "index_weight", &logical, &observed)
        .map_err(|e| coverage_err(e.to_string()))?;
    Ok((observed, version))
}

fn selected_index_snapshot(root: &Path, cap: u64) -> Result<(String, String, u64), DataError> {
    let (observed, version) = selected_index_path(root)?;
    let mut digest = Sha256::new();
    digest.update(observed.as_bytes());
    let file_grant = cap / 2;
    let retained_bytes = inspect_file(&version, "selected index PIT", &mut digest, file_grant)?;
    let current_bytes = inspect_file(
        &root.join("index_weight/000300.SH.parquet"),
        "index_weight/000300.SH",
        &mut digest,
        file_grant,
    )?;
    let retained = read_parquet(&version).map_err(|e| coverage_err(e.to_string()))?;
    let current = read_parquet(&root.join("index_weight/000300.SH.parquet"))
        .map_err(|e| coverage_err(e.to_string()))?;
    if retained != current {
        return Err(coverage_err(
            "CSI 300 current shard differs from its latest PIT publication; finish targeted refresh",
        ));
    }
    Ok((
        observed,
        format!("{:x}", digest.finalize()),
        retained_bytes + current_bytes,
    ))
}

fn binding_bytes(
    capabilities: &SourceCapabilities,
    descriptor: &DatasetDescriptor,
) -> Result<Vec<u8>, DataError> {
    if descriptor.contract
        != crate::storage::config::default_contract(descriptor.contract.fields.clone())
    {
        return Err(coverage_err(
            "daily onboarding needs the configured default daily contract",
        ));
    }
    fn dtype(value: &FieldDType) -> (&'static str, &[String]) {
        use FieldDType::*;
        match value {
            Price => ("price", &[]),
            Volume => ("volume", &[]),
            Amount => ("amount", &[]),
            Ratio => ("ratio", &[]),
            Count => ("count", &[]),
            Text => ("text", &[]),
            Enum(values) => ("enum", values),
        }
    }
    let schema = capabilities
        .schema_map
        .entries
        .iter()
        .map(|entry| {
            (
                entry.source_column.as_str(),
                entry.field.as_str(),
                dtype(&entry.dtype),
                &entry.unit_from,
                entry.tz_from.as_ref().map(|zone| match zone {
                    ZoneBasis::ExchangeLocal => "exchange_local",
                    ZoneBasis::Utc => "utc",
                }),
            )
        })
        .collect::<Vec<_>>();
    let fields = descriptor
        .contract
        .fields
        .iter()
        .map(|field| {
            (
                field.name.as_str(),
                dtype(&field.dtype),
                field.unit.as_str(),
                field.range.as_ref().map(|range| {
                    (
                        range.min.map(f64::to_bits),
                        range.max.map(f64::to_bits),
                        range.max_violation_rate.to_bits(),
                    )
                }),
            )
        })
        .collect::<Vec<_>>();
    serde_json::to_vec(&(
        "configured-tushare-daily-binding-2",
        "daily-left-join-unavailable-companions",
        schema,
        capabilities
            .derived_fields
            .iter()
            .map(|field| field.as_str())
            .collect::<Vec<_>>(),
        fields,
        &descriptor.caliber.entries,
        &descriptor.disclosure.ready_by,
        match descriptor.disclosure.pit_rule {
            PitRule::EarliestKnowable => "earliest_knowable",
            PitRule::DisclosureChain => "disclosure_chain",
        },
    ))
    .map_err(|e| coverage_err(e.to_string()))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StyleFingerprintVersion {
    PrimaryV4,
    HistoricalV5,
    CodeHistoryV6,
}

pub(super) struct StyleCoverage {
    pub(super) dataset: String,
    pub(super) source: String,
    pub(super) listing_source: Option<ListingSource>,
    pub(super) security_code_history: Option<SecurityCodeHistorySnapshot>,
    fingerprint_version: StyleFingerprintVersion,
    pub(super) content_fingerprint: String,
    pub(super) calendar_fingerprint: String,
    pub(super) universe: UniverseDefinition,
    pub(super) symbols: Vec<String>,
    pub(super) days: Vec<(Date, usize)>,
    pub(super) largest_partition_allocation_bytes: u64,
}

impl StyleCoverage {
    fn research_as_of(&self) -> Option<Timestamp> {
        self.security_code_history
            .as_ref()
            .map(|ctx| Timestamp::from_micros(ctx.run_cutoff_micros()))
            .or_else(|| self.listing_source.as_ref().map(|s| s.as_of))
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "bounded style coverage inspection preserves explicit cutoff, lease, and recheck parameters"
)]
fn inspect_style_coverage(
    env: &AssembledDataEnv,
    universe: &UniverseDefinition,
    required: &BTreeMap<String, String>,
    window: DateRange,
    max_allocation_bytes: u64,
    expected: Option<&StyleCoverage>,
    lease: Option<&FetchLock>,
    as_of: Option<Timestamp>,
) -> Result<StyleCoverage, DataError> {
    if max_allocation_bytes < 64 * 1024 * 1024 || required.is_empty() {
        return Err(coverage_err("coverage needs fields and at least 64 MiB"));
    }
    let dataset = env.market_input("CN", Frequency::D1)?.dataset();
    let handle = env.registry.resolve(dataset)?;
    let descriptor = env.registry.descriptor(&handle);
    let source_name = env
        .dataset_sources
        .get(dataset)
        .ok_or_else(|| coverage_err("market dataset has no physical source"))?;
    let context_budget = env.code_history_budget(source_name, 4, max_allocation_bytes)?;
    let max_allocation_bytes = max_allocation_bytes - context_budget;
    let security_code_history = env.code_history_snapshot(source_name, as_of)?;
    if expected.is_some_and(|prior| {
        prior.security_code_history != security_code_history
            || (prior.fingerprint_version == StyleFingerprintVersion::CodeHistoryV6)
                != security_code_history.is_some()
    }) {
        return Err(coverage_err(
            "recorded code-history context or execution recipe differs",
        ));
    }
    let root = env
        .tushare_roots
        .get(source_name)
        .ok_or_else(|| coverage_err("market dataset is not Tushare"))?;
    let root = Path::new(root);
    let _read_lease = if lease.is_none() {
        Some(FetchLock::acquire(root).map_err(|e| coverage_err(format!("source is busy: {e}")))?)
    } else {
        None
    };
    let calendar = env.bound_calendar()?;
    if calendar.lineage().source() != source_name || !env.instruments.is_empty() {
        return Err(coverage_err(
            "daily onboarding requires one configured calendar/market source and whole-table instrument supply",
        ));
    }
    let lake = env.universe_lake_as_of(as_of)?;
    let selection = lake
        .resolve_selection(universe)
        .map_err(|e| coverage_err(e.to_string()))?;
    let ranked = selection.resolved_base() == "free_cap_top(4000)";
    if !selection.bounded_research_supported() {
        return Err(coverage_err(
            "bounded daily inputs require CSI 300 without exclusions or free_cap_top(4000) with one listing-age exclusion",
        ));
    }
    let lake = if selection.sorted_excludes().is_empty() {
        lake
    } else {
        let cutoff = as_of.ok_or_else(|| {
            coverage_err("age-filtered coverage requires explicit research as_of")
        })?;
        let held_lease = lease
            .or(_read_lease.as_ref())
            .ok_or_else(|| coverage_err("coverage source lease unavailable"))?;
        lake.with_listing_cutoff_under_lease(
            cutoff,
            (max_allocation_bytes / 8) as usize,
            held_lease,
        )
        .map_err(|e| coverage_err(e.to_string()))?
    };
    let listing_source = lake.listing_source().cloned();
    if expected.is_some_and(|prior| prior.listing_source != listing_source) {
        return Err(coverage_err("listing evidence changed since planning"));
    }
    for (name, unit) in required {
        let spec = descriptor
            .contract
            .fields
            .iter()
            .find(|f| f.name.as_str() == name)
            .ok_or_else(|| coverage_err(format!("dataset {dataset} does not supply {name}")))?;
        if spec.unit != *unit {
            return Err(coverage_err(format!(
                "{name}: expected {unit}, configured {}",
                spec.unit
            )));
        }
    }
    let capabilities = env.feed.inspect_source_capabilities(descriptor.source)?;
    let mut source = TushareHiveSource::new(descriptor.source, root)
        .for_factor_history()
        .with_schema_map(capabilities.schema_map.clone())
        .with_derived_fields(capabilities.derived_fields.clone())
        .with_security_code_history(env.security_code_history(source_name).cloned(), as_of)?;
    let current_calendar = source.bound_calendar(source_name)?;
    if current_calendar.lineage() != calendar.lineage() {
        return Err(coverage_err(
            "configured calendar is stale; reopen Data before planning",
        ));
    }
    let mut tables = vec![
        "stock_basic",
        "trade_cal",
        "daily",
        "adj_factor",
        "stk_limit",
        "suspend_d",
    ];
    let basic = coverage_needs_basic(&capabilities, ranked);
    if basic {
        tables.push("daily_basic");
    }
    let mut observation_versions = fetch_state_snapshot(root, &tables)?;
    let index_snapshot = selected_index_snapshot(root, max_allocation_bytes / 4)?;
    observation_versions.insert("index_weight/000300.SH".into(), index_snapshot.0.clone());
    let read = source.begin_bounded_read(window)?;
    let mut digest = Sha256::new();
    digest.update(b"alfars.daily-factor-coverage.v1\0");
    hash_context(
        &mut digest,
        "coverage-code-history.v1",
        security_code_history.as_ref(),
    )?;
    if let Some(listing) = &listing_source {
        digest.update(serde_json::to_vec(listing).map_err(|e| coverage_err(e.to_string()))?);
    }
    digest.update(binding_bytes(&capabilities, descriptor)?);
    digest.update(index_snapshot.1.as_bytes());
    digest.update(
        serde_json::to_vec(&(
            dataset,
            source_name,
            required,
            &observation_versions,
            universe,
            window,
        ))
        .map_err(|e| coverage_err(e.to_string()))?,
    );
    let grant = max_allocation_bytes / 8;
    let mut largest = index_snapshot.2;
    for table in ["stock_basic", "trade_cal"] {
        largest = largest.max(inspect_file(
            &full_product(&root.join("hive"), table),
            table,
            &mut digest,
            grant,
        )?);
    }
    largest = largest.max(inspect_file(
        &root.join("index_weight").join("000300.SH.parquet"),
        "index_weight/000300.SH",
        &mut digest,
        grant,
    )?);
    let rank_dates = calendar.semantics().trading_days_in(window);
    if ranked && let Some(prior) = expected {
        let rank_civil_dates = rank_dates
            .iter()
            .map(|d| Date::try_from(*d).map_err(|e| coverage_err(e.to_string())))
            .collect::<Result<Vec<_>, _>>()?;
        ranked_members_budget(
            root,
            &rank_civil_dates,
            prior
                .symbols
                .len()
                .checked_add(4000)
                .ok_or_else(|| coverage_err("rank axis overflow"))?,
            grant,
        )?;
    }
    let symbols = match expected {
        Some(prior) => prior.symbols.iter().cloned().collect::<BTreeSet<_>>(),
        None if ranked => ranked_symbol_union(
            &lake,
            root,
            selection.resolved_base(),
            selection.sorted_excludes(),
            rank_dates,
            grant,
        )?,
        None => calendar
            .semantics()
            .trading_days_in(window)
            .iter()
            .filter_map(|date| {
                let civil = Date::try_from(*date).ok()?;
                lake.members("000300.SH", &[], civil).ok()
            })
            .flatten()
            .collect(),
    };
    source = source.with_symbols(symbols.iter().cloned().collect());
    let symbol_by_id = symbols
        .iter()
        .map(|symbol| {
            (
                crate::storage::sources::stable_instrument_id(symbol),
                symbol,
            )
        })
        .collect::<BTreeMap<_, _>>();
    let execution_cutoff = if let Some(context) = &security_code_history {
        Some(context.run_cutoff_micros())
    } else if expected
        .is_some_and(|prior| prior.fingerprint_version == StyleFingerprintVersion::PrimaryV4)
    {
        None
    } else {
        listing_source.as_ref().map(|source| source.as_of.micros())
    };
    let execution_listings = execution_listing_dates(
        root,
        (&observation_versions["stock_basic"], execution_cutoff),
        source_name,
        &symbols,
        grant,
        true,
        env.security_code_history(source_name).map(AsRef::as_ref),
    )?;
    largest = largest.max(execution_listings.peak_bytes);
    let fingerprint_version = if security_code_history.is_some() {
        StyleFingerprintVersion::CodeHistoryV6
    } else if execution_listings.historical.is_some() {
        StyleFingerprintVersion::HistoricalV5
    } else {
        StyleFingerprintVersion::PrimaryV4
    };
    if expected.is_some_and(|prior| prior.fingerprint_version != fingerprint_version) {
        return Err(coverage_err(
            "recorded execution fingerprint version lacks matching evidence",
        ));
    }
    digest.update(if security_code_history.is_some() {
        b"cn-listed-stock-state.v6\0"
    } else if execution_listings.historical.is_some() {
        b"cn-listed-stock-state.v5\0"
    } else {
        b"cn-listed-stock-state.v4\0"
    });
    digest.update(
        serde_json::to_vec(&execution_listings.primary_identity)
            .map_err(|e| coverage_err(e.to_string()))?,
    );
    if let Some(historical) = &execution_listings.historical {
        serde_json::to_writer(&mut CoverageHashWriter(&mut digest), historical)
            .map_err(|e| coverage_err(e.to_string()))?;
    }
    let execution_grant = grant
        .checked_sub(execution_listings.retained_bytes)
        .ok_or_else(|| coverage_err("execution listing owners exceed coverage grant"))?;
    let mut days = Vec::new();
    for ordinal in 0..read.len() {
        let ymd = read
            .date(ordinal)
            .ok_or_else(|| coverage_err("coverage date missing"))?;
        if ymd.len() != 8 || !ymd.is_ascii() {
            return Err(coverage_err("invalid trading date"));
        }
        let year = ymd[..4]
            .parse()
            .map_err(|_| coverage_err("invalid trading date"))?;
        let month = ymd[4..6]
            .parse()
            .map_err(|_| coverage_err("invalid trading date"))?;
        let day_num = ymd[6..]
            .parse()
            .map_err(|_| coverage_err("invalid trading date"))?;
        let date = Date::from_civil(year, month, day_num)
            .ok_or_else(|| coverage_err("invalid trading date"))?;
        for table in ["daily", "adj_factor", "stk_limit", "suspend_d"]
            .into_iter()
            .chain(basic.then_some("daily_basic"))
        {
            let role = format!("{table}/{ymd}");
            largest = largest.max(inspect_file(
                &partition_file(&root.join("hive"), table, "trade_date", ymd),
                &role,
                &mut digest,
                execution_grant,
            )?);
        }
        if let Some(expected) = expected {
            let prior = expected
                .days
                .get(ordinal)
                .filter(|(d, _)| *d == date)
                .ok_or_else(|| coverage_err("coverage trading dates changed"))?;
            days.push(*prior);
            continue;
        }
        let members =
            match lake.members(selection.resolved_base(), selection.sorted_excludes(), date) {
                Ok(members) if !members.is_empty() => members.into_iter().collect::<BTreeSet<_>>(),
                Ok(_) => {
                    days.push((date, 0));
                    continue;
                }
                Err(e) => {
                    if ranked {
                        return Err(coverage_err(e.to_string()));
                    }
                    days.push((date, 0));
                    continue;
                }
            };
        let member_count = members.len();
        if let Ok(clean) = source.pull_bounded_date(&read, ordinal).and_then(|raw| {
            env.feed
                .project_expr_corpus_batch(descriptor.source, handle, raw)
        }) {
            let mut opens = BTreeMap::new();
            match clean.rows {
                CleanRows::Numeric(rows) => {
                    for row in rows {
                        let Some(symbol) = symbol_by_id.get(&row.instrument) else {
                            continue;
                        };
                        for (field, number) in row.fields {
                            if field.as_str() == "open" {
                                opens.insert((*symbol).clone(), number);
                            }
                        }
                    }
                }
                CleanRows::Typed(rows) => {
                    for row in rows {
                        let symbol = row.values.iter().find_map(|(f, v)| match v {
                            TypedValue::Text(s) if f.as_str() == "symbol" => Some(s),
                            _ => None,
                        });
                        let Some(symbol) = symbol.filter(|s| symbols.contains(*s)) else {
                            continue;
                        };
                        for (field, value) in &row.values {
                            if let TypedValue::Number(number) = value
                                && field.as_str() == "open"
                            {
                                opens.insert(symbol.clone(), *number);
                            }
                        }
                    }
                }
            }
            let _ = inspect_daily_execution_coverage(
                root,
                ymd,
                &members,
                &symbols,
                &opens,
                &execution_listings.dates,
                env.security_code_history(source_name).map(AsRef::as_ref),
            );
        }
        days.push((date, member_count));
    }
    source.finish_bounded_read(&read)?;
    if execution_listings.historical.is_some() || security_code_history.is_some() {
        let reopened = execution_listing_dates(
            root,
            (&observation_versions["stock_basic"], execution_cutoff),
            source_name,
            &symbols,
            execution_grant,
            true,
            env.security_code_history(source_name).map(AsRef::as_ref),
        )?;
        largest = largest.max(
            execution_listings
                .retained_bytes
                .checked_add(reopened.peak_bytes)
                .ok_or_else(|| coverage_err("execution listing closing peak overflow"))?,
        );
        if reopened.primary_identity != execution_listings.primary_identity
            || reopened.historical != execution_listings.historical
        {
            return Err(coverage_err(
                "execution listing evidence changed during coverage inspection",
            ));
        }
    }
    let mut reopened_versions = fetch_state_snapshot(root, &tables)?;
    let reopened_index = selected_index_snapshot(root, max_allocation_bytes / 4)?;
    reopened_versions.insert("index_weight/000300.SH".into(), reopened_index.0.clone());
    if reopened_versions != observation_versions {
        return Err(coverage_err("source changed during coverage inspection"));
    }
    if reopened_index != index_snapshot {
        return Err(coverage_err(
            "CSI 300 shard changed during coverage inspection",
        ));
    }
    Ok(StyleCoverage {
        dataset: dataset.into(),
        source: source_name.clone(),
        listing_source,
        security_code_history,
        fingerprint_version,
        content_fingerprint: format!("{:x}", digest.finalize()),
        calendar_fingerprint: calendar.lineage().content_fingerprint().into(),
        universe: universe.clone(),
        symbols: symbols.into_iter().collect(),
        days,
        largest_partition_allocation_bytes: largest
            .checked_add(context_budget)
            .ok_or_else(|| coverage_err("code-history coverage allocation overflow"))?,
    })
}

fn verify_style_coverage_under_lease(
    env: &AssembledDataEnv,
    expected: &StyleCoverage,
    required: &BTreeMap<String, String>,
    window: DateRange,
    cap: u64,
    lease: &FetchLock,
) -> Result<(), DataError> {
    let actual = inspect_style_coverage(
        env,
        &expected.universe,
        required,
        window,
        cap,
        Some(expected),
        Some(lease),
        expected.research_as_of(),
    )?;
    if actual.fingerprint_version != expected.fingerprint_version
        || actual.content_fingerprint != expected.content_fingerprint
        || actual.calendar_fingerprint != expected.calendar_fingerprint
        || actual.days.len() != expected.days.len()
    {
        return Err(coverage_err(
            "Data observations or bindings changed during bounded acquisition",
        ));
    }
    Ok(())
}

pub(super) fn acquire_style_coverage(
    env: &AssembledDataEnv,
    universe: &UniverseDefinition,
    required: &BTreeMap<String, String>,
    window: DateRange,
    cap: u64,
    as_of: Timestamp,
) -> Result<StyleCoverage, DataError> {
    inspect_style_coverage(
        env,
        universe,
        required,
        window,
        cap,
        None,
        None,
        Some(as_of),
    )
}

fn charge(cells: usize, fields: usize, extra: u64, cap: u64) -> Result<u64, DataError> {
    let bytes = cells
        .checked_mul(fields)
        .and_then(|n| {
            n.checked_mul(std::mem::size_of::<f64>() + std::mem::size_of::<Option<MissingReason>>())
        })
        .and_then(|n| (n as u64).checked_add(extra))
        .ok_or_else(|| input_err("allocation size overflow"))?;
    if bytes > cap {
        return Err(DataError::ResourceLimit {
            detail: format!("bounded factor inputs require {bytes} bytes; grant {cap}"),
        });
    }
    Ok(bytes)
}

fn style_input_allocation(
    dates: usize,
    instruments: usize,
    fields: usize,
    membership_entries: usize,
    cap: u64,
) -> Result<u64, DataError> {
    let cells = dates
        .checked_mul(instruments)
        .ok_or_else(|| input_err("axis size overflow"))?;
    let extra = dates
        .checked_mul(256)
        .and_then(|n| n.checked_add(membership_entries.checked_mul(128)?))
        .and_then(|n| {
            n.checked_add(
                instruments.checked_mul(2048usize.checked_add(fields.checked_mul(128)?)?)?,
            )
        })
        .and_then(|n| u64::try_from(n).ok())
        .ok_or_else(|| input_err("axis accounting overflow"))?;
    charge(cells, fields, extra, cap)
}

struct StyleInputScope {
    first: usize,
    end: usize,
    instruments: Vec<InstrumentId>,
    columns: Vec<usize>,
    mask_fingerprint: String,
}

pub(super) struct AcquiredStyleInputs {
    raw: Panel,
    resolved_base: String,
    resolved_excludes: Vec<String>,
    source_version: DataVersion,
    participation: Vec<BTreeSet<InstrumentId>>,
    pub(super) mask_fingerprint: String,
    pub(super) observation_fingerprint: String,
    pub(super) retained_allocation_bytes: u64,
    read_lease: FetchLock,
    security_code_history: Option<SecurityCodeHistorySnapshot>,
}

impl AcquiredStyleInputs {
    pub(super) fn security_code_history(&self) -> Option<&SecurityCodeHistorySnapshot> {
        self.security_code_history.as_ref()
    }

    pub(super) fn dates(&self) -> &[TradingDate] {
        self.raw.dates()
    }

    pub(super) fn instruments(&self) -> &[InstrumentId] {
        self.raw.instruments()
    }

    pub(super) fn listing_lake(
        &self,
        env: &AssembledDataEnv,
        coverage: &StyleCoverage,
        cap: usize,
    ) -> Result<UniverseLake, DataError> {
        if self.security_code_history != coverage.security_code_history
            || self.security_code_history
                != env.code_history_snapshot(&coverage.source, coverage.research_as_of())?
        {
            return Err(input_err(
                "listing acquisition code-history context differs",
            ));
        }
        let lake = env.universe_lake_as_of(coverage.research_as_of())?;
        match &coverage.listing_source {
            None => Ok(lake),
            Some(source) => {
                let lake = lake
                    .with_listing_cutoff_under_lease(source.as_of, cap, &self.read_lease)
                    .map_err(|e| input_err(e.to_string()))?;
                if lake.listing_source() != Some(source) {
                    return Err(input_err("listing source changed"));
                }
                Ok(lake)
            }
        }
    }

    fn full_scope(&self) -> StyleInputScope {
        StyleInputScope {
            first: 0,
            end: self.dates().len(),
            instruments: self.instruments().to_vec(),
            columns: (0..self.instruments().len()).collect(),
            mask_fingerprint: self.mask_fingerprint.clone(),
        }
    }

    fn window_scope(
        &self,
        symbols: &BTreeMap<u64, String>,
        window: DateRange,
    ) -> Result<StyleInputScope, DataError> {
        let first = self
            .dates()
            .iter()
            .position(|&d| d == TradingDate::from(window.start()))
            .ok_or_else(|| input_err("window start is off the calculation axis"))?;
        let end = self
            .dates()
            .iter()
            .position(|&d| d == TradingDate::from(window.end()))
            .map(|i| i + 1)
            .filter(|end| *end > first)
            .ok_or_else(|| input_err("window end is off the calculation axis"))?;
        if first == 0 && end == self.dates().len() {
            return Ok(self.full_scope());
        }
        let instruments = self.participation[first..end]
            .iter()
            .flat_map(|members| members.iter().copied())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        if instruments.is_empty() {
            return Err(input_err("execution membership union is empty"));
        }
        let columns = instruments
            .iter()
            .map(|id| {
                self.instruments()
                    .binary_search(id)
                    .map_err(|_| input_err("execution member is absent from calculation union"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let symbol_by_id = instruments
            .iter()
            .map(|id| {
                symbols
                    .get(&id.as_u64())
                    .map(|symbol| (*id, symbol.as_str()))
                    .ok_or_else(|| input_err("execution symbol identity is absent"))
            })
            .collect::<Result<BTreeMap<_, _>, _>>()?;
        let participation = self.dates()[first..end]
            .iter()
            .zip(&self.participation[first..end])
            .map(|(date, members)| {
                let civil = Date::try_from(*date)
                    .map_err(|e| input_err(format!("invalid calculation trading date: {e}")))?;
                let mut symbols = members
                    .iter()
                    .map(|id| symbol_by_id[id])
                    .collect::<Vec<_>>();
                symbols.sort_unstable();
                Ok((civil, symbols))
            })
            .collect::<Result<Vec<_>, DataError>>()?;
        let mask_fingerprint = UniverseLake::participation_fingerprint_rows(
            &self.resolved_base,
            &self.resolved_excludes,
            participation,
        );
        Ok(StyleInputScope {
            first,
            end,
            instruments,
            columns,
            mask_fingerprint,
        })
    }

    fn bound_scope(
        &self,
        symbols: &BTreeMap<u64, String>,
        window: DateRange,
    ) -> Result<StyleInputScope, DataError> {
        if self.dates().last().copied() != Some(TradingDate::from(window.end())) {
            return Err(input_err(
                "execution window must be a nonempty calculation suffix",
            ));
        }
        self.window_scope(symbols, window)
    }

    fn project_channel(
        &self,
        values: &[f64],
        missing: &[Option<MissingReason>],
        scope: &StyleInputScope,
    ) -> (Vec<f64>, Vec<Option<MissingReason>>) {
        let cells = (scope.end - scope.first) * scope.columns.len();
        let mut selected_values = Vec::with_capacity(cells);
        let mut selected_missing = Vec::with_capacity(cells);
        for row in scope.first..scope.end {
            for column in &scope.columns {
                let i = row * self.instruments().len() + column;
                selected_values.push(values[i]);
                selected_missing.push(missing[i].clone());
            }
        }
        (selected_values, selected_missing)
    }

    fn version(
        &self,
        registry: &DatasetRegistry,
        fields: Vec<FieldName>,
        input_fields: Vec<FieldName>,
        basis: PanelPriceBasis,
        with_universe: bool,
        scope: &StyleInputScope,
    ) -> Result<PanelVersion, DataError> {
        let universe = if with_universe {
            Some(PoolSnapshotVersion::ExplicitContract {
                fingerprint: crate::feed::pool::pool_contract_fingerprint(&PoolContract {
                    base: PoolBase::Explicit(scope.instruments.clone()),
                    include_delisted: false,
                    permission_floor: Permission::Full,
                    mask_fingerprint: Some(scope.mask_fingerprint.clone()),
                })?,
            })
        } else {
            None
        };
        let lineages = scope
            .instruments
            .iter()
            .map(|id| {
                PanelInputLineage::new(*id, input_fields.clone(), self.source_version.clone())
            })
            .collect();
        PanelVersion::try_new_for_axes_with_code_history(
            registry,
            fields,
            lineages,
            self.raw.version().as_of(),
            self.raw.version().calendar().clone(),
            universe,
            basis,
            &self.dates()[scope.first..scope.end],
            &scope.instruments,
            self.security_code_history.clone(),
        )
    }

    fn panel_scope(
        &self,
        registry: &DatasetRegistry,
        output_fields: &[FieldName],
        basis: PanelPriceBasis,
        with_universe: bool,
        max_allocation_bytes: u64,
        scope: &StyleInputScope,
    ) -> Result<Panel, DataError> {
        let _source_lease = &self.read_lease;
        let mut fields = output_fields.to_vec();
        fields.sort_by(|a, b| a.as_str().cmp(b.as_str()));
        fields.dedup();
        if fields.is_empty() || fields.len() != output_fields.len() {
            return Err(input_err("empty or duplicate output fields"));
        }
        let input_fields = crate::panel::required_physical_input_fields(&fields, basis);
        let dates = &self.dates()[scope.first..scope.end];
        let cells = dates
            .len()
            .checked_mul(scope.instruments.len())
            .ok_or_else(|| input_err("axis overflow"))?;
        let simultaneous_fields = input_fields.len()
            + if basis == PanelPriceBasis::Raw {
                0
            } else {
                fields.len()
            };
        charge(
            cells,
            simultaneous_fields + 1,
            1024 * (dates.len() + scope.instruments.len()) as u64
                + if self.security_code_history.is_some() {
                    SNAPSHOT_OWNER_MAX_BYTES as u64
                } else {
                    0
                },
            max_allocation_bytes,
        )?;
        let mut values = Vec::with_capacity(cells * input_fields.len());
        let mut missing = Vec::with_capacity(cells * input_fields.len());
        for field in &input_fields {
            let (field_values, field_missing) = self.project_channel(
                self.raw.field_values(field)?,
                self.raw.field_missing(field)?,
                scope,
            );
            values.extend(field_values);
            missing.extend(field_missing);
        }
        let (values, missing) = crate::feed::pool::apply_panel_price_basis(
            &input_fields,
            &fields,
            dates,
            &scope.instruments,
            basis,
            values,
            missing,
        )?;
        let core = PanelCore::try_new(
            fields.len(),
            dates.to_vec(),
            scope.instruments.clone(),
            values,
            missing,
        )?;
        let version = self.version(registry, fields, input_fields, basis, with_universe, scope)?;
        Panel::try_new(core, self.raw.marks().to_vec(), version)
    }

    pub(super) fn research_execution_panel(
        &self,
        env: &AssembledDataEnv,
        fields: &[FieldName],
        basis: PanelPriceBasis,
        window: DateRange,
        instruments: &[InstrumentId],
        cap: u64,
    ) -> Result<Panel, DataError> {
        let mut scope = self.bound_scope(&env.symbol_ids, window)?;
        if instruments.is_empty() || instruments.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(input_err(
                "research execution instruments must be ordered and nonempty",
            ));
        }
        scope.columns = instruments
            .iter()
            .map(|id| {
                self.instruments().binary_search(id).map_err(|_| {
                    input_err("execution dependency absent from genuine calculation inputs")
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        scope.instruments = instruments.to_vec();
        self.panel_scope(&env.registry, fields, basis, false, cap, &scope)
    }

    pub(super) fn research_window_panel(
        &self,
        env: &AssembledDataEnv,
        fields: &[FieldName],
        basis: PanelPriceBasis,
        window: DateRange,
        instruments: &[InstrumentId],
        cap: u64,
    ) -> Result<Panel, DataError> {
        let mut scope = self.window_scope(&env.symbol_ids, window)?;
        if instruments.is_empty() || instruments.windows(2).any(|p| p[0] >= p[1]) {
            return Err(input_err(
                "history instruments must be ordered and nonempty",
            ));
        }
        scope.columns = instruments
            .iter()
            .map(|id| {
                self.instruments()
                    .binary_search(id)
                    .map_err(|_| input_err("history dependency absent from leased inputs"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        scope.instruments = instruments.to_vec();
        self.panel_scope(&env.registry, fields, basis, false, cap, &scope)
    }

    pub(super) fn research_index_close(
        &self,
        env: &AssembledDataEnv,
        source: &str,
        dates: &[TradingDate],
        cap: u64,
    ) -> Result<ResearchIndexClose, DataError> {
        if self.raw.version().calendar().source() != source {
            return Err(input_err(
                "benchmark source differs from leased market source",
            ));
        }
        if self.security_code_history
            != env.code_history_snapshot(source, Some(self.raw.version().as_of()))?
        {
            return Err(input_err("benchmark code-history context differs"));
        }
        read_index_close(env, source, dates, self.raw.version().as_of(), cap)
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "bounded style materialization takes explicit coverage, window, cutoff, visibility, cap, and successor axis"
)]
pub(super) fn materialize_style_inputs(
    env: &mut AssembledDataEnv,
    coverage: &StyleCoverage,
    required: &BTreeMap<String, String>,
    window: DateRange,
    as_of: Timestamp,
    visibility: &VisibilityCtx,
    max_allocation_bytes: u64,
    successors: &BTreeSet<String>,
) -> Result<AcquiredStyleInputs, DataError> {
    visibility
        .check_query_point(as_of)
        .map_err(|e| input_err(format!("visibility: {e}")))?;
    let context_budget = env.code_history_budget(&coverage.source, 5, max_allocation_bytes)?;
    let max_allocation_bytes = max_allocation_bytes - context_budget;
    let security_code_history = env.code_history_snapshot(&coverage.source, Some(as_of))?;
    if security_code_history != coverage.security_code_history {
        return Err(input_err(
            "input code-history context differs from admitted coverage",
        ));
    }
    if security_code_history.is_some() && inclusive_research_cutoff(visibility)? != as_of {
        return Err(input_err(
            "code-history visibility differs from inclusive input cutoff",
        ));
    }
    let root = PathBuf::from(
        env.tushare_roots
            .get(&coverage.source)
            .ok_or_else(|| input_err("configured source is absent"))?,
    );
    let read_lease =
        FetchLock::acquire(&root).map_err(|e| input_err(format!("source is busy: {e}")))?;
    let calendar = env.bound_calendar()?;
    let as_of_day = calendar
        .semantics()
        .trading_date_of(as_of)
        .map_err(|e| input_err(format!("calendar cutoff: {e}")))?;
    if calendar.lineage().source() != coverage.source || TradingDate::from(window.end()) > as_of_day
    {
        return Err(input_err("calendar or observation cutoff differs"));
    }
    let dates = calendar
        .semantics()
        .trading_days_in(window)
        .iter()
        .copied()
        .filter(|date| visibility.admits_day(*date))
        .collect::<Vec<_>>();
    if dates.is_empty() {
        return Err(input_err("empty calculation axis"));
    }
    let (Some(&(first_day, _)), Some(&(last_day, _))) =
        (coverage.days.first(), coverage.days.last())
    else {
        return Err(input_err("empty coverage"));
    };
    let coverage_window =
        DateRange::new(first_day, last_day).ok_or_else(|| input_err("coverage range"))?;
    let mut admitted_members = 0usize;
    for date in &dates {
        let day = coverage
            .days
            .binary_search_by_key(date, |(d, _)| TradingDate::from(*d))
            .ok()
            .map(|i| coverage.days[i])
            .ok_or_else(|| input_err("calculation date is outside admitted coverage"))?;
        admitted_members = admitted_members
            .checked_add(day.1)
            .ok_or_else(|| input_err("admitted membership overflow"))?;
    }
    let admitted_symbols = coverage
        .symbols
        .iter()
        .chain(successors.iter())
        .map(String::as_str)
        .collect::<BTreeSet<_>>();
    let _ = style_input_allocation(
        dates.len(),
        admitted_symbols.len(),
        required.len(),
        admitted_members,
        max_allocation_bytes,
    )?;
    verify_style_coverage_under_lease(
        env,
        coverage,
        required,
        coverage_window,
        max_allocation_bytes,
        &read_lease,
    )?;
    let lake = env.universe_lake_as_of(Some(as_of))?;
    let selection = lake
        .resolve_selection(&coverage.universe)
        .map_err(|e| input_err(e.to_string()))?;
    let lake = if let Some(source) = &coverage.listing_source {
        if source.as_of != as_of {
            return Err(input_err("listing research cutoff differs"));
        }
        let lake = lake
            .with_listing_cutoff_under_lease(
                as_of,
                (max_allocation_bytes / 8) as usize,
                &read_lease,
            )
            .map_err(|e| input_err(e.to_string()))?;
        if lake.listing_source() != Some(source) {
            return Err(input_err("listing source changed"));
        }
        lake
    } else if selection.sorted_excludes().is_empty() {
        lake
    } else {
        return Err(input_err(
            "age-filtered materialization lacks listing evidence",
        ));
    };
    let resolved_base = selection.resolved_base().to_owned();
    let civil_dates = dates
        .iter()
        .map(|&d| {
            Date::try_from(d).map_err(|e| input_err(format!("calculation date out of range: {e}")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if resolved_base == "free_cap_top(4000)" {
        ranked_members_budget(
            &root,
            &civil_dates,
            dates
                .len()
                .checked_mul(4000)
                .ok_or_else(|| input_err("rank axis overflow"))?,
            max_allocation_bytes
                .checked_sub(lake.listing_retained_bytes() as u64)
                .ok_or_else(|| input_err("listing context exceeds participation grant"))?,
        )?;
    }
    let participation = lake
        .participation(&resolved_base, selection.sorted_excludes(), &civil_dates)
        .map_err(|e| input_err(e.to_string()))?;
    let mask_fingerprint = UniverseLake::participation_fingerprint(
        &resolved_base,
        selection.sorted_excludes(),
        &participation,
    );
    drop(lake);
    let mut symbols = participation
        .iter()
        .flat_map(|(_, members)| members.iter().cloned())
        .collect::<BTreeSet<_>>();
    symbols.extend(successors.iter().cloned());
    validate_context_symbols(security_code_history.as_ref(), &symbols)?;
    let instruments = symbols
        .iter()
        .map(|s| crate::storage::sources::stable_instrument_id(s))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    let symbol_ids = symbols
        .iter()
        .map(|s| {
            (
                crate::storage::sources::stable_instrument_id(s).as_u64(),
                s.clone(),
            )
        })
        .collect::<BTreeMap<_, _>>();
    if symbol_ids.len() != symbols.len()
        || symbol_ids
            .iter()
            .any(|(id, symbol)| env.symbol_ids.get(id).is_some_and(|prior| prior != symbol))
    {
        return Err(input_err(
            "historical symbols collide with an existing instrument authority",
        ));
    }
    let instrument_index = instruments
        .iter()
        .enumerate()
        .map(|(i, id)| (*id, i))
        .collect::<BTreeMap<_, _>>();
    let fields = required.keys().map(FieldName::new).collect::<Vec<_>>();
    let field_index = fields
        .iter()
        .enumerate()
        .map(|(i, f)| (f.as_str(), i))
        .collect::<BTreeMap<_, _>>();
    let cells = dates
        .len()
        .checked_mul(instruments.len())
        .ok_or_else(|| input_err("axis size overflow"))?;
    let membership_entries = participation.iter().try_fold(0usize, |n, (_, members)| {
        n.checked_add(members.len())
            .ok_or_else(|| input_err("membership size overflow"))
    })?;
    let retained = style_input_allocation(
        dates.len(),
        instruments.len(),
        fields.len(),
        membership_entries,
        max_allocation_bytes,
    )?;
    if retained
        .checked_add(coverage.largest_partition_allocation_bytes)
        .is_none_or(|n| n > max_allocation_bytes)
    {
        return Err(DataError::ResourceLimit {
            detail: "input planes plus one canonical source partition exceed the frozen cap".into(),
        });
    }
    let mut values = vec![f64::NAN; cells * fields.len()];
    let mut missing = vec![Some(MissingReason::Missing); cells * fields.len()];
    let handle = env.registry.resolve(&coverage.dataset)?;
    let descriptor = env.registry.descriptor(&handle);
    let capabilities = env.feed.inspect_source_capabilities(descriptor.source)?;
    let source = TushareHiveSource::new(descriptor.source, &root)
        .for_factor_history()
        .with_schema_map(capabilities.schema_map)
        .with_derived_fields(capabilities.derived_fields)
        .with_security_code_history(
            env.security_code_history(&coverage.source).cloned(),
            Some(as_of),
        )?;
    drop(capabilities.capabilities);
    let read = source.begin_bounded_read(window)?;
    let source = source.with_symbols(symbols.into_iter().collect());
    if read.len() != dates.len() {
        return Err(input_err("bounded source date axis differs"));
    }
    for (t, date) in dates.iter().enumerate() {
        let expected_ymd = Date::try_from(*date)
            .and_then(chrono::NaiveDate::try_from)
            .map_err(|e| input_err(format!("invalid bounded source trading date: {e}")))?
            .format("%Y%m%d")
            .to_string();
        if read.date(t) != Some(expected_ymd.as_str()) {
            return Err(input_err("bounded source trading date differs"));
        }
        let clean = env.feed.project_expr_corpus_batch(
            descriptor.source,
            handle,
            source.pull_bounded_date(&read, t)?,
        )?;
        let CleanRows::Numeric(rows) = clean.rows else {
            return Err(input_err("canonical source is not numeric"));
        };
        let mut seen = BTreeSet::new();
        for row in rows {
            let Some(&i) = instrument_index.get(&row.instrument) else {
                return Err(input_err(
                    "source returned an instrument outside its declared union",
                ));
            };
            if !seen.insert(row.instrument) {
                return Err(input_err("duplicate canonical instrument/date"));
            }
            for (field, value) in row.fields {
                if let Some(&f) = field_index.get(field.as_str()) {
                    let offset = f * cells + t * instruments.len() + i;
                    if value.is_infinite() {
                        return Err(input_err("infinite canonical observation"));
                    }
                    values[offset] = value;
                    missing[offset] = if value.is_nan() {
                        Some(row.missing.clone().unwrap_or(MissingReason::Missing))
                    } else {
                        None
                    };
                }
            }
        }
    }
    source.finish_bounded_read(&read)?;
    let received_at = read.received_at();
    drop(read);
    drop(source);
    drop(field_index);
    drop(instrument_index);
    let verification_grant = max_allocation_bytes - retained;
    verify_style_coverage_under_lease(
        env,
        coverage,
        required,
        coverage_window,
        verification_grant,
        &read_lease,
    )?;
    let source_version = DataVersion {
        dataset: handle,
        schema: SchemaVersion { major: 1, minor: 0 },
        fingerprint: coverage.content_fingerprint.clone(),
        created_at: received_at,
        supersedes: None,
    };
    let lineages = instruments
        .iter()
        .map(|id| PanelInputLineage::new(*id, fields.clone(), source_version.clone()))
        .collect();
    let core = PanelCore::try_new(fields.len(), dates, instruments, values, missing)?;
    let version = PanelVersion::try_new_for_axes_with_code_history(
        &env.registry,
        fields,
        lineages,
        as_of,
        calendar.lineage().clone(),
        None,
        PanelPriceBasis::Raw,
        core.dates(),
        core.instruments(),
        security_code_history.clone(),
    )?;
    let raw = Panel::try_new(core, vec![], version)?;
    let participation = participation
        .into_iter()
        .map(|(_, members)| {
            members
                .iter()
                .map(|s| crate::storage::sources::stable_instrument_id(s))
                .collect()
        })
        .collect();
    env.symbol_ids.extend(symbol_ids);
    Ok(AcquiredStyleInputs {
        raw,
        resolved_base,
        resolved_excludes: selection.sorted_excludes().to_vec(),
        source_version,
        participation,
        mask_fingerprint,
        observation_fingerprint: coverage.content_fingerprint.clone(),
        retained_allocation_bytes: retained + context_budget,
        read_lease,
        security_code_history,
    })
}
