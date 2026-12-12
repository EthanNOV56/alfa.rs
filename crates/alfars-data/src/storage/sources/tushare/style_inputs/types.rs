//! Style-input coverage verification, partition validation, and lease checks (L1).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use alfars_core::time::{Date, DateRange, Frequency, Timestamp, TradingDate};

use super::super::factor_state::{execution_listing_dates, inspect_daily_execution_coverage};
use super::super::hive::{
    checkpoint_logical_path, full_product, latest_pit_observed_at, partition_file,
    pit_version_file, read_parquet,
};
use super::super::pit_helpers::{FetchLock, inspect_file};
use super::super::security_code_history::{SecurityCodeHistorySnapshot, hash_context};
use super::super::source::TushareHiveSource;
use super::super::state::{FetchState, get_str};
use super::super::universe::types::{
    ListingSource, UniverseDefinition, UniverseLake, ranked_members_budget,
};
use crate::{
    AssembledDataEnv, CleanRows, DataError, DatasetDescriptor, FieldDType, PitRule, Sha256Hasher,
    SourceCapabilities, TypedValue, ZoneBasis,
};

pub(super) fn coverage_err(message: impl Into<String>) -> DataError {
    DataError::Contract {
        detail: format!("factor coverage: {}", message.into()),
    }
}

pub(super) fn input_err(reason: impl Into<String>) -> DataError {
    DataError::Internal {
        reason: format!("bounded factor inputs: {}", reason.into()),
    }
}

pub(super) fn ranked_symbol_union(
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

pub(super) fn coverage_needs_basic(capabilities: &SourceCapabilities, ranked: bool) -> bool {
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

pub(super) fn fetch_state_snapshot(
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

pub(super) fn selected_index_path(root: &Path) -> Result<(String, PathBuf), DataError> {
    let logical = checkpoint_logical_path("000300.SH").map_err(|e| coverage_err(e.to_string()))?;
    let observed = latest_pit_observed_at(&root.join("pit"), "index_weight", &logical)
        .map_err(|e| coverage_err(e.to_string()))?
        .ok_or_else(|| coverage_err("CSI 300 has no per-code PIT observation"))?;
    let version = pit_version_file(&root.join("pit"), "index_weight", &logical, &observed)
        .map_err(|e| coverage_err(e.to_string()))?;
    Ok((observed, version))
}

pub(super) fn selected_index_snapshot(
    root: &Path,
    cap: u64,
) -> Result<(String, String, u64), DataError> {
    let (observed, version) = selected_index_path(root)?;
    let mut digest = Sha256Hasher::new();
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
        digest.finalize_hex(),
        retained_bytes + current_bytes,
    ))
}

pub(super) fn binding_bytes(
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
pub(super) enum StyleFingerprintVersion {
    PrimaryV4,
    HistoricalV5,
    CodeHistoryV6,
}

pub(crate) struct StyleCoverage {
    pub(super) dataset: String,
    pub(crate) source: String,
    pub(super) listing_source: Option<ListingSource>,
    pub(super) security_code_history: Option<SecurityCodeHistorySnapshot>,
    pub(super) fingerprint_version: StyleFingerprintVersion,
    pub(super) content_fingerprint: String,
    pub(super) calendar_fingerprint: String,
    pub(super) universe: UniverseDefinition,
    pub(super) symbols: Vec<String>,
    pub(super) days: Vec<(Date, usize)>,
    pub(super) largest_partition_allocation_bytes: u64,
}

impl StyleCoverage {
    pub(super) fn research_as_of(&self) -> Option<Timestamp> {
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
    let descriptor = env.registry.descriptor(&handle)?;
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
    let mut digest = Sha256Hasher::new();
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
        let table_path =
            full_product(&root.join("hive"), table).map_err(|e| coverage_err(e.to_string()))?;
        largest = largest.max(inspect_file(&table_path, table, &mut digest, grant)?);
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
        serde_json::to_writer(&mut digest, historical).map_err(|e| coverage_err(e.to_string()))?;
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
            let part_path = partition_file(&root.join("hive"), table, "trade_date", ymd)
                .map_err(|e| coverage_err(e.to_string()))?;
            largest = largest.max(inspect_file(
                &part_path,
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
        content_fingerprint: digest.finalize_hex(),
        calendar_fingerprint: calendar.lineage().content_fingerprint().into(),
        universe: universe.clone(),
        symbols: symbols.into_iter().collect(),
        days,
        largest_partition_allocation_bytes: largest
            .checked_add(context_budget)
            .ok_or_else(|| coverage_err("code-history coverage allocation overflow"))?,
    })
}

pub(super) fn verify_style_coverage_under_lease(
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

pub(crate) fn acquire_style_coverage(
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
