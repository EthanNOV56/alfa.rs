//! Full authentic market preparation under the campaign cap, without inventing
//! scores or repeating selection/training. No portfolio result is produced.
use super::*;
use alfars_core::time::{Date, SystemClock, Timestamp};
use alfars_data::legacy::research::factor_inputs::daily_factor_input_allocation;
use serde::ser::SerializeMap;
use std::io::Write;

// Separate from the exchange owner reservation; also covers serializer/path metadata.
const TERMINAL_SUPPORT_RESERVE: usize = 256 * 1024;

struct SupportWriter {
    writer: std::io::BufWriter<std::fs::File>,
    remaining: usize,
}

impl Write for SupportWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if bytes.len() > self.remaining {
            return Err(std::io::Error::other("terminal support exceeds 32 MiB"));
        }
        self.writer.write_all(bytes)?;
        self.remaining -= bytes.len();
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.writer.flush()
    }
}

struct ClosureTerms<'a> {
    exchange: &'a alfars_data::legacy::research::ShareExchangeSnapshot,
    symbols: &'a BTreeSet<String>,
    start: Date,
    end: Date,
}

impl serde::Serialize for ClosureTerms<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.exchange.terms().iter().filter(|term| {
            term.recognition_date() >= self.start
                && term.recognition_date() <= self.end
                && self.symbols.contains(&term.predecessor)
        }))
    }
}

struct BenchmarkSources<'a> {
    owner: &'a alfars_data::legacy::research::ResearchBenchmarkDependencies,
    dates: &'a [TradingDate],
}

impl serde::Serialize for BenchmarkSources<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(
            self.dates
                .iter()
                .enumerate()
                .map(|(row, date)| (date, self.owner.fingerprint_at(row).unwrap())),
        )
    }
}

// Doubled native capacities bound the pair's two signals and shared label.
// Fitted projections retain the existing 256-byte public allowance separately.
pub(super) fn caller_envelope(
    dates: usize,
    assets: usize,
    fitted: usize,
    metadata: usize,
    model_bytes: usize,
) -> (usize, usize) {
    let cells = mul(dates, assets).unwrap();
    let cell_bytes = 2
        * (size_of::<f64>()
            + size_of::<Option<alfars_contracts::market::missing::MissingReason>>())
        + size_of::<Option<f64>>()
        + size_of::<Option<alfars_diag::legacy::factor_evidence::LabelMissingReason>>();
    let planes = sum(&[
        mul(cells, cell_bytes).unwrap(),
        mul(3 * dates, size_of::<TradingDate>()).unwrap(),
        mul(3 * assets, size_of::<InstrumentId>()).unwrap(),
    ])
    .unwrap();
    let model = sum(&[
        mul(cells, 112).unwrap(),
        fitted,
        metadata,
        model_bytes,
        64 * 1024 * 1024,
    ])
    .unwrap();
    let pair = sum(&[
        mul(planes, 2).unwrap(),
        mul(fitted, 2).unwrap(),
        metadata,
        64 * 1024 * 1024,
    ])
    .unwrap();
    (model, pair)
}

#[allow(clippy::too_many_arguments)]
fn caller_bound(
    plan: &crate::strat_catalog_source::StratCatalogPlanSummary,
    frozen: crate::strat_catalog_source::CatalogInputs<'_>,
    coverage: &alfars_data::legacy::research::factor_coverage::DailyFactorCoverage,
    required: &BTreeMap<String, String>,
    label_version: &StablePanelVersion,
    dates: &[TradingDate],
    assets: usize,
) -> serde_json::Value {
    let root =
        std::path::PathBuf::from(std::env::var_os("ALFARS_TEST_ALLOCATION_EVIDENCE").unwrap());
    let selection: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("selection.json")).unwrap()).unwrap();
    let models: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("models.json")).unwrap()).unwrap();
    assert_eq!(selection["plan_id"], plan.plan_id);
    assert_eq!(selection["library_version"], plan.library_version);
    assert_eq!(coverage.listing_source, frozen.coverage().listing_source);
    assert_eq!(label_version.dates, dates);
    assert_eq!(label_version.instruments.len(), assets);
    let features = selection["selected"].as_array().unwrap().len();
    let windows = models["windows"].as_array().unwrap();
    assert_eq!((dates.len(), features, windows.len()), (5025, 189, 59));
    if std::env::var_os("ALFARS_TEST_REPLAY_ALLOCATION_OPT").is_some() {
        // Benchmark dependencies may widen the acquired axis; it is an upper
        // bound on the retained campaign's 5,130-column score owner.
        assert!(assets >= 5130);
    } else {
        assert_eq!(assets, 5130);
    }
    let first = &windows[0];
    let fit_days = dates
        .iter()
        .filter(|day| {
            day.days() >= first["training_start"].as_u64().unwrap()
                && day.days() <= first["training_end"].as_u64().unwrap()
        })
        .count();
    assert_eq!(fit_days, 2431);
    assert_eq!(first["training_start"], plan.selection_window.start.days());
    assert_eq!(first["training_end"], plan.selection_window.end.days());
    for window in windows {
        assert_eq!(
            window["feature_importance"].as_array().unwrap().len(),
            features
        );
    }
    let model_bytes = windows
        .iter()
        .map(|window| window["model_text"].as_str().unwrap().len())
        .sum();
    // 32 copies cover both summary rosters, native/JSON origin representations,
    // all label lineage and the replay summary copies. The explicit feature
    // allowance covers the two methods' four arrays per window plus repeated
    // baseline fingerprints; it is applied outside the 32x metadata allowance.
    let measured_metadata = alfars_core::codec::canonical_json::canonical_json_exact_len(&(
        frozen,
        coverage,
        required,
        &selection,
        &models,
        label_version,
    ))
    .unwrap();
    let window_allowance = mul(mul(windows.len(), features).unwrap(), 4096).unwrap();
    let metadata = sum(&[
        mul(measured_metadata, 32).unwrap(),
        window_allowance,
        mul(dates.len(), 128).unwrap(),
    ])
    .unwrap();
    let fitted =
        super::super::fitted::FittedScores::allocation_bound(fit_days, assets, features).unwrap();
    let (model, pair) = caller_envelope(dates.len(), assets, fitted, metadata, model_bytes);
    serde_json::json!({"bound":model.max(pair), "model":model, "pair":pair,
        "measured_metadata":measured_metadata, "metadata_envelope":metadata,
        "window_allowance":window_allowance, "fitted_bound":fitted,
        "model_text_bytes":model_bytes, "dates":dates.len(), "assets":assets,
        "features":features, "windows":windows.len(), "fit_days":fit_days,
        "label_lineage":label_version.fingerprint})
}

fn native_caller_bound(
    plan: &crate::strat_catalog_source::StratCatalogPlanSummary,
    frozen: crate::strat_catalog_source::CatalogInputs<'_>,
    coverage: &alfars_data::legacy::research::factor_coverage::DailyFactorCoverage,
    required: &BTreeMap<String, String>,
    assets: usize,
    calendar: &alfars_data::PanelCalendarLineage,
) -> serde_json::Value {
    let calendar = (
        calendar.source(),
        calendar.market(),
        match calendar.kind() {
            alfars_core::time::CalendarKind::Trading => "trading",
            alfars_core::time::CalendarKind::Publication => "publication",
            alfars_core::time::CalendarKind::ConnectChannel => "connect_channel",
        },
        match calendar.version() {
            alfars_core::time::CalendarVersion::Official => "official",
            alfars_core::time::CalendarVersion::Forecast => "forecast",
        },
        calendar.published_at().micros(),
        calendar.rule_schema(),
        calendar.content_fingerprint(),
    );
    let days = coverage.days.len();
    let row = |date| {
        coverage
            .days
            .iter()
            .position(|day| day.date == date)
            .unwrap()
    };
    let fit_start = row(plan.selection_window.start);
    let inference_start = row(Date::from_civil(2020, 1, 2).unwrap());
    let windows = (days - inference_start).div_ceil(25);
    let features = plan.definition_ids.len(); // conservative full roster, not a selection claim
    let fit_days = inference_start - fit_start;
    // Fixed producer shape: one current source revision per instrument, two
    // fields and no predecessor chain. The 32x metadata envelope below covers
    // native/stable/JSON origins and simultaneously retained summary copies.
    let strings = sum(&[
        coverage.dataset.len(),
        coverage.source.len(),
        coverage.content_fingerprint.len(),
        "close".len(),
        "prev_close".len(),
    ])
    .unwrap();
    let label_wire_bound = sum(&[
        mul(assets, add(4096, mul(strings, 8).unwrap()).unwrap()).unwrap(),
        mul(days, 128).unwrap(),
        16 * 1024,
        mul(
            alfars_core::codec::canonical_json::canonical_json_exact_len(&(
                calendar,
                &coverage.security_code_history,
            ))
            .expect("canonical json len"), // policy: allow-expect
            8,
        )
        .unwrap(),
    ])
    .unwrap();
    let measured = alfars_core::codec::canonical_json::canonical_json_exact_len(&(
        frozen, coverage, required, plan,
    ))
    .expect("canonical json len"); // policy: allow-expect
    let metadata = sum(&[
        mul(add(measured, label_wire_bound).unwrap(), 32).unwrap(),
        mul(mul(windows, features).unwrap(), 4096).unwrap(),
        mul(days, 128).unwrap(),
    ])
    .unwrap();
    let model_bytes = mul(windows, 4 * 1024 * 1024).unwrap();
    // Two capacities cover growth; the actual private producer uses Vec
    // capacities and eight summary bytes per serialized metadata byte.
    let fitted = sum(&[
        mul(
            super::super::fitted::FittedScores::native_allocation_bound(fit_days, assets).unwrap(),
            2,
        )
        .unwrap(),
        128 * 1024,
    ])
    .unwrap();
    let (model, pair) = caller_envelope(days, assets, fitted, metadata, model_bytes);
    serde_json::json!({"bound":model.max(pair),"model":model,"pair":pair,
        "dates":days,"assets":assets,"fit_days":fit_days,"windows":windows,
        "feature_roster_upper_bound":features,"label_wire_bound":label_wire_bound,
        "measured_metadata":measured,"metadata_envelope":metadata,
        "fitted_bound":fitted,"aggregate_model_bytes_limit":model_bytes,
        "qualification":"native owner envelope over actual corrected geometry; no corrected selection or trained model asserted"})
}

#[test]
#[ignore = "requires genuine ranked configuration; diagnostic only, not allocation acceptance"]
fn research_coverage_identity_diagnostic_real() {
    assert!(std::env::var_os("ALFARS_TEST_COVERAGE_TRACE").is_some());
    let mode = std::env::var("ALFARS_TEST_COVERAGE_WINDOW").unwrap();
    assert!(matches!(mode.as_str(), "short" | "full"));
    let config =
        std::path::PathBuf::from(std::env::var_os("ALFARS_TEST_RANKED_CATALOG_CONFIG").unwrap());
    let plan: crate::strat_catalog_source::StratCatalogPlanSummary = serde_json::from_slice(
        &std::fs::read(std::env::var_os("ALFARS_TEST_ALLOCATION_PLAN").unwrap()).unwrap(),
    )
    .unwrap();
    let (store_config, _) = crate::load_factor_warehouse_config(&config)
        .unwrap()
        .unwrap();
    let store = alfars_persistence::FactorWarehouseStore::open(&store_config).unwrap();
    let source = crate::strat_catalog_source::CatalogSource::load(&store, &plan.plan_id).unwrap();
    let mut env = alfars_data::from_config(&config).unwrap();
    let clock = Box::new(SystemClock::new());
    let audit = alfars_audit::AuditEngine::new(
        clock.as_ref(),
        alfars_audit::SignerHandle::new(),
        alfars_core::ids::StorageHandle(0),
    );
    let mut lab = AlfarsLab::new(
        clock,
        alfars_persistence::PersistenceStore::new(
            alfars_core::ids::StorageHandle(0),
            "coverage-identity-diagnostic".into(),
        ),
        audit,
    );
    lab.bind_profile(&env.scope, None);
    lab.set_cutoff(Timestamp::from_civil_utc(2026, 10, 4, 3, 22, 30, 0).unwrap())
        .unwrap();
    let (as_of, visibility) =
        crate::scheduler::research_panel_query(lab.research_ctx().unwrap()).unwrap();
    let window = if mode == "short" {
        DateRange::new(
            Date::from_civil(2011, 1, 4).unwrap(),
            Date::from_civil(2011, 1, 6).unwrap(),
        )
    } else {
        DateRange::new(
            plan.calculation_window.start,
            Date::from_civil(2025, 12, 31).unwrap(),
        )
    }
    .unwrap();
    let mut required = source
        .inputs()
        .coverage()
        .fields
        .iter()
        .map(|(name, field)| (name.clone(), field.unit.clone()))
        .collect::<BTreeMap<_, _>>();
    for (name, unit) in [
        ("open", "CNY"),
        ("close", "CNY"),
        ("prev_close", "CNY"),
        ("vwap", "CNY"),
        ("adj_factor", "1"),
    ] {
        if let Some(old) = required.insert(name.into(), unit.into()) {
            assert_eq!(old, unit);
        }
    }
    // Same logical caller reserve as the failed full-market probe. The full
    // diagnostic hashes coverage only; it never allocates execution planes.
    let grant = 17_716_740_096_u64 - 9 * 1024 * 1024 * 1024 - 16 * 1024 * 1024;
    let coverage = env
        .daily_factor_coverage_as_of(&plan.universe, &required, window, grant, as_of)
        .unwrap();
    assert!(coverage.listing_source.is_some());
    assert!(coverage.symbols.iter().any(|symbol| symbol == "000022.SZ"));
    if mode == "short" {
        use alfars_data::legacy::research::factor_coverage::{
            DailyFactorCoverage, ExecutionFingerprintVersion,
        };
        assert_eq!(
            coverage.execution_fingerprint_version,
            ExecutionFingerprintVersion::HistoricalV5
        );
        // Corrupt only genuine metadata copies; keep the physical source lake
        // and the accepted catalog untouched. Each comparison still scans Data.
        let mut wire = serde_json::to_value(&coverage).unwrap();
        wire.as_object_mut()
            .unwrap()
            .remove("execution_fingerprint_version");
        let downgraded: DailyFactorCoverage = serde_json::from_value(wire).unwrap();
        let assert_contract = |result: Result<(), alfars_data::DataError>, expected: &str| {
            let alfars_data::DataError::Contract { detail } = result.unwrap_err() else {
                panic!("expected coverage contract rejection: {expected}");
            };
            assert_eq!(detail, format!("factor coverage: {expected}"));
        };
        assert_contract(
            env.verify_daily_factor_coverage(&downgraded, &required, window, grant),
            "Data observations or binding identities changed since planning",
        );
        let mut changed = coverage.clone();
        changed
            .listing_source
            .as_mut()
            .unwrap()
            .fingerprint
            .push('x');
        assert_contract(
            env.verify_daily_factor_coverage(&changed, &required, window, grant),
            "listing evidence changed since planning",
        );
        let mut changed_cutoff = coverage.clone();
        let listing = changed_cutoff.listing_source.as_mut().unwrap();
        listing.as_of = Timestamp::from_micros(listing.as_of.micros() + 1);
        assert_contract(
            env.verify_daily_factor_coverage(&changed_cutoff, &required, window, grant),
            "listing evidence changed since planning",
        );
        let mut primary_only = plan.universe.clone();
        primary_only.excludes.clear();
        let primary = env
            .daily_factor_coverage(&primary_only, &required, window, grant)
            .unwrap();
        assert_eq!(
            primary.execution_fingerprint_version,
            ExecutionFingerprintVersion::PrimaryV4
        );
        assert!(
            serde_json::to_value(&primary)
                .unwrap()
                .get("execution_fingerprint_version")
                .is_none()
        );
        env.verify_daily_factor_coverage(&primary, &required, window, grant)
            .unwrap();
        // A real change in requested factor inputs must invalidate V4 too.
        // This narrows the genuine requested field set; it creates no rows.
        let mut changed_required = required.clone();
        assert!(changed_required.remove("close").is_some());
        assert!(!changed_required.is_empty());
        assert_contract(
            env.verify_daily_factor_coverage(&primary, &changed_required, window, grant),
            "Data observations or binding identities changed since planning",
        );
        let mut missing_evidence = primary.clone();
        missing_evidence.execution_fingerprint_version = ExecutionFingerprintVersion::HistoricalV5;
        assert_contract(
            env.verify_daily_factor_coverage(&missing_evidence, &required, window, grant),
            "recorded execution fingerprint version lacks matching evidence",
        );
        let inputs = env
            .materialize_research_execution_inputs_with_histories(
                &coverage,
                &required,
                window,
                as_of,
                &visibility,
                grant,
                &BTreeSet::new(),
                &[&coverage],
            )
            .unwrap();
        assert_eq!(inputs.dates().len(), 3);
        inputs
            .verify_admitted_history(&env, &coverage, grant - inputs.retained_allocation_bytes)
            .unwrap();
    } else {
        let reopened_window = DateRange::new(
            coverage.days.first().unwrap().date,
            coverage.days.last().unwrap().date,
        )
        .unwrap();
        env.verify_daily_factor_coverage(&coverage, &required, reopened_window, grant)
            .unwrap();
    }
    println!(
        "COVERAGE_DIAGNOSTIC mode={mode} days={} symbols={} content={} allocation_acceptance=false",
        coverage.days.len(),
        coverage.symbols.len(),
        coverage.content_fingerprint
    );
}

#[test]
#[ignore = "requires genuine full-history campaign plan/config and retained source lake"]
fn research_replay_market_allocation_real() {
    let cap = 17_716_740_096usize;
    let opt = std::env::var_os("ALFARS_TEST_REPLAY_ALLOCATION_OPT").is_some();
    let config =
        std::path::PathBuf::from(std::env::var_os("ALFARS_TEST_RANKED_CATALOG_CONFIG").unwrap());
    let plan: crate::strat_catalog_source::StratCatalogPlanSummary = serde_json::from_slice(
        &std::fs::read(std::env::var_os("ALFARS_TEST_ALLOCATION_PLAN").unwrap()).unwrap(),
    )
    .unwrap();
    let (store_config, _) = crate::load_factor_warehouse_config(&config)
        .unwrap()
        .unwrap();
    let store = alfars_persistence::FactorWarehouseStore::open(&store_config).unwrap();
    let source = crate::strat_catalog_source::CatalogSource::load(&store, &plan.plan_id).unwrap();
    let frozen = source.inputs();
    let mut env = alfars_data::from_config(&config).unwrap();
    let as_of = Timestamp::from_civil_utc(2026, 10, 4, 3, 22, 30, 0).unwrap();
    let clock = Box::new(SystemClock::new());
    let audit = alfars_audit::AuditEngine::new(
        clock.as_ref(),
        alfars_audit::SignerHandle::new(),
        alfars_core::ids::StorageHandle(0),
    );
    let mut lab = AlfarsLab::new(
        clock,
        alfars_persistence::PersistenceStore::new(
            alfars_core::ids::StorageHandle(0),
            "replay-allocation-real".into(),
        ),
        audit,
    );
    lab.bind_profile(&env.scope, None);
    lab.set_cutoff(as_of).unwrap();
    let context = lab.research_ctx().unwrap();
    market_allocation(&plan, frozen, &mut env, context, cap, opt, None);
}

pub(super) fn verify_native(
    plan: &crate::strat_catalog_source::StratCatalogPlanSummary,
    frozen: crate::strat_catalog_source::CatalogInputs<'_>,
    env: &mut alfars_data::AssembledDataEnv,
    context: alfars_core::time::ResearchCtx,
    cap: usize,
    permit: super::native_replay_real::NativeReplayPermit,
    candidate_count: usize,
) {
    market_allocation(
        plan,
        frozen,
        env,
        context,
        cap,
        true,
        Some((permit, candidate_count)),
    );
}

#[allow(clippy::too_many_arguments)]
fn market_allocation(
    plan: &crate::strat_catalog_source::StratCatalogPlanSummary,
    frozen: crate::strat_catalog_source::CatalogInputs<'_>,
    env: &mut alfars_data::AssembledDataEnv,
    context: alfars_core::time::ResearchCtx,
    cap: usize,
    opt: bool,
    native_profile: Option<(super::native_replay_real::NativeReplayPermit, usize)>,
) {
    let native = native_profile.is_some();
    let cap = cap
        .checked_sub(if native { TERMINAL_SUPPORT_RESERVE } else { 0 })
        .unwrap();
    let (as_of, visibility) = crate::scheduler::research_panel_query(context).unwrap();
    let calculation = DateRange::new(
        plan.calculation_window.start,
        Date::from_civil(2025, 12, 31).unwrap(),
    )
    .unwrap();
    let mut required = frozen
        .coverage()
        .fields
        .iter()
        .map(|(name, field)| (name.clone(), field.unit.clone()))
        .collect::<BTreeMap<_, _>>();
    for (name, unit) in [
        ("open", "CNY"),
        ("close", "CNY"),
        ("prev_close", "CNY"),
        ("vwap", "CNY"),
        ("adj_factor", "1"),
    ] {
        if let Some(old) = required.insert(name.into(), unit.into()) {
            assert_eq!(old, unit);
        }
    }
    // Logical stress reservation, verified below against genuine dimensions
    // and metadata. This does not reconstruct a lost sealed score carrier.
    let mut caller = if native {
        0
    } else {
        9 * 1024 * 1024 * 1024usize
    };
    let benchmark_dates = env
        .bound_calendar()
        .unwrap()
        .semantics()
        .trading_days_in(DateRange::new(plan.selection_window.start, calculation.end).unwrap());
    let dependencies = opt.then(|| {
        env.research_benchmark_dependencies(&visibility, &benchmark_dates, cap - caller)
            .unwrap()
    });
    let dependency_bytes = dependencies
        .as_ref()
        .map_or(0, |owner| owner.retained_allocation_bytes());
    let coverage_grant = cap - caller - 16 * 1024 * 1024 - dependency_bytes;
    let (coverage, membership_lease) = env
        .daily_factor_coverage_with_lease(
            &plan.universe,
            &required,
            calculation,
            coverage_grant as u64,
            as_of,
        )
        .unwrap();
    let catalog = frozen
        .data_dependencies()
        .get("share_exchange_catalog")
        .unwrap()
        .clone();
    let exchange = env
        .share_exchange_snapshot(
            &catalog,
            &crate::scheduler::research_share_exchange_query(context)
                .unwrap()
                .1,
            16 * 1024 * 1024,
        )
        .unwrap();
    frozen.verify_exchange(&exchange).unwrap();
    let replay_dates = coverage
        .days
        .iter()
        .filter(|day| day.date >= plan.selection_window.start)
        .map(|day| day.date)
        .collect::<Vec<_>>();
    let membership_window = DateRange::new(replay_dates[0], calculation.end).unwrap();
    let membership_grant = coverage_grant
        - 2 * alfars_core::codec::canonical_json::canonical_json_exact_len(&(&coverage, &required))
            .expect("canonical json len"); // policy: allow-expect
    let membership_bytes =
        alfars_data::legacy::research::factor_inputs::research_membership_allocation(
            &coverage,
            membership_window,
            membership_grant,
        )
        .expect("membership allocation"); // policy: allow-expect
    assert_eq!(
        alfars_data::legacy::research::factor_inputs::research_membership_allocation(
            &coverage,
            membership_window,
            membership_bytes,
        )
        .unwrap(),
        membership_bytes
    );
    assert!(
        alfars_data::legacy::research::factor_inputs::research_membership_allocation(
            &coverage,
            membership_window,
            membership_bytes - 1,
        )
        .is_err()
    );
    let lake = env.universe_lake_as_of(Some(as_of)).unwrap();
    let lake = if coverage.listing_source.is_some() {
        let lake = lake
            .with_listing_cutoff_under_lease(
                as_of,
                (membership_grant - membership_bytes) / 8,
                &membership_lease,
            )
            .unwrap();
        assert_eq!(lake.listing_source(), coverage.listing_source.as_ref());
        lake
    } else {
        lake
    };
    let participation = lake
        .participation(&plan.universe.base, &plan.universe.excludes, &replay_dates)
        .unwrap();
    drop(lake);
    drop(membership_lease);
    let mut dependency_symbols = participation
        .into_iter()
        .flat_map(|(_, members)| members)
        .collect::<BTreeSet<_>>();
    let predecessor = coverage
        .days
        .iter()
        .rfind(|day| day.date < replay_dates[0])
        .unwrap()
        .date;
    let mut support_writer = native.then(|| {
        let root =
            std::path::PathBuf::from(std::env::var_os("ALFARS_TEST_FITTED_ORACLE_DIR").unwrap());
        serde_json::Serializer::new(SupportWriter {
            writer: std::io::BufWriter::with_capacity(
                64 * 1024,
                std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(root.join("terminal-support.json"))
                    .unwrap(),
            ),
            remaining: 32 * 1024 * 1024,
        })
    });
    let mut support = support_writer
        .as_mut()
        .map(|writer| serde::Serializer::serialize_map(writer, None).unwrap());
    if let Some(report) = support.as_mut() {
        report
            .serialize_entry("schema", "native-terminal-support.v1")
            .unwrap();
        report
            .serialize_entry(
                "compiled_source",
                alfars_core::provenance::source_build_id(),
            )
            .unwrap();
        report.serialize_entry("plan_id", &plan.plan_id).unwrap();
        report
            .serialize_entry("plan_source_identity", &plan.source_identity)
            .unwrap();
        report.serialize_entry("universe", &plan.universe).unwrap();
        report
            .serialize_entry("calculation_window", &calculation)
            .unwrap();
        report
            .serialize_entry("replay_window", &membership_window)
            .unwrap();
        report
            .serialize_entry("price_predecessor", &predecessor)
            .unwrap();
        report.serialize_entry("cutoff_inclusive", &as_of).unwrap();
        report
            .serialize_entry("coverage_source", &coverage.source)
            .unwrap();
        report
            .serialize_entry("coverage_fingerprint", &coverage.content_fingerprint)
            .unwrap();
        report
            .serialize_entry("security_code_history", &coverage.security_code_history)
            .unwrap();
        report
            .serialize_entry("listing_source", &coverage.listing_source)
            .unwrap();
        report
            .serialize_entry("replay_membership_symbols", &dependency_symbols)
            .unwrap();
        report
            .serialize_entry(
                "benchmark_symbols",
                &dependencies.as_ref().map(|owner| owner.symbols()),
            )
            .unwrap();
        report
            .serialize_entry(
                "benchmark_sources",
                &dependencies.as_ref().map(|owner| BenchmarkSources {
                    owner,
                    dates: &benchmark_dates,
                }),
            )
            .unwrap();
        report
            .serialize_entry("share_exchange_snapshot", &exchange)
            .unwrap();
        report
            .serialize_entry("writer_reservation_bytes", &TERMINAL_SUPPORT_RESERVE)
            .unwrap();
        report.serialize_entry("qualification", "Potential support only. Benchmark sources and exchange snapshot retain revisions, not selected events at every decision. Early support completion is not N3 allocation acceptance, actual holdings, notice availability or terminal settlement.").unwrap();
    }
    let mut successors = BTreeSet::new();
    if let Some(owner) = &dependencies {
        dependency_symbols.extend(owner.symbols().iter().cloned());
        successors.extend(owner.symbols().iter().cloned());
    }
    loop {
        let count = dependency_symbols.len();
        for term in exchange.terms() {
            if term.recognition_date() >= predecessor
                && term.recognition_date() <= calculation.end
                && dependency_symbols.contains(&term.predecessor)
            {
                successors.insert(term.successor.clone());
                dependency_symbols.insert(term.successor.clone());
            }
        }
        if dependency_symbols.len() == count {
            break;
        }
    }
    if let Some(report) = support.as_mut() {
        report
            .serialize_entry(
                "replay_and_benchmark_exchange_closure_symbols",
                &dependency_symbols,
            )
            .unwrap();
        report
            .serialize_entry(
                "dated_exchange_closure_terms",
                &ClosureTerms {
                    exchange: &exchange,
                    symbols: &dependency_symbols,
                    start: predecessor,
                    end: calculation.end,
                },
            )
            .unwrap();
        report
            .serialize_entry("calculation_coverage_symbols", &coverage.symbols)
            .unwrap();
    }
    if native {
        dependency_symbols.extend(coverage.symbols.iter().cloned());
    }
    if let Some(mut report) = support {
        report
            .serialize_entry("final_market_dependency_symbols", &dependency_symbols)
            .unwrap();
        report
            .serialize_entry("support_export_completed", &true)
            .unwrap();
        report.end().unwrap();
    }
    if let Some(writer) = support_writer {
        let mut writer = writer.into_inner();
        writer.flush().unwrap();
        writer.writer.get_ref().sync_all().unwrap();
    }
    let metadata = alfars_core::codec::canonical_json::canonical_json_exact_len(&(
        &coverage,
        &required,
        &dependency_symbols,
        &successors,
    ))
    .unwrap()
        * 2
        + 16 * 1024 * 1024
        + dependency_bytes;
    if let Some((permit, features)) = native_profile {
        let row = |date| {
            coverage
                .days
                .iter()
                .position(|day| day.date == date)
                .unwrap()
        };
        let fit_start = row(plan.selection_window.start);
        let inference_start = row(Date::from_civil(2020, 1, 2).unwrap());
        let windows = (coverage.days.len() - inference_start).div_ceil(25);
        let profile = super::super::ResearchProjection::Native(permit);
        let model = profile.model(
            super::super::library::ResearchAllocation::new(
                &coverage,
                fit_start,
                inference_start,
                25,
                features,
                32,
                mul(windows, 4 * 1024 * 1024).unwrap(),
            )
            .unwrap(),
        );
        let pair_metadata = add(
            mul(
                alfars_core::codec::canonical_json::canonical_json_exact_len(&(
                    plan, frozen, &coverage, &required,
                ))
                .expect("canonical json len"), // policy: allow-expect
                2,
            )
            .unwrap(),
            64 * 1024 * 1024,
        )
        .unwrap();
        let pair = profile.pair(
            super::super::library::BenchmarkAllocation::new(
                &coverage,
                inference_start - fit_start,
                windows,
                features,
                pair_metadata,
            )
            .unwrap(),
        );
        let workers = super::super::parallel::Workers::for_test(1);
        let candidates = frozen.specifications();
        let model_feature = super::super::library::preflight_library_features(
            candidates.iter(),
            &coverage,
            required.len(),
            model.preparation_retained as u64,
            workers,
            cap as u64,
        )
        .unwrap();
        let pair_feature = super::super::library::preflight_library_features(
            candidates.iter(),
            &coverage,
            required.len(),
            pair.preparation_retained as u64,
            workers,
            cap as u64,
        )
        .unwrap();
        let path =
            std::path::PathBuf::from(std::env::var_os("ALFARS_TEST_FITTED_ORACLE_DIR").unwrap());
        serde_json::to_writer_pretty(std::fs::File::create(path.join("native-stage-admission.json")).unwrap(),
            &serde_json::json!({"model":model,"pair":pair,"model_feature":model_feature,
                "pair_feature":pair_feature,"cap":cap,"candidate_upper_bound":features,
                "selected_training_admission":"pending_genuine_selection",
                "full_roster_training_executed":false,
                "full_roster_training_bound_fits":model.training <= cap,
                "qualification":"complete distinct-expression roster upper bound; this probe admits replay/source owners and does not execute or admit model training"})).unwrap();
        // This market probe does not fit the complete catalog. Preserve its
        // conservative nontraining bounds; the real selected producer must pass
        // the unchanged all-phase admission before any fitting is possible.
        for (phase, bytes) in [
            ("labels", model.labels),
            ("prediction", model.prediction),
            ("projection", model.projection),
        ] {
            assert!(
                bytes <= cap,
                "native full-roster {phase} bound {bytes} exceeds {cap}"
            );
        }
        pair.admit(cap).unwrap();
    }
    let native_caller = native.then(|| {
        native_caller_bound(
            plan,
            frozen,
            &coverage,
            &required,
            dependency_symbols.len(),
            env.bound_calendar().unwrap().lineage(),
        )
    });
    if let Some(proof) = &native_caller {
        caller = proof["bound"].as_u64().unwrap() as usize;
        assert!(
            caller.checked_add(metadata).is_some_and(|n| n < cap),
            "{proof}"
        );
    }
    let preparation_grant = cap - caller - metadata;
    let proof = serde_json::json!({"cap":cap,"caller":caller,"metadata":metadata,
        "preparation_grant":preparation_grant,"native_caller":&native_caller,
        "phase":"before_input_materialization","source_facts_accepted":false});
    eprintln!("REPLAY_ACQUISITION_ADMISSION {proof}");
    if native {
        let path =
            std::path::PathBuf::from(std::env::var_os("ALFARS_TEST_FITTED_ORACLE_DIR").unwrap());
        serde_json::to_writer_pretty(
            std::fs::File::create(path.join("native-input-admission.json")).unwrap(),
            &proof,
        )
        .unwrap();
    }
    drop(proof);
    let inputs = env
        .materialize_research_execution_inputs_with_histories(
            &coverage,
            &required,
            calculation,
            as_of,
            &visibility,
            preparation_grant as u64,
            &successors,
            &[&coverage, frozen.coverage()],
        )
        .unwrap();
    let input_bytes = inputs.retained_allocation_bytes as usize;
    let history_grant = preparation_grant - input_bytes;
    inputs
        .verify_admitted_history(&env, &coverage, history_grant as u64)
        .unwrap();
    inputs
        .verify_admitted_history(&env, frozen.coverage(), history_grant as u64)
        .unwrap();
    // Measure the complete authentic label lineage, including full date and
    // instrument axes. No factor or score is fabricated for this metadata check.
    let label_fields = [FieldName::new("close"), FieldName::new("prev_close")];
    let label_native = if native {
        inputs
            .research_execution_version(
                env,
                &label_fields,
                calculation,
                inputs.instruments(),
                history_grant,
            )
            .unwrap()
    } else {
        inputs
            .research_execution_panel(
                env,
                &label_fields,
                PanelPriceBasis::Raw,
                calculation,
                inputs.instruments(),
                history_grant as u64,
            )
            .unwrap()
            .version()
            .clone()
    };
    let label_version = StablePanelVersion::from_runtime(
        &label_native,
        inputs.dates(),
        inputs.instruments(),
        &env.registry,
        "1d",
        Some(inputs.mask_fingerprint.clone()),
        Some("factor-label-raw-close-prev-close.v2".into()),
    )
    .unwrap();
    let caller_proof =
        match native_caller {
            Some(mut proof) => {
                let measured =
                    alfars_core::codec::canonical_json::canonical_json_exact_len(&label_version)
                        .expect("canonical json len"); // policy: allow-expect
                assert!(measured <= proof["label_wire_bound"].as_u64().unwrap() as usize);
                assert!(label_version.inputs.iter().all(
                    |input| input.source.predecessors.is_empty()
                        && input.source.current.source_schema_major == 1
                        && input.source.current.source_schema_minor == 0
                        && input.source.current.content_fingerprint == coverage.content_fingerprint
                        && input.fields == ["close", "prev_close"]
                ));
                assert_eq!(label_version.dates, inputs.dates());
                assert_eq!(
                    label_version.security_code_history,
                    coverage.security_code_history
                );
                assert!(inputs.instruments().len() <= proof["assets"].as_u64().unwrap() as usize);
                proof["measured_label_wire"] = measured.into();
                proof["label_lineage"] = label_version.fingerprint.clone().into();
                proof
            }
            None => caller_bound(
                plan,
                frozen,
                &coverage,
                &required,
                &label_version,
                inputs.dates(),
                inputs.instruments().len(),
            ),
        };
    assert!(
        caller_proof["bound"].as_u64().unwrap() <= caller as u64,
        "{caller_proof}"
    );
    drop(label_version);
    drop(label_native);
    let members = inputs.participation.iter().map(BTreeSet::len).sum();
    let input_allocation = daily_factor_input_allocation(
        inputs.dates().len(),
        inputs.instruments().len(),
        required.len(),
        members,
        preparation_grant as u64,
    )
    .unwrap();
    let context_allocation = env
        .code_history_budget(&coverage.source, 5, preparation_grant as u64)
        .unwrap();
    assert_eq!(
        input_allocation.checked_add(context_allocation).unwrap(),
        inputs.retained_allocation_bytes
    );
    assert_eq!(
        daily_factor_input_allocation(
            inputs.dates().len(),
            inputs.instruments().len(),
            required.len(),
            members,
            input_allocation
        )
        .unwrap(),
        input_allocation
    );
    let pure_short = input_allocation.checked_sub(1).unwrap();
    assert!(matches!(
        daily_factor_input_allocation(
            inputs.dates().len(),
            inputs.instruments().len(),
            required.len(),
            members,
            pure_short
        ),
        Err(alfars_data::DataError::ResourceLimit { .. })
    ));
    assert!(
        daily_factor_input_allocation(
            usize::MAX,
            inputs.instruments().len(),
            required.len(),
            members,
            u64::MAX
        )
        .is_err()
    );
    eprintln!(
        "INPUT_RETAINED_WITNESS dates={} instruments={} fields={} members={} pure={} code_history={} retained={} pure_short={}",
        inputs.dates().len(),
        inputs.instruments().len(),
        required.len(),
        members,
        input_allocation,
        context_allocation,
        inputs.retained_allocation_bytes,
        pure_short
    );
    let fit_start = inputs
        .dates()
        .iter()
        .position(|d| d.date() == plan.selection_window.start)
        .expect("actual full-campaign fit start must be on the input date axis");
    let first = fit_start
        .checked_sub(1)
        .expect("allocation replay requires the genuine fit predecessor");
    let dates = inputs.dates()[first..].to_vec();
    let instruments = inputs.participation[first..]
        .iter()
        .flatten()
        .copied()
        .collect::<BTreeSet<_>>();
    let mut instruments = instruments.into_iter().collect::<Vec<_>>();
    for symbol in &successors {
        let id = env
            .symbol_ids
            .iter()
            .find(|(_, value)| *value == symbol)
            .unwrap()
            .0;
        instruments.push(InstrumentId::new(*id));
    }
    instruments.sort();
    instruments.dedup();
    let n = dates.len();
    let m = instruments.len();
    let cells = n * m;
    let window = DateRange::new(dates[0].date(), dates[n - 1].date()).unwrap();
    let price_window = if opt {
        inputs
            .research_available_close_seed_window(window, &instruments)
            .unwrap()
    } else {
        window
    };
    let price_first = inputs
        .dates()
        .iter()
        .position(|day| day.date() == price_window.start)
        .unwrap();
    let state_first = if opt {
        // This witness is scoped to the campaign driver: it asserts fit equals
        // plan.selection_window and passes that same fit to both the model and
        // factor-benchmark producers. Both expose dates[fit_start..inference].
        // The general benchmark API permits earlier fit starts; this is not a
        // claim about that API or a recovered sealed fitted-score span.
        if native {
            assert_eq!(
                plan.selection_window,
                DateRange::new(
                    Date::from_civil(2010, 1, 4).unwrap(),
                    Date::from_civil(2019, 12, 31).unwrap(),
                )
                .unwrap(),
                "native allocation witness is scoped to the campaign fit window"
            );
        }
        let replay_first = first.checked_add(1).unwrap();
        assert_eq!(
            inputs.dates()[fit_start].date(),
            plan.selection_window.start
        );
        assert_eq!(replay_first, fit_start);
        opt_state_dependency_start(
            inputs.dates(),
            fit_start,
            replay_first,
            inputs.dates().len(),
        )
        .expect("full-campaign score/replay state dependencies")
    } else {
        price_first.min(first)
    };
    let state_dates = inputs.dates()[state_first..].to_vec();
    let state_window = DateRange::new(state_dates[0].date(), window.end).unwrap();
    let state_cells = state_dates.len() * m;
    // Same typed output owners as the raw/Opt production preparation.
    let work = cells * if opt { 0 } else { 16 }
        + state_cells
            * (std::mem::size_of::<TradableState>() + std::mem::size_of::<ParticipationState>())
        + if opt { cells + m } else { 0 }
        + n * 4096
        + m * 2048
        + 16 * 1024 * 1024;
    let mut budget = ReplayAllocation::new(cap, caller + metadata + input_bytes + work).unwrap();
    let mut panel = |field, basis, panel_window, methodology: &str| {
        let value = inputs
            .research_execution_panel(
                &env,
                &[FieldName::new(field)],
                basis,
                panel_window,
                &instruments,
                budget.grant(methodology) as u64,
            )
            .unwrap();
        let version = StablePanelVersion::from_runtime(
            value.version(),
            value.dates(),
            value.instruments(),
            &env.registry,
            "1d",
            None,
            Some(methodology.into()),
        )
        .unwrap();
        let output = VersionedPanelInput {
            core: value.core,
            version,
        };
        budget.retain(panel_bytes(&output).unwrap()).unwrap();
        output
    };
    let adjusted = PanelPriceBasis::BackwardAdjusted {
        anchor: AdjustmentAnchor::FirstValid,
    };
    let legacy_prices = if !opt {
        let close = panel(
            "close",
            adjusted,
            price_window,
            "canonical-adjusted-close.v1",
        );
        let execution = panel("vwap", adjusted, price_window, "canonical-daily-vwap.v1");
        let raw_close = panel(
            "close",
            PanelPriceBasis::Raw,
            price_window,
            "raw-share-scale-close.v1",
        );
        let raw_execution = panel(
            "vwap",
            PanelPriceBasis::Raw,
            price_window,
            "raw-share-scale-vwap.v1",
        );
        Some((close, execution, raw_close, raw_execution))
    } else {
        None
    };
    let raw_open = panel(
        "open",
        PanelPriceBasis::Raw,
        state_window,
        "raw-state-open.v1",
    );
    let benchmark = inputs
        .research_index_close(
            &env,
            &coverage.source,
            &dates,
            budget.grant("benchmark") as u64,
        )
        .unwrap();
    let participation = inputs.participation[state_first..]
        .iter()
        .flat_map(|members| {
            instruments.iter().map(move |id| {
                if members.contains(id) {
                    ParticipationState::InUniverse
                } else {
                    ParticipationState::OutsideParticipation
                }
            })
        })
        .collect::<Vec<_>>();
    let state = env
        .daily_tradable_state_under_lease(
            &raw_open,
            &participation,
            StateBenchmark::Open,
            budget.grant("tradable_state") as u64,
            inputs.read_lease(),
        )
        .unwrap();
    assert_eq!(state.cells.len(), state_cells);
    let suspended = state
        .cells
        .iter()
        .filter(|v| v.market == Some(MarketTradableState::Suspended))
        .count();
    let state_source = state.payload_fingerprint.clone();
    drop(state);
    budget
        .release(
            panel_bytes(&raw_open).unwrap()
                + participation.len() * std::mem::size_of::<ParticipationState>(),
        )
        .unwrap();
    drop(raw_open);
    drop(participation);
    let (demand, legacy) = if opt {
        let (prices, allocation) =
            prepare_execution_prices(inputs, env, window, &instruments, &mut budget).unwrap();
        assert_eq!(prices.dates(), dates);
        assert_eq!(prices.instruments(), instruments);
        (Some((prices, allocation)), None)
    } else {
        let (close, execution, raw_close, raw_execution) = legacy_prices.unwrap();
        let lease = inputs.into_read_lease();
        budget.release(input_bytes).unwrap();
        let scales = env
            .daily_share_scale(
                &raw_close,
                &raw_execution,
                &close,
                &execution,
                budget.grant("share_scales"),
            )
            .unwrap();
        let scale_source = scales.fingerprint().to_owned();
        let symbols = scales.symbols().to_vec();
        assert_eq!(scales.dates(), close.core.dates());
        budget
            .release(panel_bytes(&raw_close).unwrap() + panel_bytes(&raw_execution).unwrap())
            .unwrap();
        drop(scales);
        drop(raw_close);
        drop(raw_execution);
        drop(lease);
        (None, Some((close, execution, symbols, scale_source)))
    };
    let symbols = if let Some((prices, _)) = &demand {
        prices.symbols()
    } else {
        legacy.as_ref().unwrap().2.as_slice()
    };
    if native {
        // The Opt superset already has the raw market axes. Add raw weights
        // and suspension diagnostics for this separate phase, without
        // allocating invented scores or holdings.
        let raw_extra = sum(&[
            mul(cells, 8).unwrap(),
            mul(suspended, 4 * size_of::<serde_json::Value>()).unwrap(),
        ])
        .unwrap();
        let kernel = alfars_executor::legacy::serial_matrix::share_exchange_allocation_required(
            &ShareExchangeKernelInputs {
                dates: &dates,
                symbols: &symbols,
                source: &exchange,
                share_scales: &[],
                allocation_budget_bytes: budget.grant("raw kernel") as u64,
            },
            n,
            m,
        )
        .unwrap();
        let transient = add(raw_extra, kernel).unwrap();
        budget.observe(transient).unwrap();
        let exact = add(budget.held(), transient).unwrap();
        ReplayAllocation::new(exact, budget.held())
            .unwrap()
            .observe(transient)
            .unwrap();
        assert!(
            ReplayAllocation::new(exact - 1, budget.held())
                .unwrap()
                .observe(transient)
                .is_err()
        );
        let path =
            std::path::PathBuf::from(std::env::var_os("ALFARS_TEST_FITTED_ORACLE_DIR").unwrap());
        serde_json::to_writer_pretty(std::fs::File::create(path.join("native-raw-allocation.json")).unwrap(),
            &serde_json::json!({"cap":cap,"caller_proof":caller_proof,"raw_extra":raw_extra,
                "kernel":kernel,"exact":exact,"one_byte_short_rejected":true,
                "qualification":"actual corrected Opt-superset geometry; allocation only, no strategy NAV"})).unwrap();
    }
    if let Some((prices, price_allocation)) = &demand {
        super::opt_allocation_real::verify(
            env,
            &visibility,
            &plan.universe,
            prices,
            &exchange,
            cap,
            budget.held(),
            serde_json::json!({"caller_proof":caller_proof,"caller_reservation":caller,
                "dependency_bytes":dependency_bytes,"dependency_symbols":dependencies.as_ref().unwrap().symbols(),
                "input_bytes":input_bytes,"history_grant":history_grant,"metadata":metadata,
                "calculation_dates":coverage.days.len(),"calculation_assets":coverage.symbols.len(),
                "execution_dates":n,"execution_assets":m,"parent_dates":prices.parent_version().dates.len(),
                "output_start":prices.output_start(),"output_dates":prices.dates().len(),
                "state_dates":state_dates.len(),"state_seed_window":price_window,"state_window":state_window,
                "state_source":state_source,"execution_price_allocation":price_allocation,
                "price_owner":prices.fingerprint(),"benchmark":benchmark,
                "retained_before_opt":budget.held(),"market_reserved_peak":budget.peak()}),
        );
        return;
    }
    let (close, execution, symbols, scale_source) = legacy.expect("raw replay owners");
    budget
        .retain(suspended * 4 * std::mem::size_of::<serde_json::Value>())
        .unwrap();
    // This accessor uses only genuine geometry/source metadata. No fabricated
    // numerical scales or scores are sent to an execution kernel.
    let kernel_bytes = alfars_executor::legacy::serial_matrix::share_exchange_allocation_required(
        &ShareExchangeKernelInputs {
            dates: &dates,
            symbols: &symbols,
            source: &exchange,
            share_scales: &[],
            allocation_budget_bytes: budget.grant("raw_kernel") as u64,
        },
        n,
        m,
    )
    .unwrap();
    budget.observe(kernel_bytes).unwrap();
    let exact = budget.held() + kernel_bytes;
    let mut boundary = ReplayAllocation::new(exact, budget.held()).unwrap();
    boundary.observe(kernel_bytes).unwrap();
    assert!(
        ReplayAllocation::new(exact - 1, budget.held())
            .unwrap()
            .observe(kernel_bytes)
            .is_err()
    );
    assert!(add(usize::MAX, 1).is_err());
    assert!(mul(usize::MAX, 2).is_err());
    let report = serde_json::json!({ "caller_reservation": caller, "cap": cap,
        "calculation_dates": coverage.days.len(), "calculation_assets": coverage.symbols.len(),
        "execution_dates": n, "execution_assets": m, "input_bytes": input_bytes,
        "metadata": metadata, "history_grant": history_grant, "kernel_bytes": kernel_bytes,
        "membership_bytes": membership_bytes, "caller_proof": caller_proof,
        "retained_peak": budget.peak(), "state_source": state_source, "scale_source": scale_source,
        "benchmark": benchmark, "qualification": "genuine market preparation and geometry; no strategy NAV" });
    let output =
        std::path::PathBuf::from(std::env::var_os("ALFARS_TEST_FITTED_ORACLE_DIR").unwrap());
    serde_json::to_writer_pretty(
        std::fs::File::create(output.join("replay-market-allocation.json")).unwrap(),
        &report,
    )
    .unwrap();
    println!(
        "REPLAY_MARKET_ALLOCATION_REAL dates={n} assets={m} caller={caller} retained_peak={} cap={cap}",
        budget.peak()
    );
    // These genuine raw-route panels remain owned throughout its allocation
    // witness; they are not replaced by the Opt-only demand carrier.
    drop((close, execution));
}
