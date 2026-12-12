// ---------------------------------------------------------------------------
// Lane S1 tests (prefix `lane1_`; data core step 1: registry/archive/field).
// ---------------------------------------------------------------------------

use super::*;
use alfars_core::time::{
    CalendarSemantics, CalendarSet, Date, DateRange, Duration, Frequency, Timestamp, TradingDate,
    VisibilityCtx,
};
use std::sync::Arc;

/// Read stock-table metadata only, before any prospective intraday Data scope.
#[test]
#[ignore = "bounded configured-provider metadata preflight; run explicitly once"]
fn expr_reference_intraday_source_catalog_preflight() {
    use std::collections::BTreeMap;
    use std::fs::OpenOptions;
    use std::io::Write;

    let source =
        sources::ClickHouseBatchSource::new(SourceId(196), "stock_1d").unwrap_or_else(|_| {
            panic!("catalog preflight stage=configuration status=error; details suppressed")
        });
    let rows = source.reference_stock_catalog().unwrap_or_else(|category| {
        panic!(
            "catalog preflight stage=request status=error category={category}; details suppressed"
        )
    });
    assert!(
        rows.len() <= 128,
        "catalog preflight exceeded its declared bound"
    );
    let mut tables = BTreeMap::<String, BTreeMap<String, String>>::new();
    for (table, name, field_type) in &rows {
        assert!(
            table.starts_with("stock_"),
            "catalog returned an out-of-scope table"
        );
        assert!(
            tables
                .entry(table.clone())
                .or_default()
                .insert(name.clone(), field_type.clone())
                .is_none(),
            "catalog returned a duplicate column key"
        );
    }
    let output = serde_json::json!({
        "schema": "expr-reference-provider-catalog-v1",
        "source": "configured ClickHouse via Data-owned source",
        "scope": "stock_-prefixed tables and declared date/time/symbol/OHLCV column names only",
        "metadata_rows": rows.len(),
        "row_limit": 128,
        "limit_reached": rows.len() == 128,
        "tables": tables,
        "observation_rows_read": 0,
        "source_admission": false,
        "profile": "expr-reference-intraday-catalog-preflight",
    });
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target/expr-reference-intraday-catalog-20260917.json");
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .expect("catalog evidence path must be new and writable");
    serde_json::to_writer_pretty(&mut file, &output).expect("catalog serialization");
    file.write_all(b"\n").expect("catalog newline");
    println!(
        "catalog_metadata rows={} tables={} limit_reached={} observations=0 evidence={}",
        rows.len(),
        tables.len(),
        rows.len() == 128,
        path.display()
    );
}

/// One concurred presence-only read of the existing stock_1d provider.
/// This measures stored support; it does not admit a carrier or factor.
#[test]
#[ignore = "bounded existing ClickHouse presence preflight; run explicitly once"]
fn expr_reference_clickhouse_longer_presence() {
    use super::canonical::{CanonicalFieldCatalog, derive_canonical_fields};
    use super::config::{SourceDecl, SourceKind, assemble_schema_map, derive_dataset_contract};
    use super::sources::ClickHouseBatchSource;
    use std::collections::{BTreeMap, BTreeSet, HashMap};

    fn at_stage<T, E>(result: Result<T, E>, stage: &str) -> T {
        match result {
            Ok(value) => value,
            Err(_) => panic!("presence preflight stage={stage} status=error; details suppressed"),
        }
    }

    const SYMBOLS: [&str; 6] = [
        "600731.SH",
        "600000.SH",
        "000002.SZ",
        "600006.SH",
        "000001.SZ",
        "000005.SZ",
    ];
    const FIELDS: [&str; 7] = ["open", "high", "low", "close", "volume", "amount", "vwap"];
    let start = Date::from_civil(2000, 1, 4).expect("fixed start");
    let end = Date::from_civil(2024, 6, 14).expect("fixed end");
    let window = DateRange::new(start, end).expect("fixed window");
    // Resolve the same testkit root configuration, with errors sanitized
    // before its expect/require-root diagnostics can disclose config text.
    let calendar_root = match std::env::var_os("ALFARS_TEST_TUSHARE_ROOT") {
        Some(root) => std::path::PathBuf::from(root),
        None => at_stage(tushare::default_save_dir(), "calendar_config"),
    };
    assert!(
        calendar_root.is_dir(),
        "presence preflight stage=calendar_root status=missing"
    );
    let (dates, _, _) = at_stage(
        tushare::source::real_calendar_snapshot(calendar_root, window),
        "calendar_read",
    );
    assert!(
        dates.len() == 5_923
            && dates.first() == Some(&start)
            && dates.last() == Some(&end)
            && dates.windows(2).all(|pair| pair[0] < pair[1]),
        "presence preflight stage=calendar_validation status=drift"
    );
    let calendar: BTreeSet<Date> = dates.iter().copied().collect();
    let declaration = SourceDecl {
        name: "clickhouse_presence".to_string(),
        kind: SourceKind::ClickHouse,
        transport: Capability::BatchPull,
        params: HashMap::new(),
        rename: [
            ("date", "trade_date"),
            ("code", "symbol"),
            ("vol", "volume"),
        ]
        .into_iter()
        .map(|(a, b)| (a.to_string(), b.to_string()))
        .collect(),
        derive: vec!["vwap".to_string()],
    };
    let contract = at_stage(
        derive_dataset_contract(
            &CanonicalFieldCatalog::seed(),
            "1d",
            declaration.rename.values().map(String::as_str),
            declaration.derive.iter().map(String::as_str),
            FIELDS.into_iter(),
        ),
        "contract",
    );
    let schema_map = assemble_schema_map(&declaration, &[&contract]);
    let mut source = at_stage(
        ClickHouseBatchSource::new(SourceId(95), "stock_1d"),
        "clickhouse_config",
    )
    .with_symbols(SYMBOLS.map(str::to_string).to_vec())
    .with_schema_map(schema_map.clone());
    let raw = match source.pull_batch(&DatasetHandle(95), Some(window), None) {
        Ok(value) => value,
        Err(error) => {
            let category = match error {
                DataError::Transport { .. } => "Transport",
                DataError::UnknownReference { .. } => "UnknownReference",
                DataError::UnsupportedFrequency { .. } => "UnsupportedFrequency",
                DataError::UnsupportedCapability { .. } => "UnsupportedCapability",
                DataError::UnsupportedLayout { .. } => "UnsupportedLayout",
                DataError::Storage { .. } => "Storage",
                DataError::PriceUnavailable { .. } => "PriceUnavailable",
                DataError::VisibilityBreach { .. } => "VisibilityBreach",
                DataError::PriceVersionMismatch { .. } => "PriceVersionMismatch",
                DataError::Unmaterialized { .. } => "Unmaterialized",
                DataError::StaleComposite { .. } => "StaleComposite",
                DataError::SnapshotUnavailable { .. } => "SnapshotUnavailable",
                DataError::VersionNotVisible { .. } => "VersionNotVisible",
                DataError::ResourceLimit { .. } => "ResourceLimit",
                DataError::Contract { .. } => "Contract",
                DataError::Internal { .. } => "Internal",
            };
            panic!(
                "presence preflight stage=clickhouse_read status=error category={category}; details suppressed"
            );
        }
    };
    let mapped = at_stage(
        archive::apply_schema_map(raw, &contract, &schema_map),
        "schema_map",
    );
    let derived = at_stage(
        derive_canonical_fields(mapped, &[FieldName::new("vwap")]),
        "canonical_vwap",
    );
    let RawRows::Typed(rows) = derived.rows else {
        panic!("presence preflight stage=row_shape status=not_typed");
    };
    let returned_rows = rows.len();
    let mut keyed = BTreeMap::new();
    let mut duplicate_keys = BTreeSet::new();
    let (mut duplicate_rows, mut invalid_keys) = (0usize, 0usize);
    for row in rows {
        let field = |name: &str| {
            row.values
                .iter()
                .find(|(key, _)| key.as_str() == name)
                .map(|(_, v)| v)
        };
        let (Some(TypedValue::Day(date)), Some(TypedValue::Text(symbol))) =
            (field("trade_date"), field("symbol"))
        else {
            invalid_keys += 1;
            continue;
        };
        if !SYMBOLS.contains(&symbol.as_str()) || !calendar.contains(date) {
            invalid_keys += 1;
            continue;
        }
        let values = FIELDS.map(|name| match field(name) {
            Some(TypedValue::Number(value)) => Some(*value),
            Some(TypedValue::Integer(value)) => Some(*value as f64),
            None => None,
            Some(_) => panic!("presence preflight stage=numeric_shape status=wrong_type"),
        });
        let key = (symbol.clone(), *date);
        match keyed.entry(key) {
            std::collections::btree_map::Entry::Occupied(entry) => {
                duplicate_rows += 1;
                duplicate_keys.insert(entry.key().clone());
            }
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(values);
            }
        }
    }
    println!(
        "stored_finite_support start=2000-01-04 end=2024-06-14 calendar_rows={} symbols={} returned_rows={} distinct_keys={} duplicate_rows={} duplicate_keys={} invalid_keys={} vwap=canonical_amount_over_positive_volume",
        dates.len(),
        SYMBOLS.len(),
        returned_rows,
        keyed.len(),
        duplicate_rows,
        duplicate_keys.len(),
        invalid_keys
    );
    assert!(
        duplicate_rows == 0 && invalid_keys == 0,
        "presence preflight stage=key_validation status=ambiguous_or_invalid"
    );
    assert!(
        returned_rows > 0,
        "presence preflight stage=clickhouse_read status=empty"
    );
    for symbol in SYMBOLS {
        let mut joint_present = 0;
        let mut joint_run = 0;
        let mut joint_max = 0;
        for (index, name) in FIELDS.into_iter().enumerate() {
            let (mut present, mut absent, mut nonfinite, mut zero, mut run, mut longest) =
                (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
            for date in &dates {
                let value = keyed
                    .get(&(symbol.to_string(), *date))
                    .and_then(|values| values[index]);
                match value {
                    Some(value) if value.is_finite() => {
                        present += 1;
                        zero += usize::from(value == 0.0);
                        run += 1;
                        longest = longest.max(run);
                    }
                    Some(_) => {
                        nonfinite += 1;
                        run = 0;
                    }
                    None => {
                        absent += 1;
                        run = 0;
                    }
                }
            }
            println!(
                "{symbol} {name}: stored_finite={present} absent={absent} nonfinite={nonfinite} zero={zero} max_complete_run={longest}"
            );
        }
        for date in &dates {
            let complete = keyed
                .get(&(symbol.to_string(), *date))
                .is_some_and(|values| values.iter().all(|value| value.is_some_and(f64::is_finite)));
            if complete {
                joint_present += 1;
                joint_run += 1;
                joint_max = joint_max.max(joint_run);
            } else {
                joint_run = 0;
            }
        }
        println!(
            "{symbol} all7: stored_finite={joint_present} unavailable={} max_complete_run={joint_max} candidate_4800={}",
            dates.len() - joint_present,
            joint_max >= 4_800
        );
    }
}

/// Metadata fixes this thirteen-member query before any historical price read.
#[test]
#[ignore = "explicit one-shot trend13 support-only preflight"]
fn expr_reference_trend13_support_preflight() {
    use super::storage::sources::tushare::universe::{UniverseError, UniverseLake};
    use alfars_core::time::{ResearchCtx, ResearchCutoff};
    use std::collections::BTreeSet;
    use std::io::Write;

    fn data_stage<T>(result: Result<T, DataError>, stage: &str) -> T {
        match result {
            Ok(value) => value,
            Err(error) => {
                let category = match error {
                    DataError::Transport { .. } => "transport",
                    DataError::UnknownReference { .. } => "unknown_reference",
                    DataError::UnsupportedFrequency { .. } => "unsupported_frequency",
                    DataError::UnsupportedCapability { .. } => "unsupported_capability",
                    DataError::UnsupportedLayout { .. } => "unsupported_layout",
                    DataError::Storage { .. } => "storage",
                    DataError::PriceUnavailable { .. } => "price_unavailable",
                    DataError::VisibilityBreach { .. } => "visibility",
                    DataError::PriceVersionMismatch { .. } => "price_version",
                    DataError::Unmaterialized { .. } => "unmaterialized",
                    DataError::StaleComposite { .. } => "stale_composite",
                    DataError::SnapshotUnavailable { .. } => "snapshot_unavailable",
                    DataError::VersionNotVisible { .. } => "version_visibility",
                    DataError::ResourceLimit { .. } => "resource_limit",
                    DataError::Contract { .. } => "contract",
                    DataError::Internal { .. } => "internal",
                };
                panic!("trend13 stage={stage} category={category}; details suppressed");
            }
        }
    }

    const ROWS: usize = 3_508;
    const WIDTH: usize = 13;
    const SUPPORT: usize = 1_240;
    let anchor = "trend13 support preflight";
    let start = Date::from_civil(2010, 1, 4).expect("fixed start");
    let end = Date::from_civil(2024, 6, 14).expect("fixed end and roster date");
    let root = match std::env::var_os("ALFARS_TEST_TUSHARE_ROOT") {
        Some(root) => std::path::PathBuf::from(root),
        None => match tushare::default_save_dir() {
            Ok(save_dir) => save_dir,
            Err(_) => panic!("trend13 stage=config category=config; details suppressed"),
        },
    };
    let lake = UniverseLake::from_root(root);
    let symbols = match lake.members("cap_top(13)", &["listed_lt:15y".to_string()], end) {
        Ok(symbols) => symbols,
        Err(error) => {
            let category = match error {
                UniverseError::Vocabulary { .. } => "vocabulary",
                UniverseError::IngredientMissing { .. } => "ingredient_missing",
                UniverseError::Coverage { .. } => "coverage",
                UniverseError::NotTradingDay { .. } => "not_trading_day",
            };
            panic!("trend13 stage=roster category={category}; details suppressed");
        }
    };
    println!(
        "trend13 fixed_roster date=2024-06-14 base=cap_top(13) excludes=listed_lt:15y symbols={}",
        symbols.join(",")
    );
    std::io::stdout().flush().expect("roster log flush");
    assert!(
        symbols.len() == WIDTH
            && symbols.iter().collect::<BTreeSet<_>>().len() == WIDTH
            && symbols.windows(2).all(|pair| pair[0] < pair[1]),
        "trend13 stage=roster_validation category=width_or_order"
    );
    let borrowed: Vec<&str> = symbols.iter().map(String::as_str).collect();
    // The legacy fixture reports detailed errors through panic. Suppress
    // that hook only during this one fixture call, restoring it before any
    // result is handled; no panic payload or raw configuration is printed.
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let fixture = std::panic::catch_unwind(|| {
        testkit::tushare_daily_ohlc_symbols_window(anchor, start, end, &borrowed)
    });
    std::panic::set_hook(hook);
    let mut fixture = fixture.unwrap_or_else(|_| {
        panic!("trend13 stage=fixture category=fixture_panic; details suppressed")
    });
    assert!(
        fixture.symbols == symbols,
        "trend13 stage=fixture_axis category=roster_drift"
    );
    let master = Master::new(&fixture.env.archive, &fixture.env.registry);
    let pool = fixture.env.pool(&master);
    data_stage(
        fixture.env.feed.sync(
            &pool,
            &fixture.source,
            &fixture.table.1,
            SyncMode::FullBaseline,
            Some(fixture.window),
        ),
        "price_sync",
    );
    let fields = [FieldName::new("close"), FieldName::new("open")];
    let inputs = symbols
        .iter()
        .map(|symbol| {
            PanelInput::new(
                fixture.table.1,
                sources::stable_instrument_id(symbol),
                fields.to_vec(),
            )
        })
        .collect();
    let spec = data_stage(
        PanelSpec::try_new(
            &fixture.env.registry,
            &fixture.env.symbol_ids,
            "CN".to_string(),
            inputs,
            fields.to_vec(),
            fixture.window,
            fixture.as_of,
            Frequency::D1,
            None,
            Usage::Research,
            PanelPriceBasis::Raw,
        ),
        "panel_spec",
    );
    let cutoff = Timestamp::from_micros(
        fixture
            .as_of
            .micros()
            .checked_add(1)
            .expect("cutoff successor"),
    );
    let panel = data_stage(
        pool.panel(
            &VisibilityCtx::Research(ResearchCtx::new(ResearchCutoff::Instant(cutoff), 0)),
            &fixture.calendar,
            &spec,
        ),
        "panel",
    );
    let mut expected_ids: Vec<InstrumentId> = symbols
        .iter()
        .map(|s| sources::stable_instrument_id(s))
        .collect();
    expected_ids.sort_unstable();
    assert!(
        panel.dates().len() == ROWS
            && panel.dates().first().is_some_and(|d| d.date() == start)
            && panel.dates().last().is_some_and(|d| d.date() == end)
            && panel.dates() == fixture.calendar.semantics().trading_days_in(fixture.window)
            && panel.instruments() == expected_ids,
        "trend13 stage=panel_axes category=calendar_or_roster_drift"
    );
    println!(
        "trend13 rows={ROWS} instruments={WIDTH} required_common_run={SUPPORT} maximum_endpoints=114"
    );
    let mut admitted = Vec::new();
    for field in fields {
        let values = data_stage(panel.field_values(&field), "field_values");
        let missing = data_stage(panel.field_missing(&field), "field_missing");
        let (
            mut domain_failures,
            mut common_present,
            mut common_run,
            mut common_max,
            mut endpoints,
        ) = (0usize, 0usize, 0usize, 0usize, 0usize);
        for (column, instrument) in panel.instruments().iter().enumerate() {
            let symbol = symbols
                .iter()
                .find(|s| sources::stable_instrument_id(s) == *instrument)
                .expect("fixed instrument");
            let (mut present, mut invalid, mut run, mut longest) = (0usize, 0usize, 0usize, 0usize);
            for row in 0..ROWS {
                let cell = row * WIDTH + column;
                if missing[cell].is_none() {
                    present += 1;
                    if values[cell].is_finite() && values[cell] > 0.0 {
                        run += 1;
                        longest = longest.max(run);
                    } else {
                        invalid += 1;
                        run = 0;
                    }
                } else {
                    run = 0;
                }
            }
            domain_failures += invalid;
            println!(
                "trend13 {} {symbol}: present={present} missing={} invalid_domain={invalid} max_complete_run={longest}",
                field.as_str(),
                ROWS - present
            );
        }
        for row in 0..ROWS {
            let complete = (0..WIDTH).all(|column| {
                let cell = row * WIDTH + column;
                missing[cell].is_none() && values[cell].is_finite() && values[cell] > 0.0
            });
            if complete {
                common_present += 1;
                common_run += 1;
                common_max = common_max.max(common_run);
            } else {
                common_run = 0;
            }
            endpoints += usize::from(common_run >= SUPPORT && row % 20 == 19);
        }
        let candidate = domain_failures == 0 && common_max >= SUPPORT && endpoints > 0;
        println!(
            "trend13 {} all13: common_present={common_present} common_missing={} invalid_domain={domain_failures} max_complete_run={common_max} eligible_endpoints={endpoints} support_candidate={candidate}",
            field.as_str(),
            ROWS - common_present
        );
        admitted.push(candidate);
    }
    assert!(
        admitted.into_iter().all(|candidate| candidate),
        "trend13 stage=support category=insufficient_or_domain; route held"
    );
}

#[test]
#[ignore = "reads genuine Tushare history; run the reviewed support preflight explicitly"]
fn expr_reference_trend_complete_case_support_preflight() {
    use alfars_core::time::{ResearchCtx, ResearchCutoff};

    fn data_stage<T>(result: Result<T, DataError>, stage: &str) -> T {
        result.unwrap_or_else(|_| panic!("trend12 stage={stage}; read details suppressed"))
    }
    const ROWS: usize = 3_508;
    const WIDTH: usize = 13;
    let symbols: Vec<String> = [
        "000858.SZ",
        "600028.SH",
        "600036.SH",
        "600519.SH",
        "600900.SH",
        "601088.SH",
        "601318.SH",
        "601328.SH",
        "601398.SH",
        "601628.SH",
        "601857.SH",
        "601939.SH",
        "601988.SH",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    let start = Date::from_civil(2010, 1, 4).unwrap();
    let end = Date::from_civil(2024, 6, 14).unwrap();
    let borrowed: Vec<&str> = symbols.iter().map(String::as_str).collect();
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let fixture = std::panic::catch_unwind(|| {
        testkit::tushare_daily_ohlc_symbols_window(
            "trend complete-case support",
            start,
            end,
            &borrowed,
        )
    });
    std::panic::set_hook(hook);
    let mut fixture =
        fixture.unwrap_or_else(|_| panic!("trend12 fixture read failed; details suppressed"));
    assert_eq!(fixture.symbols, symbols);
    let master = Master::new(&fixture.env.archive, &fixture.env.registry);
    let pool = fixture.env.pool(&master);
    data_stage(
        fixture.env.feed.sync(
            &pool,
            &fixture.source,
            &fixture.table.1,
            SyncMode::FullBaseline,
            Some(fixture.window),
        ),
        "price_sync",
    );
    let fields = [FieldName::new("close"), FieldName::new("open")];
    let inputs = symbols
        .iter()
        .map(|symbol| {
            PanelInput::new(
                fixture.table.1,
                sources::stable_instrument_id(symbol),
                fields.to_vec(),
            )
        })
        .collect();
    let spec = data_stage(
        PanelSpec::try_new(
            &fixture.env.registry,
            &fixture.env.symbol_ids,
            "CN".to_string(),
            inputs,
            fields.to_vec(),
            fixture.window,
            fixture.as_of,
            Frequency::D1,
            None,
            Usage::Research,
            PanelPriceBasis::Raw,
        ),
        "panel_spec",
    );
    let cutoff = Timestamp::from_micros(
        fixture
            .as_of
            .micros()
            .checked_add(1)
            .expect("cutoff successor"),
    );
    let panel = data_stage(
        pool.panel(
            &VisibilityCtx::Research(ResearchCtx::new(ResearchCutoff::Instant(cutoff), 0)),
            &fixture.calendar,
            &spec,
        ),
        "panel",
    );
    let mut expected_ids: Vec<InstrumentId> = symbols
        .iter()
        .map(|s| sources::stable_instrument_id(s))
        .collect();
    expected_ids.sort_unstable();
    assert!(
        panel.dates().len() == ROWS
            && panel.dates().first().is_some_and(|d| d.date() == start)
            && panel.dates().last().is_some_and(|d| d.date() == end)
            && panel.dates() == fixture.calendar.semantics().trading_days_in(fixture.window)
            && panel.instruments() == expected_ids,
        "trend13 stage=panel_axes category=calendar_or_roster_drift"
    );
    for field in fields {
        let values = data_stage(panel.field_values(&field), "field_values");
        let missing = data_stage(panel.field_missing(&field), "field_missing");
        let mut complete1000 = vec![vec![false; ROWS]; WIDTH];
        let mut present = vec![vec![false; ROWS]; WIDTH];
        let mut invalid = 0usize;
        for column in 0..WIDTH {
            let mut run = 0usize;
            for row in 0..ROWS {
                let cell = row * WIDTH + column;
                let valid = missing[cell].is_none();
                if valid && (!values[cell].is_finite() || values[cell] <= 0.0) {
                    invalid += 1;
                }
                present[column][row] = valid;
                run = if valid { run + 1 } else { 0 };
                complete1000[column][row] = run >= 1000;
            }
        }
        assert_eq!(invalid, 0, "trend12 supplied invalid price domain");
        let mut counts = vec![0usize; ROWS];
        let mut histogram = [0usize; WIDTH + 1];
        let (mut consecutive, mut longest) = (0usize, 0usize);
        for row in (1019..ROWS).step_by(20) {
            counts[row] = (0..WIDTH)
                .filter(|&column| complete1000[column][row - 20] && present[column][row])
                .count();
            histogram[counts[row]] += 1;
            consecutive = if counts[row] >= 12 {
                consecutive + 1
            } else {
                0
            };
            longest = longest.max(consecutive);
        }
        let mut roots = [0usize; WIDTH];
        let (mut fit_windows, mut positive_df_windows, mut union) = (0usize, 0usize, 0usize);
        for row in (1239..ROWS).step_by(20) {
            positive_df_windows += usize::from((0..12).all(|m| counts[row - 20 * m] == 13));
            if !(0..12).all(|m| counts[row - 20 * m] >= 12) {
                continue;
            }
            fit_windows += 1;
            let mut any = false;
            for column in 0..WIDTH {
                if complete1000[column][row] {
                    roots[column] += 1;
                    any = true;
                }
            }
            union += usize::from(any);
        }
        println!(
            "trend12 {} histogram={histogram:?} longest_fit_sequence={longest} twelve_fit_windows={fit_windows} positive_df_windows={positive_df_windows} forecast_union={union} invalid_domain={invalid}",
            field.as_str()
        );
        for (column, instrument) in panel.instruments().iter().enumerate() {
            let symbol = symbols
                .iter()
                .find(|s| sources::stable_instrument_id(s) == *instrument)
                .unwrap();
            println!(
                "trend12 {} {symbol}: forecast_candidates={}",
                field.as_str(),
                roots[column]
            );
        }
        assert!(union > 0, "trend12 support insufficient; profile held");
    }
}
fn sy() -> crate::schema::types::InstrumentId {
    crate::storage::sources::stable_instrument_id("600731.SH")
}

/// cr-055: pre-existing mechanism tests query with no research boundary
/// (ProdCtx — pointwise equivalent to the pre-cr-055 behavior; these tests
/// pin window/merge/order mechanics, not visibility). The three-lane
/// visibility dispatch has its own dedicated tests (lane1_visibility_*).
fn no_boundary() -> VisibilityCtx {
    VisibilityCtx::Prod(alfars_core::time::ProdCtx)
}

fn test_contract() -> DataContract {
    DataContract {
        fields: vec![FieldSpec {
            name: FieldName::new("1d:close"),
            dtype: FieldDType::Price,
            unit: "CNY".to_string(),
            range: None,
        }],
        timestamp: TimestampSemantics {
            zone: ZoneBasis::Utc,
            bar_endpoint: BarEndpoint::Close,
            precision: Precision::Micro,
        },
        missing: MissingDecl {
            three_state: true,
            max_consecutive_missing: 3,
            min_coverage: 0.9,
        },
        cross_rules: vec![],
        bar_composition: BarCompositionRule {
            default_components: vec![TradePhase::Continuous],
            allow_auction: false,
            allow_after_hours: false,
            block_isolated: true,
        },
        frequency_source: FrequencySource::Direct,
        coverage: CoverageDecl {
            start: None,
            end: None,
            gaps: vec![],
        },
        rounding: RoundingRule {
            method: RoundMethod::HalfUp,
            digits: 2,
        },
        supply: SupplyStatus::Active,
        price_basis: PriceBasisDecl {
            day_price: DayPriceKind::Close,
            limit_benchmark: LimitBenchmark::PrevClose,
        },
    }
}

fn test_descriptor(name: &str) -> DatasetDescriptor {
    test_descriptor_pit(name, PitRule::EarliestKnowable)
}

fn test_descriptor_pit(name: &str, pit_rule: PitRule) -> DatasetDescriptor {
    DatasetDescriptor {
        name: name.to_string(),
        market: "CN".to_string(),
        asset_class: AssetClass::Equity,
        contract: test_contract(),
        caliber: CaliberDecl { entries: vec![] },
        disclosure: DisclosureDecl {
            ready_by: "18:00".to_string(),
            pit_rule,
        },
        frequency: Frequency::D1,
        source: SourceId(1),
        storage: StorageHandle(1),
    }
}

fn panel_descriptor(name: &str, _symbol: &str) -> DatasetDescriptor {
    // cr-064: the dataset symbol binding is retired (param kept as fixture
    // documentation).
    let mut descriptor = test_descriptor(name);
    descriptor.contract.fields[0].name = FieldName::new("close");
    descriptor
}

/// cr-054 disclosure-chain fixture: one Macro("gdp") fact dated 2024-01-01,
/// version/knowability set by the caller.
fn dated_fact(
    dataset: DatasetHandle,
    stage: DisclosureStage,
    revision: u32,
    knowable_at: u64,
) -> DatedFact {
    DatedFact {
        dataset,
        entity: FactEntity::Macro("gdp".to_string()),
        fact_date: Date::from_civil(2024, 1, 1).unwrap(),
        knowable_at: Timestamp::from_micros(knowable_at),
        chain_version: ChainVersion { stage, revision },
        payload: FactPayload {
            fields: vec![],
            qualifiers: vec![],
        },
    }
}

fn test_version(dataset: DatasetHandle) -> DataVersion {
    DataVersion {
        dataset,
        schema: SchemaVersion { major: 1, minor: 0 },
        fingerprint: String::new(),
        created_at: Timestamp::from_micros(0),
        supersedes: None,
    }
}

fn clean_batch(dataset: DatasetHandle, rows: Vec<CleanRow>) -> CleanBatch {
    CleanBatch {
        raw_version: test_version(dataset),
        rows: CleanRows::Numeric(rows),
        marks: vec![],
        verdict: Disposition::Pass,
    }
}

#[test]
fn lane1_unknown_frequency_prefix_hard_error() {
    assert!(matches!(
        crate::schema::types::try_new_field_name("9m:close"),
        Err(DataError::UnsupportedFrequency { .. })
    ));
    assert!(crate::schema::types::try_new_field_name("5m:close").is_ok());
    assert!(crate::schema::types::try_new_field_name("close").is_ok());
}

#[test]
fn lane1_registry_register_descriptor() {
    let mut reg = DatasetRegistry::new();
    let h = reg.register(test_descriptor("bars")).unwrap();
    assert_eq!(reg.descriptor(&h).name, "bars");
    assert!(reg.register(test_descriptor("bars")).is_err());
}

#[test]
fn lane1_correction_appends_never_overwrites() {
    let store = Store::new();
    let archive = Arc::new(Archive::new(&store));
    let dataset = DatasetHandle(7);
    let row = CleanRow {
        instrument: InstrumentId(1),
        fields: vec![(FieldName::new("1d:close"), 1.0)],
        missing: None,
    };
    let v1 = archive
        .append(clean_batch(dataset, vec![row.clone()]))
        .unwrap();
    let v2 = archive.append(clean_batch(dataset, vec![row])).unwrap();
    assert!(v2.supersedes.is_some());
    assert_eq!(v2.supersedes.unwrap().dataset, dataset);
    assert_eq!(
        archive.current_version(&dataset).fingerprint,
        v2.fingerprint
    );
    let _ = v1;
}

#[test]
fn lane1_fingerprint_order_independent() {
    let store = Store::new();
    let archive = Arc::new(Archive::new(&store));
    let dataset = DatasetHandle(8);
    let a = CleanRow {
        instrument: InstrumentId(1),
        fields: vec![(FieldName::new("1d:close"), 1.0)],
        missing: None,
    };
    let b = CleanRow {
        instrument: InstrumentId(2),
        fields: vec![(FieldName::new("1d:close"), 2.0)],
        missing: None,
    };
    let v1 = archive
        .append(clean_batch(dataset, vec![a.clone(), b.clone()]))
        .unwrap();
    let v2 = archive.append(clean_batch(dataset, vec![b, a])).unwrap();
    assert_eq!(v1.fingerprint, v2.fingerprint);
}

#[test]
fn lane1_fingerprint_placeholder_when_disabled() {
    let store = Store::with_fingerprint_enabled(false);
    let archive = Arc::new(Archive::new(&store));
    let dataset = DatasetHandle(9);
    let row = CleanRow {
        instrument: InstrumentId(1),
        fields: vec![(FieldName::new("1d:close"), 1.0)],
        missing: None,
    };
    let v = archive.append(clean_batch(dataset, vec![row])).unwrap();
    assert_eq!(v.fingerprint, "placeholder");
}

#[test]
fn lane1_incremental_full_reconciliation_zero_diff() {
    // Module-level anchor: incremental append keeps an immutable version
    // chain; full reconciliation at the sync layer is covered in feed tests.
    let store = Store::new();
    let archive = Arc::new(Archive::new(&store));
    let dataset = DatasetHandle(10);
    let row = CleanRow {
        instrument: InstrumentId(1),
        fields: vec![(FieldName::new("1d:close"), 1.0)],
        missing: None,
    };
    let v1 = archive
        .append(clean_batch(dataset, vec![row.clone()]))
        .unwrap();
    let v2 = archive.append(clean_batch(dataset, vec![row])).unwrap();
    assert_eq!(v1.fingerprint, v2.fingerprint); // same correction content -> stable fingerprint
    assert!(v2.supersedes.is_some());
    let lineage = archive.lineage(&v2).unwrap();
    assert_eq!(lineage.steps.len(), 1);
}

#[test]
fn lane1_archive_retains_compact_marker_not_debug_blob() {
    // Regression for the diagnostic's retained `format!("{batch:?}")`: the
    // archive has no batch read face, so the store must keep only the compact
    // fingerprint marker while the version chain/lineage stay intact.
    let store = Store::with_fingerprint_enabled(true);
    let archive = Arc::new(Archive::new(&store));
    let dataset = DatasetHandle(77);
    let rows: Vec<CleanRow> = (0..256)
        .map(|i| CleanRow {
            instrument: InstrumentId(i),
            fields: (0..12)
                .map(|f| (FieldName::new(format!("1d:field_{f}")), f as f64 + i as f64))
                .collect(),
            missing: None,
        })
        .collect();
    let version = archive.append(clean_batch(dataset, rows)).unwrap();
    let prefix = format!("archive:{dataset:?}:");
    let keys = store.keys_with_prefix(&prefix);
    assert_eq!(keys.len(), 1, "one physical entry per appended version");
    let stored = store.get(&keys[0]).expect("archive entry exists");
    assert!(
        stored.len() < 256,
        "the archive must not retain the whole-batch Debug blob: {} bytes",
        stored.len()
    );
    assert_eq!(stored, version.fingerprint.as_bytes());
    assert_eq!(
        archive.current_version(&dataset).fingerprint,
        version.fingerprint
    );
    // Fail-closed rollback used by cap rejection: everything this append
    // added disappears, leaving the dataset unmaterialized again.
    archive.discard_dataset_versions(&dataset).unwrap();
    assert!(archive.try_current_version(&dataset).is_none());
    assert!(store.keys_with_prefix(&prefix).is_empty());
}

// ---- Gateway / Feed ----

#[derive(Clone)]
struct FakeSource {
    id: SourceId,
    caps: Vec<Capability>,
    raw: Option<RawBatch>,
}

impl DataSource for FakeSource {
    fn capabilities(&self) -> SourceCapabilities {
        SourceCapabilities {
            source: self.id,
            capabilities: self.caps.clone(),
            schema_map: SourceSchemaMap { entries: vec![] },
            derived_fields: vec![],
        }
    }

    fn validate(&self) -> Result<(), DataError> {
        // Test fixture: no layout contract; explicit no-op.
        Ok(())
    }

    fn subscribe(&mut self, _list: &SubscriptionList) -> Result<FeedStream, DataError> {
        Ok(FeedStream::new())
    }

    fn pull_batch(
        &mut self,
        _dataset: &DatasetHandle,
        _window: Option<DateRange>,
        _cursor: Option<&SyncCursor>,
    ) -> Result<RawBatch, DataError> {
        self.raw.clone().ok_or_else(|| DataError::Transport {
            source: self.id,
            reason: "no batch".to_string(),
        })
    }

    fn cursor(&self, _dataset: &DatasetHandle) -> Result<Option<SyncCursor>, DataError> {
        Ok(None)
    }

    fn ack(&mut self, _dataset: &DatasetHandle, _cursor: &SyncCursor) -> Result<(), DataError> {
        Ok(())
    }
}

fn raw_batch(source: SourceId, value: &str) -> RawBatch {
    RawBatch {
        source,
        rows: RawRows::Text(vec![RawRow {
            fields: vec![(FieldName::new("1d:close"), value.to_string())],
        }]),
        received_at: Timestamp::from_civil_utc(2024, 1, 2, 10, 0, 0, 0).unwrap(),
        encoding_applied: true,
    }
}

fn trading_calendar() -> CalendarFacts {
    let morning_open = Timestamp::from_civil_utc(2024, 1, 2, 1, 30, 0, 0).unwrap();
    let morning_close = Timestamp::from_civil_utc(2024, 1, 2, 3, 30, 0, 0).unwrap();
    let afternoon_open = Timestamp::from_civil_utc(2024, 1, 2, 5, 0, 0, 0).unwrap();
    let afternoon_close = Timestamp::from_civil_utc(2024, 1, 2, 7, 0, 0, 0).unwrap();
    CalendarFacts {
        kind: CalendarKind::Trading,
        version: CalendarVersion::Official,
        market: "CN".to_string(),
        days: vec![CalendarDay {
            date: Date::from_civil(2024, 1, 2).unwrap(),
            sessions: vec![
                (morning_open, morning_close),
                (afternoon_open, afternoon_close),
            ],
            tags: vec![],
        }],
        published_at: morning_open,
    }
}

fn calendar_semantics(facts: CalendarFacts) -> CalendarSemantics {
    let mut set = CalendarSet::new();
    set.insert(Arc::new(facts));
    CalendarSemantics::new(&set).unwrap()
}

fn bound_calendar(facts: CalendarFacts) -> BoundCalendar {
    BoundCalendar::try_new("test-calendar".to_string(), Arc::new(facts)).unwrap()
}

fn range_contract(max_violation_rate: f64) -> DataContract {
    let mut c = test_contract();
    c.fields[0].range = Some(ValueRange {
        min: Some(0.0),
        max: Some(10.0),
        max_violation_rate,
    });
    c
}

#[test]
fn lane1_no_bypass_all_sources_pass_same_gate() {
    let gateway = Gateway::new();
    let batch = raw_batch(SourceId(1), "5.0");
    let outcome = gateway.check(&batch, &test_contract(), &trading_calendar());
    assert_eq!(outcome.verdict, Disposition::Pass);
    let clean = outcome.batch.expect("clean batch produced");
    let store = Store::new();
    let archive = Arc::new(Archive::new(&store));
    let _ = archive.append(clean).unwrap();
}

#[test]
fn lane1_reject_blocks_publish_and_switches_source() {
    let gateway = Gateway::new();
    let batch = raw_batch(SourceId(1), "100.0");
    let outcome = gateway.check(&batch, &range_contract(0.0), &trading_calendar());
    assert_eq!(outcome.verdict, Disposition::Rejected);
    assert!(outcome.batch.is_none());
    assert!(
        outcome
            .control
            .iter()
            .any(|c| matches!(c, ControlSignal::BlockPublish))
    );
}

#[test]
fn lane1_downgrade_mark_travels_with_data() {
    let gateway = Gateway::new();
    let empty_calendar = CalendarFacts {
        kind: CalendarKind::Trading,
        version: CalendarVersion::Official,
        market: "CN".to_string(),
        days: vec![],
        published_at: Timestamp::from_micros(0),
    };
    let batch = raw_batch(SourceId(1), "5.0");
    let outcome = gateway.check(&batch, &test_contract(), &empty_calendar);
    assert_eq!(outcome.verdict, Disposition::Downgraded);
    assert!(
        outcome
            .marks
            .iter()
            .any(|m| m.missing == Some(MissingReason::NotTradable))
    );
}

#[test]
fn lane1_missing_reason_survives_pipeline() {
    let gateway = Gateway::new();
    let batch = RawBatch {
        source: SourceId(1),
        rows: RawRows::Text(vec![RawRow { fields: vec![] }]),
        received_at: Timestamp::from_civil_utc(2024, 1, 2, 10, 0, 0, 0).unwrap(),
        encoding_applied: true,
    };
    let outcome = gateway.check(&batch, &test_contract(), &trading_calendar());
    let clean = outcome.batch.expect("clean batch");
    if let CleanRows::Numeric(rows) = clean.rows {
        assert_eq!(rows[0].missing, Some(MissingReason::Missing));
    } else {
        panic!("expected numeric rows");
    }
}

#[test]
fn lane1_placeholder_bar_rejected_or_marked() {
    let gateway = Gateway::new();
    let empty_calendar = CalendarFacts {
        kind: CalendarKind::Trading,
        version: CalendarVersion::Official,
        market: "CN".to_string(),
        days: vec![],
        published_at: Timestamp::from_micros(0),
    };
    let batch = raw_batch(SourceId(1), "5.0");
    let outcome = gateway.check(&batch, &test_contract(), &empty_calendar);
    assert_ne!(outcome.verdict, Disposition::Pass);
}

#[test]
fn lane1_unsupported_capability_hard_error() {
    let reg = DatasetRegistry::new();
    let gateway = Gateway::new();
    let mut feed = Feed::new(&reg, &gateway);
    let id = feed
        .register_source(Box::new(FakeSource {
            id: SourceId(1),
            caps: vec![Capability::BatchPull],
            raw: None,
        }))
        .unwrap();
    let list = SubscriptionList {
        entries: vec![InstrumentId(1)],
        version: test_version(DatasetHandle(1)),
    };
    let err = feed.subscribe(&list).unwrap_err();
    assert!(matches!(
        err,
        DataError::UnsupportedCapability {
            capability: Capability::Stream,
            ..
        }
    ));
    let _ = id;
}

#[test]
fn lane1_replay_and_subscribe_share_event_type() {
    let reg = DatasetRegistry::new();
    let gateway = Gateway::new();
    let mut feed = Feed::new(&reg, &gateway);
    let _id = feed
        .register_source(Box::new(FakeSource {
            id: SourceId(1),
            caps: vec![Capability::Stream, Capability::BatchPull],
            raw: None,
        }))
        .unwrap();
    let list = SubscriptionList {
        entries: vec![InstrumentId(1)],
        version: test_version(DatasetHandle(1)),
    };
    let sub: FeedStream = feed.subscribe(&list).unwrap();
    let replay: FeedStream = feed
        .replay(
            &no_boundary(),
            &DatasetHandle(1),
            DateRange::new(
                Date::from_civil(2024, 1, 1).unwrap(),
                Date::from_civil(2024, 1, 31).unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
    let _ = (sub, replay);
}

#[test]
fn lane1_source_semantics_not_mislabeled_manual() {
    let reg = DatasetRegistry::new();
    let gateway = Gateway::new();
    let mut feed = Feed::new(&reg, &gateway);
    let err = feed
        .import_manual(ManualBatch {
            rows: vec![],
            importer: "tester".to_string(),
            imported_at: Timestamp::from_micros(0),
            schema: test_contract(),
        })
        .unwrap_err();
    assert!(matches!(
        err,
        DataError::UnsupportedCapability {
            capability: Capability::ManualEntry,
            ..
        }
    ));
    feed.register_source(Box::new(FakeSource {
        id: SourceId(9),
        caps: vec![Capability::ManualEntry],
        raw: None,
    }))
    .unwrap();
    let receipt = feed
        .import_manual(ManualBatch {
            rows: vec![],
            importer: "tester".to_string(),
            imported_at: Timestamp::from_micros(0),
            schema: test_contract(),
        })
        .unwrap();
    let _ = receipt;
}

#[test]
fn lane1_batch_and_stream_pass_same_gate() {
    let reg = DatasetRegistry::new();
    let gateway = Gateway::new();
    let mut feed = Feed::new(&reg, &gateway);
    let src = SourceId(1);
    feed.register_source(Box::new(FakeSource {
        id: src,
        caps: vec![Capability::BatchPull],
        raw: Some(raw_batch(src, "5.0")),
    }))
    .unwrap();
    let dataset = DatasetHandle(1);
    // cr-057beta: sync carries the Pool (row face); this lane errors before
    // any pool use — a throwaway pool off a standalone archive suffices.
    let store = Store::new();
    let archive = Arc::new(Archive::new(&store));
    let master = Master::new(&archive, &reg);
    let pool = Pool::new(archive.clone(), &master, &reg);
    // No registered dataset -> unknown reference is the hard error path.
    let err = feed
        .sync(&pool, &src, &dataset, SyncMode::Incremental, None)
        .unwrap_err();
    assert!(matches!(err, DataError::UnknownReference { .. }));
}

#[test]
fn lane1_typed_channel_preserves_dtype_bitwise() {
    let gateway = Gateway::new();
    let raw = RawBatch {
        source: SourceId(1),
        rows: RawRows::Typed(vec![TypedRawRow {
            values: vec![(FieldName::new("1d:close"), TypedValue::Number(1.25))],
        }]),
        received_at: Timestamp::from_civil_utc(2024, 1, 2, 10, 0, 0, 0).unwrap(),
        encoding_applied: true,
    };
    let outcome = gateway.check(&raw, &test_contract(), &trading_calendar());
    let clean = outcome.batch.expect("clean batch");
    if let CleanRows::Numeric(rows) = clean.rows {
        assert_eq!(rows[0].fields[0].1, 1.25);
    } else {
        panic!("expected numeric rows");
    }
}

// ---- L1-3: master/calendar/adjustment/pit/pool ----

#[test]
fn lane1_identity_chain_merges_history() {
    let archive = Arc::new(Archive::new(&Store::new()));
    let reg = DatasetRegistry::new();
    let master = Master::new(&archive, &reg);
    let id = InstrumentId(42);
    master
        .insert_identity(IdentityChain {
            current: id,
            aliases: vec![AliasEntry {
                code: SourceCode {
                    source: SourceId(1),
                    code: "000001".to_string(),
                },
                name: "old".to_string(),
                valid_from: Timestamp::from_micros(0),
                valid_to: Some(Timestamp::from_micros(1000)),
            }],
            issuer: IssuerId(1),
        })
        .unwrap();
    let at = Timestamp::from_micros(500);
    assert_eq!(
        master.resolve(
            &SourceCode {
                source: SourceId(1),
                code: "000001".to_string()
            },
            at
        ),
        Some(id)
    );
}

#[test]
fn lane1_param_value_as_of_effective_time() {
    let archive = Arc::new(Archive::new(&Store::new()));
    let reg = DatasetRegistry::new();
    let master = Master::new(&archive, &reg);
    let key = ParamKey(1);
    master
        .insert_param(
            InstrumentId(1),
            TimeVaryingParam {
                key,
                value: ParamValue::Number(1.0),
                effective_at: Timestamp::from_micros(100),
                version: test_version(DatasetHandle(0)),
            },
        )
        .unwrap();
    master
        .insert_param(
            InstrumentId(1),
            TimeVaryingParam {
                key,
                value: ParamValue::Number(2.0),
                effective_at: Timestamp::from_micros(200),
                version: test_version(DatasetHandle(0)),
            },
        )
        .unwrap();
    assert_eq!(
        master.param(&InstrumentId(1), &key, Timestamp::from_micros(150)),
        Some(ParamValue::Number(1.0))
    );
    assert_eq!(
        master.param(&InstrumentId(1), &key, Timestamp::from_micros(250)),
        Some(ParamValue::Number(2.0))
    );
}

#[test]
fn lane1_reference_price_single_source_consistent() {
    let archive = Arc::new(Archive::new(&Store::new()));
    let reg = DatasetRegistry::new();
    let master = Master::new(&archive, &reg);
    let adj = Adjustment::new(&archive, &master);
    let id = InstrumentId(1);
    let d = Date::from_civil(2024, 6, 14).unwrap();
    adj.insert_reference_price(id, d, 9.0);
    // cr-057: fixture knowable_at = the ex day 00:00 UTC (conservative,
    // same-day as the factor).
    adj.insert_factor(
        id,
        d,
        1.0,
        Timestamp::from_micros(d.days() as u64 * 86_400_000_000),
    );
    assert_eq!(
        adj.reference_price(&no_boundary(), &id, d).unwrap(),
        Some(9.0)
    );
    let series = adj
        .factor_series(
            &no_boundary(),
            &id,
            DateRange::new(d, d).unwrap(),
            Usage::Research,
        )
        .unwrap();
    assert_eq!(series.factors.len(), 1);
}

#[test]
fn lane1_no_final_value_backfill() {
    let archive = Arc::new(Archive::new(&Store::new()));
    let mut reg = DatasetRegistry::new();
    // cr-054: query-time dispatch requires a registered dataset (unregistered
    // handle = explicit Err, see pit_facts_unregistered_dataset_err).
    let ds = reg
        .register(test_descriptor_pit("macro-gdp", PitRule::DisclosureChain))
        .unwrap();
    let pit = Pit::new(&archive, &reg);
    pit.insert_fact(dated_fact(ds, DisclosureStage::Final, 1, 100));
    let early = pit
        .facts(&no_boundary(), &ds, Timestamp::from_micros(50))
        .unwrap();
    let late = pit
        .facts(&no_boundary(), &ds, Timestamp::from_micros(150))
        .unwrap();
    assert!(early.is_empty());
    assert_eq!(late.len(), 1);
}

// ---------------------------------------------------------------------------
// cr-054 disclosure-chain merge + pit_rule dispatch (spec I-11/I-NN, §3.6)
// ---------------------------------------------------------------------------

#[test]
fn disclosure_chain_merge_three_version_chain() {
    let archive = Arc::new(Archive::new(&Store::new()));
    let mut reg = DatasetRegistry::new();
    let ds = reg
        .register(test_descriptor_pit("macro-gdp", PitRule::DisclosureChain))
        .unwrap();
    let pit = Pit::new(&archive, &reg);
    pit.insert_fact(dated_fact(ds, DisclosureStage::Forecast, 1, 100));
    pit.insert_fact(dated_fact(ds, DisclosureStage::Express, 1, 200));
    pit.insert_fact(dated_fact(ds, DisclosureStage::Final, 1, 300));
    assert!(
        pit.facts(&no_boundary(), &ds, Timestamp::from_micros(50))
            .unwrap()
            .is_empty()
    );
    let at = |t| {
        pit.facts(&no_boundary(), &ds, Timestamp::from_micros(t))
            .unwrap()
    };
    assert_eq!(at(150).len(), 1);
    assert_eq!(at(150)[0].chain_version.stage, DisclosureStage::Forecast);
    assert_eq!(at(250)[0].chain_version.stage, DisclosureStage::Express);
    assert_eq!(at(300)[0].chain_version.stage, DisclosureStage::Final);
}

#[test]
fn disclosure_chain_merge_revision_wins() {
    let archive = Arc::new(Archive::new(&Store::new()));
    let mut reg = DatasetRegistry::new();
    let ds = reg
        .register(test_descriptor_pit("macro-gdp", PitRule::DisclosureChain))
        .unwrap();
    let pit = Pit::new(&archive, &reg);
    pit.insert_fact(dated_fact(ds, DisclosureStage::Final, 1, 100));
    pit.insert_fact(dated_fact(ds, DisclosureStage::Final, 2, 200));
    let at = |t| {
        pit.facts(&no_boundary(), &ds, Timestamp::from_micros(t))
            .unwrap()
    };
    assert_eq!(at(150)[0].chain_version.revision, 1);
    assert_eq!(at(300).len(), 1);
    assert_eq!(at(300)[0].chain_version.revision, 2);
}

#[test]
fn disclosure_chain_merge_tie_err() {
    let archive = Arc::new(Archive::new(&Store::new()));
    let mut reg = DatasetRegistry::new();
    let ds = reg
        .register(test_descriptor_pit("macro-gdp", PitRule::DisclosureChain))
        .unwrap();
    let pit = Pit::new(&archive, &reg);
    // Same stage + same revision twice with identical payload (idempotent
    // redelivery): still a data-integrity error, never a silent pick.
    pit.insert_fact(dated_fact(ds, DisclosureStage::Final, 1, 100));
    pit.insert_fact(dated_fact(ds, DisclosureStage::Final, 1, 100));
    assert!(matches!(
        pit.facts(&no_boundary(), &ds, Timestamp::from_micros(150)),
        Err(DataError::Internal { .. })
    ));
}

#[test]
fn disclosure_chain_merge_cross_family_err() {
    let archive = Arc::new(Archive::new(&Store::new()));
    let mut reg = DatasetRegistry::new();
    let ds = reg
        .register(test_descriptor_pit("macro-gdp", PitRule::DisclosureChain))
        .unwrap();
    let pit = Pit::new(&archive, &reg);
    // Financial-chain stage and macro-chain stage in one merge group: the two
    // families are independently ordered, so coexistence = integrity error.
    pit.insert_fact(dated_fact(ds, DisclosureStage::Final, 1, 100));
    pit.insert_fact(dated_fact(ds, DisclosureStage::Initial, 1, 200));
    // Only one version visible -> single-version group, no error.
    assert_eq!(
        pit.facts(&no_boundary(), &ds, Timestamp::from_micros(150))
            .unwrap()
            .len(),
        1
    );
    assert!(matches!(
        pit.facts(&no_boundary(), &ds, Timestamp::from_micros(300)),
        Err(DataError::Internal { .. })
    ));
}

#[test]
fn pit_facts_unregistered_dataset_err() {
    let archive = Arc::new(Archive::new(&Store::new()));
    let reg = DatasetRegistry::new();
    let pit = Pit::new(&archive, &reg);
    assert!(matches!(
        pit.facts(
            &no_boundary(),
            &DatasetHandle(1),
            Timestamp::from_micros(150)
        ),
        Err(DataError::UnknownReference {
            kind: ReferenceKind::Dataset,
            ..
        })
    ));
}

#[test]
fn pit_rule_earliest_knowable_skips_merge() {
    let archive = Arc::new(Archive::new(&Store::new()));
    let mut reg = DatasetRegistry::new();
    let ds = reg
        .register(test_descriptor_pit(
            "macro-gdp-raw",
            PitRule::EarliestKnowable,
        ))
        .unwrap();
    let pit = Pit::new(&archive, &reg);
    pit.insert_fact(dated_fact(ds, DisclosureStage::Forecast, 1, 100));
    pit.insert_fact(dated_fact(ds, DisclosureStage::Final, 1, 200));
    // EarliestKnowable = time filter only: versions are returned unmerged.
    let late = pit
        .facts(&no_boundary(), &ds, Timestamp::from_micros(300))
        .unwrap();
    assert_eq!(late.len(), 2);
    assert!(
        pit.facts(&no_boundary(), &ds, Timestamp::from_micros(50))
            .unwrap()
            .is_empty()
    );
}

// ---------------------------------------------------------------------------
// cr-054 acceptance-review coverage anchors (review N-1~N-5)
// ---------------------------------------------------------------------------

#[test]
fn disclosure_chain_merge_macro_family_order() {
    // N-1: the macro family is independently ordered — Initial < Revised.
    let archive = Arc::new(Archive::new(&Store::new()));
    let mut reg = DatasetRegistry::new();
    let ds = reg
        .register(test_descriptor_pit("macro-gdp", PitRule::DisclosureChain))
        .unwrap();
    let pit = Pit::new(&archive, &reg);
    pit.insert_fact(dated_fact(ds, DisclosureStage::Initial, 1, 100));
    pit.insert_fact(dated_fact(ds, DisclosureStage::Revised, 1, 200));
    let at = |t| {
        pit.facts(&no_boundary(), &ds, Timestamp::from_micros(t))
            .unwrap()
    };
    assert_eq!(at(150)[0].chain_version.stage, DisclosureStage::Initial);
    assert_eq!(at(300).len(), 1);
    assert_eq!(at(300)[0].chain_version.stage, DisclosureStage::Revised);
}

#[test]
fn disclosure_chain_merge_stage_beats_revision() {
    // N-2: stage outranks revision — Express rev5 loses to Final rev1.
    // N-5: the winner's payload travels whole-package with it.
    let archive = Arc::new(Archive::new(&Store::new()));
    let mut reg = DatasetRegistry::new();
    let ds = reg
        .register(test_descriptor_pit("macro-gdp", PitRule::DisclosureChain))
        .unwrap();
    let pit = Pit::new(&archive, &reg);
    let mut express = dated_fact(ds, DisclosureStage::Express, 5, 100);
    express.payload.fields = vec![(FieldName::new("1d:close"), 1.0)];
    let mut final_v = dated_fact(ds, DisclosureStage::Final, 1, 200);
    final_v.payload.fields = vec![(FieldName::new("1d:close"), 2.0)];
    pit.insert_fact(express);
    pit.insert_fact(final_v);
    let late = pit
        .facts(&no_boundary(), &ds, Timestamp::from_micros(300))
        .unwrap();
    assert_eq!(late.len(), 1);
    assert_eq!(late[0].chain_version.stage, DisclosureStage::Final);
    assert_eq!(
        late[0].payload.fields,
        vec![(FieldName::new("1d:close"), 2.0)]
    );
}

#[test]
fn disclosure_chain_merge_multi_group_order() {
    // N-3: independent groups merge separately; output follows
    // first-occurrence group order.
    let archive = Arc::new(Archive::new(&Store::new()));
    let mut reg = DatasetRegistry::new();
    let ds = reg
        .register(test_descriptor_pit("macro-gdp", PitRule::DisclosureChain))
        .unwrap();
    let pit = Pit::new(&archive, &reg);
    let mut q2 = dated_fact(ds, DisclosureStage::Express, 1, 150);
    q2.fact_date = Date::from_civil(2024, 4, 1).unwrap();
    pit.insert_fact(dated_fact(ds, DisclosureStage::Final, 1, 100)); // group A (2024-01-01)
    pit.insert_fact(q2); // group B (2024-04-01)
    pit.insert_fact(dated_fact(ds, DisclosureStage::Forecast, 1, 120)); // group A, older version
    let late = pit
        .facts(&no_boundary(), &ds, Timestamp::from_micros(300))
        .unwrap();
    assert_eq!(late.len(), 2);
    assert_eq!(late[0].fact_date, Date::from_civil(2024, 1, 1).unwrap());
    assert_eq!(late[0].chain_version.stage, DisclosureStage::Final);
    assert_eq!(late[1].fact_date, Date::from_civil(2024, 4, 1).unwrap());
    assert_eq!(late[1].chain_version.stage, DisclosureStage::Express);
}

#[test]
fn disclosure_chain_merge_tie_err_out_of_order() {
    // N-4: tie detection is insertion-order independent (seen-set, not
    // adjacent compare) — r1, r2, r1 must still Err.
    let archive = Arc::new(Archive::new(&Store::new()));
    let mut reg = DatasetRegistry::new();
    let ds = reg
        .register(test_descriptor_pit("macro-gdp", PitRule::DisclosureChain))
        .unwrap();
    let pit = Pit::new(&archive, &reg);
    pit.insert_fact(dated_fact(ds, DisclosureStage::Final, 1, 100));
    pit.insert_fact(dated_fact(ds, DisclosureStage::Final, 2, 200));
    pit.insert_fact(dated_fact(ds, DisclosureStage::Final, 1, 300));
    assert!(matches!(
        pit.facts(&no_boundary(), &ds, Timestamp::from_micros(400)),
        Err(DataError::Internal { .. })
    ));
}

#[test]
fn lane1_snapshot_is_point_in_time_and_frozen() {
    let archive = Arc::new(Archive::new(&Store::new()));
    let reg = DatasetRegistry::new();
    let master = Master::new(&archive, &reg);
    let pool = Pool::new(archive.clone(), &master, &reg);
    let at = Timestamp::from_micros(100);
    let contract = PoolContract {
        base: PoolBase::AllListed,
        include_delisted: true,
        permission_floor: Permission::Full,
        mask_fingerprint: None,
    };
    let version = archive
        .append(clean_batch(DatasetHandle(1), Vec::new()))
        .unwrap();
    pool.publish_snapshot(
        &contract,
        at,
        vec![InstrumentId(1), InstrumentId(2)],
        version,
    )
    .unwrap();
    let snap = pool.snapshot(&no_boundary(), at, &contract).unwrap();
    assert_eq!(snap.members.len(), 2);
    assert_eq!(snap.taken_at, at);
}

#[test]
fn lane1_calendar_facts_carry_no_semantics() {
    let archive = Arc::new(Archive::new(&Store::new()));
    let svc = CalendarService::new(&archive);
    let facts = Arc::new(CalendarFacts {
        kind: CalendarKind::Trading,
        version: CalendarVersion::Official,
        market: "CN".to_string(),
        days: vec![],
        published_at: Timestamp::from_micros(0),
    });
    svc.insert_facts(facts.clone());
    let got = svc
        .calendar(CalendarKind::Trading, "CN", CalendarVersion::Official)
        .unwrap();
    assert!(Arc::ptr_eq(&got, &facts));
}

#[test]
fn lane1_dimension_and_calendar_batches_pass_same_gate() {
    let gateway = Gateway::new();
    let raw = RawBatch {
        source: SourceId(1),
        rows: RawRows::Typed(vec![TypedRawRow {
            values: vec![(FieldName::new("1d:close"), TypedValue::Number(1.0))],
        }]),
        received_at: Timestamp::from_civil_utc(2024, 1, 2, 10, 0, 0, 0).unwrap(),
        encoding_applied: true,
    };
    let outcome = gateway.check(&raw, &test_contract(), &trading_calendar());
    assert_eq!(outcome.verdict, Disposition::Pass);
}

#[test]
fn lane1_vector_dim_strict() {
    let archive = Arc::new(Archive::new(&Store::new()));
    let reg = DatasetRegistry::new();
    let master = Master::new(&archive, &reg);
    let pool = Pool::new(archive.clone(), &master, &reg);
    let ds = DatasetHandle(1);
    pool.insert_vector(
        ds,
        VectorField {
            name: FieldName::new("vec"),
            dim: 2,
            values: vec![vec![1.0]],
            missing: vec![],
        },
    );
    let err = pool
        .vector_slice(
            &ds,
            DateRange::new(
                Date::from_civil(2024, 1, 1).unwrap(),
                Date::from_civil(2024, 12, 31).unwrap(),
            )
            .unwrap(),
            &[FieldName::new("vec")],
        )
        .unwrap_err();
    assert!(matches!(err, DataError::Internal { .. }));
}

#[test]
fn lane1_scalar_vector_channel_separated() {
    let archive = Arc::new(Archive::new(&Store::new()));
    let reg = DatasetRegistry::new();
    let master = Master::new(&archive, &reg);
    let pool = Pool::new(archive.clone(), &master, &reg);
    let ds = DatasetHandle(1);
    pool.insert_row(
        ds,
        Date::from_civil(2024, 1, 2).unwrap(),
        sy(),
        vec![(FieldName::new("1d:close"), 1.0)],
        vec![],
    );
    let slice = pool
        .slice(
            &no_boundary(),
            &ds,
            sy(),
            DateRange::new(
                Date::from_civil(2024, 1, 1).unwrap(),
                Date::from_civil(2024, 12, 31).unwrap(),
            )
            .unwrap(),
            &[FieldName::new("1d:close")],
        )
        .unwrap();
    assert_eq!(slice.columns.len(), 1);
    assert!(slice.columns.iter().all(|(_, v)| v.len() == 1));
}

#[test]
fn lane1_neighbor_view_ragged() {
    let archive = Arc::new(Archive::new(&Store::new()));
    let reg = DatasetRegistry::new();
    let master = Master::new(&archive, &reg);
    let pool = Pool::new(archive.clone(), &master, &reg);
    let ds = DatasetHandle(1);
    pool.insert_neighbors(
        ds,
        InstrumentId(1),
        vec![NeighborEntry {
            peer: InstrumentId(2),
            weight: None,
        }],
    );
    pool.insert_neighbors(
        ds,
        InstrumentId(3),
        vec![
            NeighborEntry {
                peer: InstrumentId(4),
                weight: None,
            },
            NeighborEntry {
                peer: InstrumentId(5),
                weight: None,
            },
        ],
    );
    let view = pool
        .neighbor_view(
            &RelationSpec {
                dataset: ds,
                key: FieldName::new("key"),
                peer: FieldName::new("peer"),
                weight: None,
            },
            Timestamp::from_micros(0),
        )
        .unwrap();
    assert_eq!(view.entries.len(), 2);
    assert_ne!(view.entries[0].1.len(), view.entries[1].1.len());
}

#[test]
fn lane1_panel_aligns_consumes_temporal() {
    let archive = Arc::new(Archive::new(&Store::new()));
    let mut reg = DatasetRegistry::new();
    let ds = reg.register(panel_descriptor("bars", "000001.SZ")).unwrap();
    let master = Master::new(&archive, &reg);
    let pool = Pool::new(archive.clone(), &master, &reg);
    archive.append(clean_batch(ds, Vec::new())).unwrap();
    pool.insert_row(
        ds,
        Date::from_civil(2024, 1, 2).unwrap(),
        sy(),
        vec![],
        vec![],
    );
    let calendar = bound_calendar(trading_calendar());
    let symbol_ids = [(InstrumentId(1).as_u64(), "000001.SZ".to_string())]
        .into_iter()
        .collect();
    let spec = PanelSpec::try_new(
        &reg,
        &symbol_ids,
        "CN".to_string(),
        vec![PanelInput::new(
            ds,
            InstrumentId(1),
            vec![FieldName::new("close")],
        )],
        vec![FieldName::new("close")],
        DateRange::new(
            Date::from_civil(2024, 1, 1).unwrap(),
            Date::from_civil(2024, 1, 2).unwrap(),
        )
        .unwrap(),
        Timestamp::from_civil_utc(2024, 1, 2, 15, 0, 0, 0).unwrap(),
        Frequency::D1,
        None,
        Usage::Research,
        PanelPriceBasis::Raw,
    )
    .unwrap();
    let panel = pool.panel(&no_boundary(), &calendar, &spec).unwrap();
    assert_eq!(panel.dates().len(), 1);
    assert_eq!(panel.instruments().len(), 1);
}

#[test]
fn lane1_event_view_readonly_query() {
    let archive = Arc::new(Archive::new(&Store::new()));
    let reg = DatasetRegistry::new();
    let master = Master::new(&archive, &reg);
    let pool = Pool::new(archive.clone(), &master, &reg);
    let ds = DatasetHandle(1);
    let at = Timestamp::from_micros(1000);
    let bar = Bar {
        instrument: InstrumentId(1),
        open: 1.0,
        high: 1.0,
        low: 1.0,
        close: 1.0,
        volume: 0.0,
        amount: 0.0,
        open_at: at,
        close_at: at,
        components: vec![TradePhase::Continuous],
        closed: true,
        mark: None,
    };
    pool.insert_events(
        ds,
        vec![(
            InstrumentId(1),
            vec![FeedEvent::Bar {
                bar,
                source: SourceId(1),
                mark: None,
            }],
        )],
    );
    let view = pool
        .event_view(
            &no_boundary(),
            &ds,
            &[InstrumentId(1)],
            Duration::from_micros(100),
            at,
            None,
        )
        .unwrap();
    assert_eq!(view.events[0].1.len(), 1);
    let view2 = pool
        .event_view(
            &no_boundary(),
            &ds,
            &[InstrumentId(1)],
            Duration::from_micros(100),
            at,
            None,
        )
        .unwrap();
    assert_eq!(view2.events[0].1.len(), 1);
}

#[test]
fn lane1_schema_map_unknown_column_hard_error() {
    let raw = RawBatch {
        source: SourceId(1),
        rows: RawRows::Text(vec![RawRow {
            fields: vec![
                (FieldName::new("1d:close"), "5.0".to_string()),
                (FieldName::new("bogus"), "1".to_string()),
            ],
        }]),
        received_at: Timestamp::from_civil_utc(2024, 1, 2, 10, 0, 0, 0).unwrap(),
        encoding_applied: true,
    };
    let map = SourceSchemaMap { entries: vec![] };
    let err = apply_schema_map(raw, &test_contract(), &map).unwrap_err();
    assert!(matches!(
        err,
        DataError::UnknownReference {
            kind: ReferenceKind::Field,
            ..
        }
    ));
}

#[test]
fn lane1_schema_map_unit_conversion_hard_error() {
    let raw = RawBatch {
        source: SourceId(1),
        rows: RawRows::Text(vec![RawRow {
            fields: vec![(FieldName::new("close"), "5.0".to_string())],
        }]),
        received_at: Timestamp::from_civil_utc(2024, 1, 2, 10, 0, 0, 0).unwrap(),
        encoding_applied: true,
    };
    let map = SourceSchemaMap {
        entries: vec![SchemaMapEntry {
            source_column: "close".to_string(),
            field: FieldName::new("1d:close"),
            dtype: FieldDType::Price,
            unit_from: Some("lot".to_string()),
            tz_from: None,
        }],
    };
    let err = apply_schema_map(raw, &test_contract(), &map).unwrap_err();
    assert!(matches!(err, DataError::Internal { .. }));
}

#[test]
fn lane1_gateway_cross_rule_high_ge_low() {
    let mut contract = test_contract();
    contract.fields = vec![
        FieldSpec {
            name: FieldName::new("1d:high"),
            dtype: FieldDType::Price,
            unit: "CNY".to_string(),
            range: None,
        },
        FieldSpec {
            name: FieldName::new("1d:low"),
            dtype: FieldDType::Price,
            unit: "CNY".to_string(),
            range: None,
        },
    ];
    contract.cross_rules = vec![CrossRule::HighGeLow];
    let raw = RawBatch {
        source: SourceId(1),
        rows: RawRows::Text(vec![RawRow {
            fields: vec![
                (FieldName::new("1d:high"), "9.0".to_string()),
                (FieldName::new("1d:low"), "10.0".to_string()),
            ],
        }]),
        received_at: Timestamp::from_civil_utc(2024, 1, 2, 10, 0, 0, 0).unwrap(),
        encoding_applied: true,
    };
    let outcome = Gateway::new().check(&raw, &contract, &trading_calendar());
    assert!(outcome.marks.iter().any(|m| m.rule == "cross.high_ge_low"));
}

#[test]
fn lane1_gateway_cross_rule_volume_implies_price() {
    let mut contract = test_contract();
    contract.fields = vec![
        FieldSpec {
            name: FieldName::new("1d:volume"),
            dtype: FieldDType::Volume,
            unit: "shares".to_string(),
            range: None,
        },
        FieldSpec {
            name: FieldName::new("1d:close"),
            dtype: FieldDType::Price,
            unit: "CNY".to_string(),
            range: None,
        },
    ];
    contract.cross_rules = vec![CrossRule::VolumeImpliesPrice];
    let raw = RawBatch {
        source: SourceId(1),
        rows: RawRows::Text(vec![RawRow {
            fields: vec![
                (FieldName::new("1d:volume"), "100".to_string()),
                (FieldName::new("1d:close"), "0".to_string()),
            ],
        }]),
        received_at: Timestamp::from_civil_utc(2024, 1, 2, 10, 0, 0, 0).unwrap(),
        encoding_applied: true,
    };
    let outcome = Gateway::new().check(&raw, &contract, &trading_calendar());
    assert!(
        outcome
            .marks
            .iter()
            .any(|m| m.rule == "cross.volume_implies_price")
    );
}

#[test]
fn lane1_unexplained_diff_blocks_source_switch() {
    let mut reg = DatasetRegistry::new();
    let ds = reg.register(test_descriptor("bars")).unwrap();
    let gateway = Gateway::new();
    let mut feed = Feed::new(&reg, &gateway);
    let src_a = SourceId(1);
    let src_b = SourceId(2);
    let fake_a = FakeSource {
        id: src_a,
        caps: vec![Capability::BatchPull],
        raw: Some(raw_batch(src_a, "5.0")),
    };
    let fake_b = FakeSource {
        id: src_b,
        caps: vec![Capability::BatchPull],
        raw: Some(raw_batch(src_b, "6.0")),
    };
    feed.register_source(Box::new(fake_a.clone())).unwrap();
    feed.register_source(Box::new(fake_b.clone())).unwrap();
    // cr-057beta: sync carries the Pool (row face); a full-market dataset
    // (symbol = None) never touches it — standalone pool for the signature.
    let store = Store::new();
    let archive = Arc::new(Archive::new(&store));
    let master = Master::new(&archive, &reg);
    let pool = Pool::new(archive.clone(), &master, &reg);
    feed.sync(&pool, &src_a, &ds, SyncMode::Incremental, None)
        .expect("source a");
    feed.sync(&pool, &src_b, &ds, SyncMode::Incremental, None)
        .expect("source b");
    let batch_a = fake_a.raw.unwrap();
    let batch_b = fake_b.raw.unwrap();
    assert!(feed.blocks_source_switch(&batch_a, &batch_b));
    assert!(!feed.blocks_source_switch(&batch_a, &batch_a));
}

#[test]
fn lane1_publish_is_atomic_no_half_written_bar() {
    let mut reg = DatasetRegistry::new();
    let gateway = Gateway::new();
    let mut feed = Feed::new(&reg, &gateway);
    let src = SourceId(1);
    let dataset = DatasetHandle(1);
    let mut desc = test_descriptor("bars");
    desc.contract = range_contract(0.0);
    reg.register(desc).unwrap();
    feed.register_source(Box::new(FakeSource {
        id: src,
        caps: vec![Capability::BatchPull],
        raw: Some(raw_batch(src, "100.0")),
    }))
    .unwrap();
    let before = feed.events.read().unwrap().len();
    // cr-057beta: sync carries the Pool (row face); the rejection path
    // errors before any pool use — standalone pool for the signature.
    let store = Store::new();
    let archive = Arc::new(Archive::new(&store));
    let master = Master::new(&archive, &reg);
    let pool = Pool::new(archive.clone(), &master, &reg);
    let result = feed.sync(&pool, &src, &dataset, SyncMode::Incremental, None);
    assert!(result.is_err(), "rejected batch must not publish");
    let after = feed.events.read().unwrap().len();
    assert_eq!(before, after, "zero events published on rejection");
    let replay = feed
        .replay(
            &no_boundary(),
            &dataset,
            DateRange::new(
                Date::from_civil(2024, 1, 1).unwrap(),
                Date::from_civil(2024, 12, 31).unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
    assert_eq!(replay.len(), 0);
}
#[test]
fn lane1_unclosed_bar_invisible_to_consumers() {
    let reg = DatasetRegistry::new();
    let gateway = Gateway::new();
    let feed = Feed::new(&reg, &gateway);
    let dataset = DatasetHandle(1);
    let at = Timestamp::from_civil_utc(2024, 1, 2, 10, 0, 0, 0).unwrap();
    let unclosed = Bar {
        instrument: InstrumentId(1),
        open: 1.0,
        high: 1.0,
        low: 1.0,
        close: 1.0,
        volume: 0.0,
        amount: 0.0,
        open_at: at,
        close_at: at,
        components: vec![TradePhase::Continuous],
        closed: false,
        mark: None,
    };
    feed.events.write().unwrap().push((
        dataset,
        FeedEvent::Bar {
            bar: unclosed,
            source: SourceId(1),
            mark: None,
        },
    ));
    let window = DateRange::new(
        Date::from_civil(2024, 1, 1).unwrap(),
        Date::from_civil(2024, 12, 31).unwrap(),
    )
    .unwrap();
    let replay = feed.replay(&no_boundary(), &dataset, window).unwrap();
    assert_eq!(replay.len(), 0, "unclosed bar must be invisible");
}
#[test]
#[should_panic(expected = "DEBT-038")]
fn lane1_unimplemented_calendar_changes() {
    let archive = Arc::new(Archive::new(&Store::new()));
    let svc = CalendarService::new(&archive);
    let _ = svc.changes("CN", Timestamp::from_micros(0));
}

#[test]
#[should_panic(expected = "DEBT-038")]
fn lane1_unimplemented_adjustment_disclosure_chain() {
    let archive = Arc::new(Archive::new(&Store::new()));
    let reg = DatasetRegistry::new();
    let master = Master::new(&archive, &reg);
    let adj = Adjustment::new(&archive, &master);
    let window = DateRange::new(
        Date::from_civil(2020, 1, 1).unwrap(),
        Date::from_civil(2020, 12, 31).unwrap(),
    )
    .unwrap();
    let _ = adj.disclosure_chain(&InstrumentId(1), window);
}

#[test]
#[should_panic(expected = "DEBT-038")]
fn lane1_unimplemented_registry_supply_changes() {
    let reg = DatasetRegistry::new();
    let _ = reg.supply_changes(Timestamp::from_micros(0));
}

#[test]
#[should_panic(expected = "DEBT-038")]
fn lane1_unimplemented_feed_input_view() {
    let reg = DatasetRegistry::new();
    let feed = Feed::new(&reg, &Gateway::new());
    let _ = feed.input_view(Timestamp::from_micros(0), None);
}

#[test]
#[should_panic(expected = "DEBT-038")]
fn lane1_unimplemented_feed_subscription_states() {
    let reg = DatasetRegistry::new();
    let feed = Feed::new(&reg, &Gateway::new());
    let _ = feed.subscription_states();
}

#[test]
#[should_panic(expected = "DEBT-038")]
fn lane1_unimplemented_master_submit_correction() {
    let archive = Arc::new(Archive::new(&Store::new()));
    let reg = DatasetRegistry::new();
    let master = Master::new(&archive, &reg);
    let req = CorrectionRequest {
        target: CorrectionTarget {
            kind: TargetKind::AdjustmentFactor,
            instrument: Some(InstrumentId(1)),
            key: "k".to_string(),
        },
        old_value: "1.0".to_string(),
        new_value: "2.0".to_string(),
        reason: "r".to_string(),
        evidence: "e".to_string(),
        applicant: "a".to_string(),
    };
    let _ = master.submit_correction(req);
}

// ------------------------------------------------------------------
// cr-050 T4: layout contract, lazy scan, Archive event face
// ------------------------------------------------------------------

fn tmp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("cr050_layout_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).ok();
    dir
}

#[test]
fn lane_layout_accepts_layout_variants() {
    use crate::storage::sources::validate_file_layout;
    // Per-symbol: YYYYMMDD/{symbol}/trades.parquet (real shape).
    let d1 = tmp_dir("l1_flat");
    let sym = d1.join("20251231/600731.SH");
    std::fs::create_dir_all(&sym).unwrap();
    std::fs::write(sym.join("trades.parquet"), b"x").unwrap();
    assert!(validate_file_layout(d1.to_str().unwrap(), SourceId(1)).is_ok());

    // Per-symbol: YYYY/MMDD/{symbol}/.
    let d2 = tmp_dir("l1_year");
    let sym2 = d2.join("2025/1231/600731.SH");
    std::fs::create_dir_all(&sym2).unwrap();
    std::fs::write(sym2.join("trades.parquet"), b"x").unwrap();
    assert!(validate_file_layout(d2.to_str().unwrap(), SourceId(2)).is_ok());

    // Daily-mixed: YYYY/YYYYMMDD.parquet (positional daily archive shape).
    let d3 = tmp_dir("l2_file");
    std::fs::create_dir_all(d3.join("2026")).unwrap();
    std::fs::write(d3.join("2026/20260105.parquet"), b"x").unwrap();
    assert!(validate_file_layout(d3.to_str().unwrap(), SourceId(3)).is_ok());

    // Daily-mixed: YYYYMMDD/ dir with mixed files.
    let d4 = tmp_dir("l2_dir");
    std::fs::create_dir_all(d4.join("20260105")).unwrap();
    std::fs::write(d4.join("20260105/market.parquet"), b"x").unwrap();
    assert!(validate_file_layout(d4.to_str().unwrap(), SourceId(4)).is_ok());

    for d in [&d1, &d2, &d3, &d4] {
        std::fs::remove_dir_all(d).ok();
    }
}

#[test]
fn lane_layout_rejects_unsupported() {
    use crate::storage::sources::validate_file_layout;
    // No date leaf.
    let d1 = tmp_dir("bad_noleaf");
    std::fs::create_dir_all(d1.join("random")).unwrap();
    assert!(matches!(
        validate_file_layout(d1.to_str().unwrap(), SourceId(5)),
        Err(DataError::UnsupportedLayout { .. })
    ));
    // Mixed layout shapes in one root.
    let d2 = tmp_dir("bad_mixed");
    let a = d2.join("20260101/SYM");
    std::fs::create_dir_all(&a).unwrap();
    std::fs::write(a.join("trades.parquet"), b"x").unwrap();
    std::fs::create_dir_all(d2.join("20260102")).unwrap();
    std::fs::write(d2.join("20260102/market.parquet"), b"x").unwrap();
    assert!(matches!(
        validate_file_layout(d2.to_str().unwrap(), SourceId(6)),
        Err(DataError::UnsupportedLayout { .. })
    ));
    for d in [&d1, &d2] {
        std::fs::remove_dir_all(d).ok();
    }
}

#[test]
fn lane_archive_tick_roundtrip() {
    // Small synthetic typed rows (test-construction input, DEBT-048
    // authorized): verifies clean_rows_to_trade_events -> append_events ->
    // event_stream round-trip without loading a full real tick file.
    let day0 = Timestamp::from_civil_utc(2025, 12, 31, 9, 30, 0, 0)
        .unwrap()
        .micros();
    let mk = |code: &str, price: f64, volume: f64, micros: f64| TypedCleanRow {
        instrument: Some(crate::storage::sources::stable_instrument_id(code)),
        values: vec![
            (FieldName::new("price"), TypedValue::Number(price)),
            (FieldName::new("volume"), TypedValue::Number(volume)),
            (FieldName::new("time"), TypedValue::Number(micros)),
            (FieldName::new("code"), TypedValue::Text(code.to_string())),
        ],
        missing: None,
    };
    let clean = CleanBatch {
        raw_version: test_version(DatasetHandle(7)),
        rows: CleanRows::Typed(vec![
            mk("000001.SZ", 10.5, 100.0, day0 as f64),
            mk("000001.SZ", 10.6, 200.0, (day0 + 1_000_000) as f64),
            mk("000001.SZ", 10.4, 50.0, (day0 + 2_000_000) as f64),
        ]),
        marks: vec![],
        verdict: Disposition::Pass,
    };
    let events = clean_rows_to_trade_events(&clean, SourceId(7), None).expect("trade events");
    assert_eq!(events.len(), 3);
    let mut prev = 0u64;
    for e in &events {
        let at = event_timestamp(e);
        assert!(at.micros() >= prev, "at non-decreasing");
        prev = at.micros();
    }
    // Roundtrip through the archive event face.
    let store = Store::new();
    let archive = Arc::new(Archive::new(&store));
    let ev_ds = DatasetHandle(8);
    let window = DateRange::new(
        Date::from_civil(2025, 12, 31).unwrap(),
        Date::from_civil(2025, 12, 31).unwrap(),
    )
    .unwrap();
    archive
        .append_events(&ev_ds, events.clone(), SourceId(7))
        .unwrap();
    let stream = archive
        .event_stream(&no_boundary(), &ev_ds, window)
        .unwrap();
    let mut got = 0usize;
    while stream.pop().is_some() {
        got += 1;
    }
    assert_eq!(got, events.len(), "roundtrip preserves event count");
}

#[test]
fn lane_event_stream_window_filtered_and_out_of_order() {
    let store = Store::new();
    let archive = Arc::new(Archive::new(&store));
    let ds = DatasetHandle(9);
    let window = DateRange::new(
        Date::from_civil(2025, 12, 31).unwrap(),
        Date::from_civil(2025, 12, 31).unwrap(),
    )
    .unwrap();
    let mk = |micros: u64| FeedEvent::Trade {
        tick: TradeTick {
            instrument: InstrumentId::new(1),
            price: 1.0,
            volume: 1.0,
            at: Timestamp::from_micros(micros),
            direction: DirectionCaliber(0),
            bust: false,
        },
        source: SourceId(1),
        mark: None,
    };
    let day0 = Timestamp::from_civil_utc(2025, 12, 30, 0, 0, 0, 0)
        .unwrap()
        .micros();
    // Out-of-order write -> append_events hard error (write side fixes
    // the order once, cr-050).
    assert!(matches!(
        archive.append_events(&ds, vec![mk(day0 + 300), mk(day0 + 100)], SourceId(1)),
        Err(DataError::Storage { .. })
    ));
    // Corrupt/tampered archive (bypasses the write-side check) ->
    // event_stream read-side order check hard error.
    let corrupt = serde_json::to_vec(&vec![mk(day0 + 300), mk(day0 + 100)]).unwrap();
    store
        .put(&format!("archive:{ds:?}:events:0"), corrupt)
        .unwrap();
    assert!(matches!(
        archive.event_stream(&no_boundary(), &ds, window),
        Err(DataError::Storage { .. })
    ));
    // In-order archive with window-outside events -> filtered stream.
    let ds2 = DatasetHandle(10);
    archive
        .append_events(
            &ds2,
            // 12-30 (outside window), 12-31 (inside), 01-01 (outside).
            vec![
                mk(day0),
                mk(day0 + 86_400_000_000),
                mk(day0 + 172_800_000_000),
            ],
            SourceId(1),
        )
        .unwrap();
    let stream = archive.event_stream(&no_boundary(), &ds2, window).unwrap();
    let mut inside = 0usize;
    while stream.pop().is_some() {
        inside += 1;
    }
    assert_eq!(inside, 1, "only the in-window event survives");
}

#[test]
fn lane_cr050_real_tick_archive_e2e() {
    use crate::storage::sources::{
        ParquetFileSource, raw_batch_to_quote_events, raw_batch_to_trade_events,
    };
    // cr-057beta batch 6: hard-fail gate (cr-057alpha T-6 discipline) —
    // a missing real root panics naming the anchor + the data source.
    let root = crate::testkit::require_tick_root("lane_cr050_real_tick_archive_e2e");
    let root = root.to_str().expect("tick root is utf-8");
    let window = DateRange::new(
        Date::from_civil(2025, 12, 31).unwrap(),
        Date::from_civil(2025, 12, 31).unwrap(),
    )
    .unwrap();
    // Golden: the same located file through the existing trade
    // converter (F-11 acceptance; same source id so `source` matches).
    let mut golden_src = ParquetFileSource::new(SourceId(1), root).with_symbol("600731.SH");
    let golden_raw = golden_src
        .pull_batch(&DatasetHandle(1), Some(window), None)
        .expect("golden pull");
    // Timezone policy B: ExchangeLocal wall clock is
    // rebased to true UTC via the market metadata channel; the golden uses
    // the same declared offset so the comparison stays bitwise.
    let cn_offset = market_utc_offset_micros("CN");
    let golden_trades = raw_batch_to_trade_events(&golden_raw, cn_offset).expect("golden trades");
    let golden_quotes = raw_batch_to_quote_events(&golden_raw, cn_offset).expect("golden quotes");
    assert!(
        !golden_trades.is_empty(),
        "real tick file must yield trades"
    );
    assert!(
        !golden_quotes.is_empty(),
        "real snapshot file must yield quotes"
    );
    // cr-051: the archived stream merges both faces in non-decreasing
    // order (stable k-way merge, mirroring Feed::sync).
    let mut golden = Vec::with_capacity(golden_trades.len() + golden_quotes.len());
    let (mut ti, mut qi) = (0usize, 0usize);
    while ti < golden_trades.len() || qi < golden_quotes.len() {
        let take_trade = match (golden_trades.get(ti), golden_quotes.get(qi)) {
            (Some(t), Some(q)) => event_timestamp(t).micros() <= event_timestamp(q).micros(),
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (None, None) => unreachable!(),
        };
        if take_trade {
            golden.push(golden_trades[ti].clone());
            ti += 1;
        } else {
            golden.push(golden_quotes[qi].clone());
            qi += 1;
        }
    }
    // CN sessions stay on the same UTC day (01:15-07:00 UTC), so
    // `at.date() == trade date` holds under true UTC.
    let day = Date::from_civil(2025, 12, 31).unwrap();
    assert!(
        golden.iter().all(|e| event_timestamp(e).date() == day),
        "true-UTC rebasing must keep CN ticks on their trade date"
    );
    // DEBT-038 G3: every instrument resolves from the partition symbol
    // (path), never from `trade_code` (a cancel marker).
    let want_instrument = crate::storage::sources::stable_instrument_id("600731.SH");
    assert!(
        golden.iter().all(|e| match e {
            FeedEvent::Trade { tick, .. } => tick.instrument == want_instrument,
            FeedEvent::Quote { snap, .. } => snap.instrument == want_instrument,
            _ => false,
        }),
        "instrument must come from the partition symbol"
    );

    // Contract declares the real tick + snapshot file columns (side:int8
    // is not projected by the reader; list<int64> level columns arrive
    // pre-destructured as bid/ask_price_vol_1..10, cr-051 F-7);
    // trade_code/symbol/event_kind are declared Text fields.
    let level_field = |side: &str, kind: &str, i: usize| FieldSpec {
        name: FieldName::new(format!("{side}_{kind}s_{i}")),
        dtype: if kind == "price" {
            FieldDType::Price
        } else {
            FieldDType::Volume
        },
        unit: if kind == "price" {
            "1e-4 CNY".to_string()
        } else {
            "shares".to_string()
        },
        range: None,
    };
    let mut snapshot_fields = vec![
        FieldSpec {
            name: FieldName::new("amount"),
            dtype: FieldDType::Amount,
            unit: "CNY".to_string(),
            range: None,
        },
        FieldSpec {
            name: FieldName::new("high"),
            dtype: FieldDType::Price,
            unit: "1e-4 CNY".to_string(),
            range: None,
        },
        FieldSpec {
            name: FieldName::new("low"),
            dtype: FieldDType::Price,
            unit: "1e-4 CNY".to_string(),
            range: None,
        },
        FieldSpec {
            name: FieldName::new("open"),
            dtype: FieldDType::Price,
            unit: "1e-4 CNY".to_string(),
            range: None,
        },
        FieldSpec {
            name: FieldName::new("prev_close"),
            dtype: FieldDType::Price,
            unit: "1e-4 CNY".to_string(),
            range: None,
        },
        FieldSpec {
            name: FieldName::new("event_kind"),
            dtype: FieldDType::Text,
            unit: "kind".to_string(),
            range: None,
        },
    ];
    for i in 1..=10 {
        for side in ["bid", "ask"] {
            snapshot_fields.push(level_field(side, "price", i));
            snapshot_fields.push(level_field(side, "vol", i));
        }
    }
    let mut tick_contract = DataContract {
        fields: vec![
            FieldSpec {
                name: FieldName::new("time_ms"),
                dtype: FieldDType::Count,
                unit: "ms".to_string(),
                range: None,
            },
            FieldSpec {
                name: FieldName::new("price"),
                dtype: FieldDType::Price,
                unit: "1e-4 CNY".to_string(),
                range: None,
            },
            FieldSpec {
                name: FieldName::new("volume"),
                dtype: FieldDType::Volume,
                unit: "shares".to_string(),
                range: None,
            },
            FieldSpec {
                name: FieldName::new("trade_id"),
                dtype: FieldDType::Count,
                unit: "id".to_string(),
                range: None,
            },
            FieldSpec {
                name: FieldName::new("trade_code"),
                dtype: FieldDType::Text,
                unit: "code".to_string(),
                range: None,
            },
            FieldSpec {
                name: FieldName::new("trade_date"),
                dtype: FieldDType::Count,
                unit: "yyyymmdd".to_string(),
                range: None,
            },
            FieldSpec {
                name: FieldName::new("symbol"),
                dtype: FieldDType::Text,
                unit: "code".to_string(),
                range: None,
            },
        ],
        ..test_contract()
    };
    tick_contract.fields.extend(snapshot_fields);
    // Full flow: register -> sync (gateway + archive append) -> replay.
    let store = Store::new();
    let archive = Archive::new(&store);
    let mut reg = DatasetRegistry::new();
    let mut desc = test_descriptor("tick-600731.SH");
    // ExchangeLocal zone: sync rebases tick wall-clock times to true UTC
    // via the market metadata channel (timezone ruling B). Price caliber
    // stays raw (G1 policy: store/compute integers,
    // normalize once at the consumer boundary).
    tick_contract.timestamp.zone = ZoneBasis::ExchangeLocal;
    desc.contract = tick_contract;
    let ds = reg.register(desc).unwrap();
    // Isolation control: a second symbol-bound dataset that never syncs.
    let mut desc2 = test_descriptor("tick-000001.SZ");
    let ds2 = reg.register(desc2).unwrap();
    let gateway = Gateway::new();
    let mut feed = Feed::new(&reg, &gateway).with_archive(archive);
    let src_id = feed
        .register_source(Box::new(
            ParquetFileSource::new(SourceId(1), root).with_symbol("600731.SH"),
        ))
        .unwrap();
    // cr-057beta: sync carries the Pool (row face); the tick face does not
    // load rows, so the pool is signature plumbing here (built off the
    // feed's own archive, same wiring as the stitch tests).
    let archive = feed.archive_arc().unwrap();
    let master = Master::new(&archive, &reg);
    let pool = Pool::new(archive.clone(), &master, &reg);
    feed.sync(&pool, &src_id, &ds, SyncMode::FullBaseline, Some(window))
        .expect("sync");

    let drain = |s: FeedStream| {
        let mut v = Vec::new();
        while let Some(e) = s.pop() {
            v.push(e);
        }
        v
    };
    let first = drain(feed.replay(&no_boundary(), &ds, window).expect("replay"));
    assert_eq!(
        first.len(),
        golden.len(),
        "replay event count == golden source row count"
    );
    assert_eq!(first, golden, "replay events bitwise-equal to golden");
    // Idempotent replay: same (dataset, window) twice -> identical.
    let second = drain(
        feed.replay(&no_boundary(), &ds, window)
            .expect("replay again"),
    );
    assert_eq!(first, second, "idempotent replay");
    // Dataset isolation: the unsynced dataset yields nothing.
    assert!(
        drain(
            feed.replay(&no_boundary(), &ds2, window)
                .expect("replay ds2")
        )
        .is_empty(),
        "zero cross-dataset leakage"
    );
    // Window outside the archived day -> empty stream (0 events legal).
    let outside = DateRange::new(
        Date::from_civil(2025, 12, 30).unwrap(),
        Date::from_civil(2025, 12, 30).unwrap(),
    )
    .unwrap();
    assert!(
        drain(
            feed.replay(&no_boundary(), &ds, outside)
                .expect("replay outside")
        )
        .is_empty(),
        "window-outside events never reach the stream"
    );
}

// ---------------------------------------------------------------------------
// cr-055 T2: three-lane visibility dispatch + query-point composition rule
// ---------------------------------------------------------------------------

/// Research ctx at an Instant cutoff (generation 0 — these tests exercise
/// the data-layer dispatch directly, bypassing the lab's set_cutoff).
fn research_at(ts: Timestamp) -> VisibilityCtx {
    VisibilityCtx::Research(alfars_core::time::ResearchCtx::new(
        alfars_core::time::ResearchCutoff::at(ts),
        0,
    ))
}

/// Research ctx at a Date cutoff (cr-053 day-granularity semantics).
fn research_on(date: Date) -> VisibilityCtx {
    VisibilityCtx::Research(alfars_core::time::ResearchCtx::new(
        alfars_core::time::ResearchCutoff::on(TradingDate::from_days(date.days() as u64)),
        0,
    ))
}

/// Pseudo-prod ctx with the given water level (lane-entry construction).
fn pseudo_prod_at(water: Timestamp) -> VisibilityCtx {
    VisibilityCtx::PseudoProd(alfars_core::time::PseudoProdCtx::starting_at(water))
}

fn civil(y: i32, mo: u8, d: u8, h: u8, mi: u8) -> Timestamp {
    Timestamp::from_civil_utc(y, mo, d, h, mi, 0, 0).unwrap()
}

/// Pool fixture: two day-keyed rows (2024-01-02 close=1.0, 2024-01-03
/// close=2.0) and one member — the dispatch tests only vary the ctx.
/// cr-057beta: the Pool holds an `Arc<Archive>` share (no borrow).
fn two_day_pool(
    archive: &Arc<Archive>,
) -> (
    Pool,
    DatasetRegistry,
    std::collections::BTreeMap<u64, String>,
    DatasetHandle,
) {
    let mut reg = DatasetRegistry::new();
    let ds = reg.register(panel_descriptor("bars", "000001.SZ")).unwrap();
    let master = Master::new(archive, &reg);
    let pool = Pool::new(archive.clone(), &master, &reg);
    let version = archive.append(clean_batch(ds, Vec::new())).unwrap();
    pool.publish_snapshot(
        &PoolContract {
            base: PoolBase::AllListed,
            include_delisted: true,
            permission_floor: Permission::Full,
            mask_fingerprint: None,
        },
        Timestamp::from_micros(0),
        vec![InstrumentId(1)],
        version,
    )
    .unwrap();
    pool.insert_row(
        ds,
        Date::from_civil(2024, 1, 2).unwrap(),
        sy(),
        vec![(FieldName::new("1d:close"), 1.0)],
        vec![],
    );
    pool.insert_row(
        ds,
        Date::from_civil(2024, 1, 3).unwrap(),
        sy(),
        vec![(FieldName::new("1d:close"), 2.0)],
        vec![],
    );
    let symbol_ids = [(InstrumentId(1).as_u64(), "000001.SZ".to_string())]
        .into_iter()
        .collect();
    (pool, reg, symbol_ids, ds)
}

fn wide_window() -> DateRange {
    DateRange::new(
        Date::from_civil(2024, 1, 1).unwrap(),
        Date::from_civil(2024, 12, 31).unwrap(),
    )
    .unwrap()
}

fn two_day_bound_calendar() -> BoundCalendar {
    let mut facts = trading_calendar();
    facts.days.push(CalendarDay {
        date: Date::from_civil(2024, 1, 3).unwrap(),
        sessions: vec![
            (
                Timestamp::from_civil_utc(2024, 1, 3, 1, 30, 0, 0).unwrap(),
                Timestamp::from_civil_utc(2024, 1, 3, 3, 30, 0, 0).unwrap(),
            ),
            (
                Timestamp::from_civil_utc(2024, 1, 3, 5, 0, 0, 0).unwrap(),
                Timestamp::from_civil_utc(2024, 1, 3, 7, 0, 0, 0).unwrap(),
            ),
        ],
        tags: vec![],
    });
    bound_calendar(facts)
}

#[test]
fn lane1_visibility_slice_dispatch() {
    let archive = Arc::new(Archive::new(&Store::new()));
    let (pool, _registry, _symbol_ids, ds) = two_day_pool(&archive);
    let cols = [FieldName::new("1d:close")];
    let day1 = TradingDate::from_days(Date::from_civil(2024, 1, 2).unwrap().days() as u64);
    let day2 = TradingDate::from_days(Date::from_civil(2024, 1, 3).unwrap().days() as u64);
    // Research Date cutoff on day1: only day1 admitted.
    let s = pool
        .slice(
            &research_on(Date::from_civil(2024, 1, 2).unwrap()),
            &ds,
            sy(),
            wide_window(),
            &cols,
        )
        .unwrap();
    assert_eq!(s.rows, vec![day1]);
    // Research Instant cutoff at day2 00:00 (cr-053 last-decidable-instant
    // ruling): day2's final instant is past the bound — only day1 admitted.
    let s = pool
        .slice(
            &research_at(civil(2024, 1, 3, 0, 0)),
            &ds,
            sy(),
            wide_window(),
            &cols,
        )
        .unwrap();
    assert_eq!(s.rows, vec![day1]);
    // PseudoProd water mid-day2 (cr-057): the water's own day row is NOT
    // visible (`td.date() < water.date()`) — only day1 admitted.
    let s = pool
        .slice(
            &pseudo_prod_at(civil(2024, 1, 3, 12, 0)),
            &ds,
            sy(),
            wide_window(),
            &cols,
        )
        .unwrap();
    assert_eq!(s.rows, vec![day1]);
    // PseudoProd water mid-day1 (cr-057): day1 is the water's own day —
    // invisible; no day row admitted.
    let s = pool
        .slice(
            &pseudo_prod_at(civil(2024, 1, 2, 12, 0)),
            &ds,
            sy(),
            wide_window(),
            &cols,
        )
        .unwrap();
    assert!(s.rows.is_empty(), "water-day row not visible (cr-057)");
    // Prod: no research boundary — both days (pointwise equivalent).
    let s = pool
        .slice(&no_boundary(), &ds, sy(), wide_window(), &cols)
        .unwrap();
    assert_eq!(s.rows, vec![day1, day2]);
}

#[test]
fn lane1_visibility_panel_dispatch() {
    let archive = Arc::new(Archive::new(&Store::new()));
    let (pool, registry, symbol_ids, ds) = two_day_pool(&archive);
    let calendar = two_day_bound_calendar();
    let spec = |window, as_of| {
        PanelSpec::try_new(
            &registry,
            &symbol_ids,
            "CN".to_string(),
            vec![PanelInput::new(
                ds,
                InstrumentId(1),
                vec![FieldName::new("close")],
            )],
            vec![FieldName::new("close")],
            window,
            as_of,
            Frequency::D1,
            None,
            Usage::Research,
            PanelPriceBasis::Raw,
        )
        .unwrap()
    };
    let day1_close = Timestamp::from_civil_utc(2024, 1, 2, 15, 0, 0, 0).unwrap();
    let day1_window = DateRange::new(
        Date::from_civil(2024, 1, 1).unwrap(),
        Date::from_civil(2024, 1, 2).unwrap(),
    )
    .unwrap();
    let research = pool
        .panel(
            &research_on(Date::from_civil(2024, 1, 2).unwrap()),
            &calendar,
            &spec(day1_window, day1_close),
        )
        .unwrap();
    assert_eq!(research.dates().len(), 1, "research cutoff drops day2");
    let pp = pool
        .panel(
            &pseudo_prod_at(civil(2024, 1, 3, 12, 0)),
            &calendar,
            &spec(day1_window, day1_close),
        )
        .unwrap();
    assert_eq!(
        pp.dates().len(),
        1,
        "water mid-day2: the water's own day row is not visible (cr-057)"
    );
    let prod = pool
        .panel(
            &no_boundary(),
            &calendar,
            &spec(
                DateRange::new(
                    Date::from_civil(2024, 1, 1).unwrap(),
                    Date::from_civil(2024, 1, 3).unwrap(),
                )
                .unwrap(),
                Timestamp::from_civil_utc(2024, 1, 3, 15, 0, 0, 0).unwrap(),
            ),
        )
        .unwrap();
    assert_eq!(prod.dates().len(), 2, "prod has no research boundary");
}

#[test]
fn lane1_visibility_snapshot_query_point() {
    let archive = Arc::new(Archive::new(&Store::new()));
    let (pool, _registry, _symbol_ids, _ds) = two_day_pool(&archive);
    let contract = PoolContract {
        base: PoolBase::AllListed,
        include_delisted: true,
        permission_floor: Permission::Full,
        mask_fingerprint: None,
    };
    // Research Instant cutoff at 50 (strict): query point 100 → explicit
    // Err (no silent clamp); 49 → Ok.
    let rc = research_at(Timestamp::from_micros(50));
    assert!(matches!(
        pool.snapshot(&rc, Timestamp::from_micros(100), &contract),
        Err(DataError::VisibilityBreach { .. })
    ));
    assert!(
        pool.snapshot(&rc, Timestamp::from_micros(49), &contract)
            .is_ok()
    );
    // PseudoProd water at 100 (inclusive): 100 → Ok; 101 → Err.
    let pp = pseudo_prod_at(Timestamp::from_micros(100));
    assert!(
        pool.snapshot(&pp, Timestamp::from_micros(100), &contract)
            .is_ok()
    );
    assert!(matches!(
        pool.snapshot(&pp, Timestamp::from_micros(101), &contract),
        Err(DataError::VisibilityBreach { .. })
    ));
    // Prod: no data-layer upper bound (the "asking the future" ruling is
    // the consumer/assembly-side duty — the data layer holds no clock).
    assert!(
        pool.snapshot(&no_boundary(), Timestamp::from_micros(100), &contract)
            .is_ok()
    );
}

#[test]
fn lane1_visibility_event_view_query_point() {
    let archive = Arc::new(Archive::new(&Store::new()));
    let reg = DatasetRegistry::new();
    let master = Master::new(&archive, &reg);
    let pool = Pool::new(archive.clone(), &master, &reg);
    let ds = DatasetHandle(1);
    let at = Timestamp::from_micros(1000);
    let bar = Bar {
        instrument: InstrumentId(1),
        open: 1.0,
        high: 1.0,
        low: 1.0,
        close: 1.0,
        volume: 0.0,
        amount: 0.0,
        open_at: at,
        close_at: at,
        components: vec![TradePhase::Continuous],
        closed: true,
        mark: None,
    };
    pool.insert_events(
        ds,
        vec![(
            InstrumentId(1),
            vec![FeedEvent::Bar {
                bar,
                source: SourceId(1),
                mark: None,
            }],
        )],
    );
    // Query point beyond the research cutoff → explicit Err.
    let rc = research_at(Timestamp::from_micros(500));
    assert!(matches!(
        pool.event_view(
            &rc,
            &ds,
            &[InstrumentId(1)],
            Duration::from_micros(100),
            at,
            None
        ),
        Err(DataError::VisibilityBreach { .. })
    ));
    // Within the bound → the row filter behaves as before.
    let rc = research_at(Timestamp::from_micros(2000));
    let view = pool
        .event_view(
            &rc,
            &ds,
            &[InstrumentId(1)],
            Duration::from_micros(100),
            at,
            None,
        )
        .unwrap();
    assert_eq!(view.events[0].1.len(), 1);
}

#[test]
fn lane1_visibility_facts_dispatch_and_query_point() {
    let archive = Arc::new(Archive::new(&Store::new()));
    let mut reg = DatasetRegistry::new();
    let ds = reg
        .register(test_descriptor_pit("macro-gdp", PitRule::EarliestKnowable))
        .unwrap();
    let pit = Pit::new(&archive, &reg);
    pit.insert_fact(dated_fact(ds, DisclosureStage::Final, 1, 100));
    // PseudoProd water 150: as_of 150 (inclusive) → the fact is visible;
    // as_of 200 → explicit Err.
    let pp = pseudo_prod_at(Timestamp::from_micros(150));
    assert_eq!(
        pit.facts(&pp, &ds, Timestamp::from_micros(150))
            .unwrap()
            .len(),
        1
    );
    assert!(matches!(
        pit.facts(&pp, &ds, Timestamp::from_micros(200)),
        Err(DataError::VisibilityBreach { .. })
    ));
    // Research Instant cutoff 150 (strict): as_of 150 → Err; as_of 100 →
    // Ok and the knowable_at ≤ as_of row filter behaves as before.
    let rc = research_at(Timestamp::from_micros(150));
    assert!(matches!(
        pit.facts(&rc, &ds, Timestamp::from_micros(150)),
        Err(DataError::VisibilityBreach { .. })
    ));
    assert_eq!(
        pit.facts(&rc, &ds, Timestamp::from_micros(100))
            .unwrap()
            .len(),
        1
    );
    // Prod: no boundary.
    assert_eq!(
        pit.facts(&no_boundary(), &ds, Timestamp::from_micros(200))
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn lane1_visibility_event_stream_dispatch() {
    let store = Store::new();
    let archive = Arc::new(Archive::new(&store));
    let ds = DatasetHandle(20);
    let window = DateRange::new(
        Date::from_civil(1970, 1, 1).unwrap(),
        Date::from_civil(1970, 1, 2).unwrap(),
    )
    .unwrap();
    let mk = |micros: u64| FeedEvent::Trade {
        tick: TradeTick {
            instrument: InstrumentId::new(1),
            price: 1.0,
            volume: 1.0,
            at: Timestamp::from_micros(micros),
            direction: DirectionCaliber(0),
            bust: false,
        },
        source: SourceId(1),
        mark: None,
    };
    archive
        .append_events(&ds, vec![mk(100), mk(200), mk(300)], SourceId(1))
        .unwrap();
    let count = |ctx: &VisibilityCtx| {
        let stream = archive.event_stream(ctx, &ds, window).unwrap();
        let mut n = 0;
        while stream.pop().is_some() {
            n += 1;
        }
        n
    };
    // PseudoProd water 200 (inclusive): events at 100/200 visible, 300 not.
    assert_eq!(count(&pseudo_prod_at(Timestamp::from_micros(200))), 2);
    // Research Instant cutoff 200 (strict): only the 100 event visible.
    assert_eq!(count(&research_at(Timestamp::from_micros(200))), 1);
    // Prod: all three.
    assert_eq!(count(&no_boundary()), 3);
}

#[test]
fn lane1_visibility_replay_dispatch_memory_branch() {
    // The replay memory fallback applies the same mechanical filter as the
    // archive branch (supply chain carries the ctx end to end). Archive-
    // branch coverage = the lane6 real-tick smokes (cr-055 review N-4:
    // this test intentionally exercises the memory branch only).
    let reg = DatasetRegistry::new();
    let gateway = Gateway::new();
    let feed = Feed::new(&reg, &gateway);
    let ds = DatasetHandle(21);
    let mk = |micros: u64| {
        (
            ds,
            FeedEvent::Trade {
                tick: TradeTick {
                    instrument: InstrumentId::new(1),
                    price: 1.0,
                    volume: 1.0,
                    at: Timestamp::from_micros(micros),
                    direction: DirectionCaliber(0),
                    bust: false,
                },
                source: SourceId(1),
                mark: None,
            },
        )
    };
    let day = 86_400_000_000u64;
    feed.events
        .write()
        .unwrap()
        .extend(vec![mk(day + 100), mk(day + 200), mk(day + 300)]);
    let window = DateRange::new(
        Date::from_civil(1970, 1, 2).unwrap(),
        Date::from_civil(1970, 1, 2).unwrap(),
    )
    .unwrap();
    let count = |ctx: &VisibilityCtx| {
        let stream = feed.replay(ctx, &ds, window).unwrap();
        let mut n = 0;
        while stream.pop().is_some() {
            n += 1;
        }
        n
    };
    assert_eq!(count(&pseudo_prod_at(Timestamp::from_micros(day + 200))), 2);
    assert_eq!(count(&no_boundary()), 3);
}

#[test]
fn lane1_visibility_lane_equivalence_same_query_code() {
    // cr-055 lane equivalence: the SAME query code runs under Research and
    // PseudoProd ctx — the behavioral difference comes only from the
    // visible data range; under equal visible bounds the lanes agree.
    let archive = Arc::new(Archive::new(&Store::new()));
    let (pool, _registry, _symbol_ids, ds) = two_day_pool(&archive);
    let cols = [FieldName::new("1d:close")];
    let query = |ctx: &VisibilityCtx| {
        pool.slice(ctx, &ds, sy(), wide_window(), &cols)
            .unwrap()
            .rows
            .len()
    };
    // Different bounds → difference is exactly the visible range.
    assert_eq!(
        query(&research_on(Date::from_civil(2024, 1, 2).unwrap())),
        1
    );
    // cr-057: water mid-day2 — the water's own day row is not visible.
    assert_eq!(query(&pseudo_prod_at(civil(2024, 1, 3, 12, 0))), 1);
    // Equal visible bounds (cr-057 lane-equivalence mapping:
    // `ResearchCutoff::on(D)` ↔ `PseudoProd water ≥ D+1 00:00 UTC` — both
    // sides admit day rows ≤ 2024-01-03) → identical results.
    assert_eq!(
        query(&research_on(Date::from_civil(2024, 1, 3).unwrap())),
        query(&pseudo_prod_at(civil(2024, 1, 4, 0, 0))),
    );
}

// ---------------------------------------------------------------------------
// cr-057 adjustment factor PIT + usage dispatch (spec §3.5/I-41; algo A-04)
// ---------------------------------------------------------------------------

/// Pinned fixture knowable_at construction rule (cr-057): the ex day
/// 00:00 UTC of the factor's own date (conservative same-day value).
fn knowable_at_ex_day(date: Date) -> Timestamp {
    Timestamp::from_micros(date.days() as u64 * 86_400_000_000)
}

/// Adjustment fixture with the three June-2024 ex days registered.
fn three_day_adjustment() -> (Adjustment, InstrumentId, Date, Date, Date) {
    let archive = Arc::new(Archive::new(&Store::new()));
    let reg = DatasetRegistry::new();
    let master = Master::new(&archive, &reg);
    let adj = Adjustment::new(&archive, &master);
    let id = InstrumentId(1);
    let d1 = Date::from_civil(2024, 6, 12).unwrap();
    let d2 = Date::from_civil(2024, 6, 13).unwrap();
    let d3 = Date::from_civil(2024, 6, 14).unwrap();
    for (d, f) in [(d1, 1.0), (d2, 0.9), (d3, 0.8)] {
        adj.insert_factor(id, d, f, knowable_at_ex_day(d));
    }
    (adj, id, d1, d2, d3)
}

#[test]
fn lane1_factor_series_visibility_dispatch() {
    let (adj, id, d1, d2, d3) = three_day_adjustment();
    // Research cutoff on d2 with window landing d2: this branch pins the
    // window × cutoff combination (the window ends at the cutoff day, so
    // the delivery set is the joint product of window filtering and the
    // landing-day admission) — the knowable_at mechanical filter itself is
    // locked separately by lane1_factor_knowable_at_filter{,_pseudo_prod}.
    let series = adj
        .factor_series(
            &research_on(d2),
            &id,
            DateRange::new(d1, d2).unwrap(),
            Usage::Research,
        )
        .unwrap();
    assert_eq!(series.factors.len(), 2, "window x cutoff combination");
    // PseudoProd water mid-d3, window.end = d3 = the water's own day →
    // explicit Err (cr-057 day-row rule applied to the landing day).
    assert!(matches!(
        adj.factor_series(
            &pseudo_prod_at(civil(2024, 6, 14, 12, 0)),
            &id,
            DateRange::new(d1, d3).unwrap(),
            Usage::Research,
        ),
        Err(DataError::VisibilityBreach { .. })
    ));
    // PseudoProd water ≥ d3+1 00:00 UTC: d3 fully below the water — all
    // three delivered.
    let series = adj
        .factor_series(
            &pseudo_prod_at(civil(2024, 6, 15, 0, 0)),
            &id,
            DateRange::new(d1, d3).unwrap(),
            Usage::Research,
        )
        .unwrap();
    assert_eq!(series.factors.len(), 3, "water past d3 admits all");
    // Prod: no boundary — all three.
    let series = adj
        .factor_series(
            &no_boundary(),
            &id,
            DateRange::new(d1, d3).unwrap(),
            Usage::Research,
        )
        .unwrap();
    assert_eq!(series.factors.len(), 3, "prod has no research boundary");
}

#[test]
fn lane1_factor_series_window_end_beyond_ctx_err() {
    let (adj, id, d1, d2, d3) = three_day_adjustment();
    // Research cutoff on d2 with window.end = d3 → explicit Err (fail-closed,
    // never a silent truncation to d2).
    assert!(matches!(
        adj.factor_series(
            &research_on(d2),
            &id,
            DateRange::new(d1, d3).unwrap(),
            Usage::Research,
        ),
        Err(DataError::VisibilityBreach { .. })
    ));
    // PseudoProd water mid-d3 with window.end = d3 (the water's own day) →
    // explicit Err.
    assert!(matches!(
        adj.factor_series(
            &pseudo_prod_at(civil(2024, 6, 14, 12, 0)),
            &id,
            DateRange::new(d1, d3).unwrap(),
            Usage::Research,
        ),
        Err(DataError::VisibilityBreach { .. })
    ));
}

#[test]
fn lane1_factor_knowable_at_filter() {
    let archive = Arc::new(Archive::new(&Store::new()));
    let reg = DatasetRegistry::new();
    let master = Master::new(&archive, &reg);
    let adj = Adjustment::new(&archive, &master);
    let id = InstrumentId(1);
    let d = Date::from_civil(2024, 6, 14).unwrap();
    let d_next = Date::from_civil(2024, 6, 15).unwrap();
    // Ex day 2024-06-14, announced only at 2024-06-15 00:00 UTC.
    adj.insert_factor(id, d, 0.8, civil(2024, 6, 15, 0, 0));
    let window = DateRange::new(d, d).unwrap();
    // Research cutoff on the ex day: ex day ≤ cutoff but knowable_at >
    // cutoff → the factor is NOT visible.
    let series = adj
        .factor_series(&research_on(d), &id, window, Usage::Research)
        .unwrap();
    assert!(
        series.factors.is_empty(),
        "knowable_at beyond the cutoff is filtered"
    );
    // Research cutoff on the next day: knowable_at ≤ cutoff → visible.
    let series = adj
        .factor_series(&research_on(d_next), &id, window, Usage::Research)
        .unwrap();
    assert_eq!(series.factors.len(), 1);
    assert_eq!(series.factors[0].factor, 0.8);
}

#[test]
fn lane1_factor_merge_amended_latest_wins() {
    let archive = Arc::new(Archive::new(&Store::new()));
    let reg = DatasetRegistry::new();
    let master = Master::new(&archive, &reg);
    let adj = Adjustment::new(&archive, &master);
    let id = InstrumentId(1);
    let d = Date::from_civil(2024, 6, 14).unwrap();
    // Amended announcement: two knowable_at versions of the same
    // (instrument, date) — the latest knowable_at wins.
    adj.insert_factor(id, d, 0.9, civil(2024, 6, 10, 9, 0));
    adj.insert_factor(id, d, 0.8, civil(2024, 6, 12, 9, 0));
    let series = adj
        .factor_series(
            &no_boundary(),
            &id,
            DateRange::new(d, d).unwrap(),
            Usage::Research,
        )
        .unwrap();
    assert_eq!(series.factors.len(), 1);
    assert_eq!(series.factors[0].factor, 0.8, "amended latest wins");
    assert_eq!(series.factors[0].knowable_at, civil(2024, 6, 12, 9, 0));
}

#[test]
fn lane1_factor_merge_tie_err() {
    let archive = Arc::new(Archive::new(&Store::new()));
    let reg = DatasetRegistry::new();
    let master = Master::new(&archive, &reg);
    let adj = Adjustment::new(&archive, &master);
    let id = InstrumentId(1);
    let d = Date::from_civil(2024, 6, 14).unwrap();
    // Same (instrument, date) with a tied knowable_at → explicit Err
    // (transitional fail-closed, DEBT-035).
    adj.insert_factor(id, d, 0.9, civil(2024, 6, 10, 9, 0));
    adj.insert_factor(id, d, 0.8, civil(2024, 6, 10, 9, 0));
    assert!(matches!(
        adj.factor_series(
            &no_boundary(),
            &id,
            DateRange::new(d, d).unwrap(),
            Usage::Research,
        ),
        Err(DataError::Internal { .. })
    ));
}

#[test]
fn lane1_factor_execution_unit_factors() {
    let (adj, id, d1, d2, _d3) = three_day_adjustment();
    let window = DateRange::new(d1, d2).unwrap();
    // Execution usage: the same merged date set, factors mechanically
    // dispatched to 1.0, knowable_at retained.
    let exec = adj
        .factor_series(&research_on(d2), &id, window, Usage::Execution)
        .unwrap();
    assert_eq!(exec.factors.len(), 2);
    assert!(
        exec.factors.iter().all(|p| p.factor == 1.0),
        "execution = unit-factor sequence"
    );
    assert_eq!(exec.factors[1].knowable_at, knowable_at_ex_day(d2));
    // Research usage: the true factors.
    let research = adj
        .factor_series(&research_on(d2), &id, window, Usage::Research)
        .unwrap();
    assert_eq!(research.factors[1].factor, 0.9, "research = true factors");
}

#[test]
fn lane1_reference_price_beyond_ctx_err() {
    let archive = Arc::new(Archive::new(&Store::new()));
    let reg = DatasetRegistry::new();
    let master = Master::new(&archive, &reg);
    let adj = Adjustment::new(&archive, &master);
    let id = InstrumentId(1);
    let d = Date::from_civil(2024, 6, 14).unwrap();
    let d_prev = Date::from_civil(2024, 6, 13).unwrap();
    adj.insert_reference_price(id, d, 9.0);
    // date beyond the ctx (Research cutoff on d_prev, asking d) → explicit
    // Err — signature-level distinct from `Ok(None)`.
    assert!(matches!(
        adj.reference_price(&research_on(d_prev), &id, d),
        Err(DataError::VisibilityBreach { .. })
    ));
    // PseudoProd water mid-d, asking the water's own day → explicit Err.
    assert!(matches!(
        adj.reference_price(&pseudo_prod_at(civil(2024, 6, 14, 12, 0)), &id, d),
        Err(DataError::VisibilityBreach { .. })
    ));
    // Within the ctx, genuinely no price that day → Ok(None).
    assert_eq!(
        adj.reference_price(&research_on(d), &id, d_prev).unwrap(),
        None
    );
    // Within the ctx, priced → Ok(Some).
    assert_eq!(
        adj.reference_price(&research_on(d), &id, d).unwrap(),
        Some(9.0)
    );
}

#[test]
fn lane1_factor_knowable_at_filter_pseudo_prod() {
    // cr-057: the knowable_at mechanical filter executes on the PseudoProd
    // lane too — water ≥ D+1 00:00 UTC admits the day row (landing), but a
    // factor whose knowable_at > water stays invisible.
    let archive = Arc::new(Archive::new(&Store::new()));
    let reg = DatasetRegistry::new();
    let master = Master::new(&archive, &reg);
    let adj = Adjustment::new(&archive, &master);
    let id = InstrumentId(1);
    let d = Date::from_civil(2024, 6, 14).unwrap();
    // Two announcement versions of the same (instrument, date).
    adj.insert_factor(id, d, 0.9, civil(2024, 6, 14, 9, 0));
    adj.insert_factor(id, d, 0.8, civil(2024, 6, 15, 18, 0));
    let window = DateRange::new(d, d).unwrap();
    // Water mid 2024-06-15 (≥ d+1 00:00): the day row is admitted, but the
    // amendment (knowable_at 06-15 18:00 > water) is filtered — the original
    // version is delivered.
    let series = adj
        .factor_series(
            &pseudo_prod_at(civil(2024, 6, 15, 12, 0)),
            &id,
            window,
            Usage::Research,
        )
        .unwrap();
    assert_eq!(series.factors.len(), 1);
    assert_eq!(
        series.factors[0].factor, 0.9,
        "knowable_at beyond the water is filtered"
    );
    // Water past the amendment: the amended latest wins (merge monotonic).
    let series = adj
        .factor_series(
            &pseudo_prod_at(civil(2024, 6, 16, 0, 0)),
            &id,
            window,
            Usage::Research,
        )
        .unwrap();
    assert_eq!(series.factors[0].factor, 0.8);
}

#[test]
fn lane1_factor_merge_sorted_output() {
    // cr-057: merge output is date-ascending regardless of insertion order
    // (pins the `sort_by_key` in merge_factor_points — deleting it turns
    // this anchor red).
    let archive = Arc::new(Archive::new(&Store::new()));
    let reg = DatasetRegistry::new();
    let master = Master::new(&archive, &reg);
    let adj = Adjustment::new(&archive, &master);
    let id = InstrumentId(1);
    let d1 = Date::from_civil(2024, 6, 12).unwrap();
    let d2 = Date::from_civil(2024, 6, 13).unwrap();
    let d3 = Date::from_civil(2024, 6, 14).unwrap();
    // Scrambled insertion order.
    for (d, f) in [(d3, 0.8), (d1, 1.0), (d2, 0.9)] {
        adj.insert_factor(id, d, f, knowable_at_ex_day(d));
    }
    let series = adj
        .factor_series(
            &no_boundary(),
            &id,
            DateRange::new(d1, d3).unwrap(),
            Usage::Research,
        )
        .unwrap();
    let dates: Vec<Date> = series.factors.iter().map(|p| p.date).collect();
    assert_eq!(dates, vec![d1, d2, d3], "merge output is date-ascending");
}

#[test]
fn lane1_reference_price_pseudo_prod_ok() {
    // cr-057: reference_price success paths on the PseudoProd lane — water
    // ≥ D+1 00:00 UTC admits day D: priced → Ok(Some); genuinely unpriced
    // within the bound → Ok(None). (The beyond-Err branch is locked by
    // lane1_reference_price_beyond_ctx_err.)
    let archive = Arc::new(Archive::new(&Store::new()));
    let reg = DatasetRegistry::new();
    let master = Master::new(&archive, &reg);
    let adj = Adjustment::new(&archive, &master);
    let id = InstrumentId(1);
    let d = Date::from_civil(2024, 6, 14).unwrap();
    let d_prev = Date::from_civil(2024, 6, 13).unwrap();
    adj.insert_reference_price(id, d, 9.0);
    let pp = pseudo_prod_at(civil(2024, 6, 15, 0, 0));
    assert_eq!(adj.reference_price(&pp, &id, d).unwrap(), Some(9.0));
    assert_eq!(adj.reference_price(&pp, &id, d_prev).unwrap(), None);
}
