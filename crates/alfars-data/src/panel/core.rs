//! Canonical `(T × N)` panel core, deterministic wire codec, and versioned lineage (L1).

mod types;
mod version;
mod wire;

pub use crate::schema::master::{PANEL_CALENDAR_RULE_SCHEMA, cn_equity_sessions};
pub use types::{
    PANEL_LAYOUT, PANEL_WIRE_MAX_SCALAR_WRITE_BYTES, PANEL_WIRE_SCHEMA,
    is_cumulative_adjusted_field, is_cumulative_adjusted_price_field,
    is_cumulative_adjusted_volume_field, raw_escape_hatch_physical_field,
    required_physical_input_fields,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::registry::DatasetRegistry;
    use crate::schema::types::*;
    use crate::{
        AssembledDataEnv, DatasetHandle, Master, Permission, Pool, PoolBase, SourceId, SyncMode,
    };
    use alfars_core::time::{Date, ProdCtx, VisibilityCtx};
    use alfars_core::time::{DateRange, Frequency, Timestamp, TradingDate};
    use std::sync::Arc;

    struct RealPanelFixture {
        env: AssembledDataEnv,
        pool: Pool,
        source: SourceId,
        table: (String, DatasetHandle),
        symbols: Vec<String>,
        window: DateRange,
        calendar: Arc<BoundCalendar>,
        as_of: Timestamp,
    }

    fn real_panel_fixture(anchor: &str) -> RealPanelFixture {
        panel_fixture_from_source(
            anchor,
            crate::testkit::tushare_daily_two_symbols_three_days(anchor).unwrap(),
        )
    }

    fn panel_fixture_from_source(
        anchor: &str,
        source_fixture: crate::testkit::TushareDailyFixture,
    ) -> RealPanelFixture {
        let crate::testkit::TushareDailyFixture {
            mut env,
            source,
            table,
            factor_table: _,
            symbols,
            window,
            calendar,
            as_of,
        } = source_fixture;
        let master = Master::new(&env.archive, &env.registry);
        let pool = env.pool(&master);
        {
            let (name, dataset) = &table;
            env.feed
                .sync(
                    &pool,
                    &source,
                    dataset,
                    SyncMode::FullBaseline,
                    Some(window),
                )
                .unwrap_or_else(|error| panic!("{anchor}: sync {name:?} failed: {error:?}"));
        }
        RealPanelFixture {
            env,
            pool,
            source,
            table,
            symbols,
            window,
            calendar,
            as_of,
        }
    }

    /// cr-064: the fixture axis — declaration-order symbols over the one
    /// mixed market table.
    fn instrument_at(fixture: &RealPanelFixture, index: usize) -> InstrumentId {
        crate::storage::sources::stable_instrument_id(&fixture.symbols[index])
    }

    fn panel_inputs(
        fixture: &RealPanelFixture,
        fields: &[FieldName],
        reverse: bool,
    ) -> Vec<PanelInput> {
        let mut inputs = fixture
            .symbols
            .iter()
            .enumerate()
            .map(|(index, _symbol)| {
                PanelInput::new(
                    fixture.table.1,
                    instrument_at(fixture, index),
                    fields.to_vec(),
                )
            })
            .collect::<Vec<_>>();
        if reverse {
            inputs.reverse();
        }
        inputs
    }

    fn make_panel(
        fixture: &RealPanelFixture,
        output_fields: &[&str],
        price_basis: PanelPriceBasis,
        universe: Option<PoolContract>,
        as_of: Timestamp,
        reverse_inputs: bool,
    ) -> Panel {
        let output_fields = output_fields
            .iter()
            .copied()
            .map(FieldName::new)
            .collect::<Vec<_>>();
        let input_fields = required_physical_input_fields(&output_fields, price_basis);
        let spec = PanelSpec::try_new(
            &fixture.env.registry,
            &fixture.env.symbol_ids,
            "CN".to_string(),
            panel_inputs(fixture, &input_fields, reverse_inputs),
            output_fields,
            fixture.window,
            as_of,
            Frequency::D1,
            universe,
            Usage::Research,
            price_basis,
        )
        .expect("real PanelSpec must pass the registry and symbol gates");
        fixture
            .pool
            .panel(
                &VisibilityCtx::Prod(ProdCtx),
                fixture.calendar.as_ref(),
                &spec,
            )
            .expect("real Pool::panel must assemble")
    }

    fn synthetic_panel_fixture() -> RealPanelFixture {
        use crate::schema::types::{CleanBatch, CleanRow, CleanRows};
        use crate::{Archive, Feed, Gateway, Store};
        use alfars_core::time::{CalendarDay, CalendarFacts, CalendarKind, CalendarVersion};

        let mut registry = DatasetRegistry::new();
        let catalog = registry.catalog().clone();
        let fields: Vec<FieldSpec> = [
            "symbol",
            "trade_date",
            "open",
            "high",
            "low",
            "close",
            "vwap",
            "volume",
            "amount",
            "adj_factor",
        ]
        .into_iter()
        .map(|name| catalog.lookup("1d", name).unwrap().clone())
        .collect();
        let source = SourceId(1);
        let dataset = registry
            .register(DatasetDescriptor {
                name: "synthetic_daily".to_string(),
                market: "CN".to_string(),
                asset_class: AssetClass::Equity,
                contract: crate::storage::config::default_contract(fields),
                caliber: CaliberDecl { entries: vec![] },
                disclosure: DisclosureDecl {
                    ready_by: "18:00".to_string(),
                    pit_rule: PitRule::EarliestKnowable,
                },
                frequency: Frequency::D1,
                source,
                storage: StorageHandle::new(1),
            })
            .unwrap();
        let store = Store::with_fingerprint_enabled(true);
        let archive = Arc::new(Archive::new(&store));
        let feed = Feed::new(&registry, &Gateway::new());
        let mut env = AssembledDataEnv::legacy_test_parts(registry, feed, archive);
        let symbols = vec!["000001.SZ".to_string(), "000002.SZ".to_string()];
        env.symbol_ids = symbols
            .iter()
            .map(|s| {
                (
                    crate::storage::sources::stable_instrument_id(s).as_u64(),
                    s.clone(),
                )
            })
            .collect();
        let days = [
            Date::from_civil(2024, 6, 12).unwrap(),
            Date::from_civil(2024, 6, 13).unwrap(),
            Date::from_civil(2024, 6, 14).unwrap(),
        ];
        let as_of = Timestamp::from_civil_utc(2024, 6, 14, 15, 0, 0, 0).unwrap();
        let cal_days = days
            .iter()
            .map(|&d| CalendarDay {
                date: d,
                sessions: crate::panel::cn_equity_sessions(d).unwrap(),
                tags: Vec::new(),
            })
            .collect();
        let calendar = Arc::new(
            BoundCalendar::try_new(
                "synthetic_cal".to_string(),
                Arc::new(CalendarFacts {
                    kind: CalendarKind::Trading,
                    version: CalendarVersion::Official,
                    market: "CN".to_string(),
                    days: cal_days,
                    published_at: as_of,
                }),
            )
            .unwrap(),
        );
        env.bound_calendar = Some(calendar.clone());
        let master = Master::new(&env.archive, &env.registry);
        let pool = env.pool(&master);
        let mut clean_rows = Vec::new();
        for (di, &day) in days.iter().enumerate() {
            for (si, sym) in symbols.iter().enumerate() {
                let id = crate::storage::sources::stable_instrument_id(sym);
                let base = 10.0 + (si as f64) * 5.0 + (di as f64);
                let row_fields = vec![
                    (FieldName::new("open"), base),
                    (FieldName::new("high"), base + 0.5),
                    (FieldName::new("low"), base - 0.5),
                    (FieldName::new("close"), base + 0.2),
                    (FieldName::new("vwap"), base + 0.1),
                    (FieldName::new("volume"), 1_000.0),
                    (FieldName::new("amount"), (base + 0.1) * 1_000.0),
                    (FieldName::new("adj_factor"), 1.0 + (di as f64) * 0.05),
                ];
                pool.insert_row(dataset, day, id, row_fields.clone(), vec![])
                    .unwrap();
                clean_rows.push(CleanRow {
                    instrument: id,
                    fields: row_fields,
                    missing: None,
                });
            }
        }
        env.archive
            .append(CleanBatch {
                raw_version: DataVersion::new(dataset, "", as_of),
                rows: CleanRows::Numeric(clean_rows),
                marks: Vec::new(),
                verdict: Disposition::Pass,
            })
            .unwrap();
        RealPanelFixture {
            env,
            pool,
            source,
            table: ("synthetic_daily".to_string(), dataset),
            symbols,
            window: DateRange::new(days[0], days[2]).unwrap(),
            calendar,
            as_of,
        }
    }

    #[test]
    fn panel_core_layout_and_axis_validation() {
        let fixture = synthetic_panel_fixture();
        let panel = make_panel(
            &fixture,
            &["close", "vwap", "amount"],
            PanelPriceBasis::Raw,
            None,
            fixture.as_of,
            false,
        );
        assert_eq!(panel.core.shape(), (3, 3, 2));
        assert_eq!(
            panel.field_values(&FieldName::new("close")).unwrap(),
            panel.core.channel_values(1).unwrap()
        );

        let mut reversed_dates = panel.core.dates.clone();
        reversed_dates.reverse();
        assert!(
            PanelCore::try_new(
                panel.core.channel_count,
                reversed_dates,
                panel.core.instruments.clone(),
                panel.core.values.clone(),
                panel.core.missing.clone(),
            )
            .is_err()
        );
    }

    #[test]
    fn panel_domain_semantics_do_not_extend_canonical_catalog() {
        let catalog = crate::schema::canonical::CanonicalFieldCatalog::seed();
        for derived in ["factor_value", "weight", "exec_price"] {
            assert!(catalog.lookup("1d", derived).is_none());
        }
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn panel_missing_and_version_roundtrip_real_data() {
        let fixture = real_panel_fixture("panel_missing_and_version_roundtrip_real_data");
        let panel = make_panel(
            &fixture,
            &["close", "vwap", "amount"],
            PanelPriceBasis::Raw,
            None,
            fixture.as_of,
            false,
        );
        let wire = panel.core.to_wire();
        let roundtrip = wire.try_into_core().expect("real Panel wire must decode");
        assert_eq!(roundtrip, panel.core);
        assert!(panel.core.missing.iter().all(Option::is_none));
        assert_eq!(panel.version.as_of(), fixture.as_of);
        assert_eq!(panel.version.calendar(), fixture.calendar.lineage());
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn panel_lineage_mapping_and_fingerprint_real_data() {
        let mut fixture = real_panel_fixture("panel_lineage_mapping_and_fingerprint_real_data");
        let first = make_panel(
            &fixture,
            &["close"],
            PanelPriceBasis::Raw,
            None,
            fixture.as_of,
            false,
        );
        let reordered = make_panel(
            &fixture,
            &["close"],
            PanelPriceBasis::Raw,
            None,
            fixture.as_of,
            true,
        );
        assert_eq!(first.version.fingerprint(), reordered.version.fingerprint());

        for index in 0..fixture.symbols.len() {
            let instrument = instrument_at(&fixture, index);
            let archived = fixture
                .env
                .archive
                .try_current_version(&fixture.table.1)
                .expect("real dataset has a current DataVersion");
            let lineage = first
                .version
                .inputs()
                .iter()
                .find(|input| input.instrument() == instrument)
                .expect("real instrument has PanelInputLineage");
            assert_eq!(lineage.fields(), &[FieldName::new("close")]);
            assert_eq!(lineage.version(), &archived);
        }

        let later_as_of = Timestamp::from_micros(fixture.as_of.micros() + 1);
        let later = make_panel(
            &fixture,
            &["close"],
            PanelPriceBasis::Raw,
            None,
            later_as_of,
            false,
        );
        assert_ne!(first.version.fingerprint(), later.version.fingerprint());

        {
            let (name, dataset) = &fixture.table;
            fixture
                .env
                .feed
                .sync(
                    &fixture.pool,
                    &fixture.source,
                    dataset,
                    SyncMode::FullBaseline,
                    Some(fixture.window),
                )
                .unwrap_or_else(|error| panic!("real revision sync {name:?} failed: {error:?}"));
        }
        let revised = make_panel(
            &fixture,
            &["close"],
            PanelPriceBasis::Raw,
            None,
            fixture.as_of,
            false,
        );
        assert_ne!(first.version.fingerprint(), revised.version.fingerprint());
        assert!(
            revised
                .version
                .inputs()
                .iter()
                .all(|input| input.version().supersedes.is_some())
        );
    }

    #[test]
    fn panel_spec_registry_and_market_gate() {
        let fixture = synthetic_panel_fixture();
        let fields = vec![FieldName::new("close")];
        let error = PanelSpec::try_new(
            &fixture.env.registry,
            &fixture.env.symbol_ids,
            "A".to_string(),
            panel_inputs(&fixture, &fields, false),
            fields,
            fixture.window,
            fixture.as_of,
            Frequency::D1,
            None,
            Usage::Research,
            PanelPriceBasis::Raw,
        )
        .unwrap_err();
        let error = format!("{error:?}");
        assert!(error.contains("PanelSpec market") && error.contains("not an alias"));
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn panel_window_and_universe_real_data() {
        let fixture = real_panel_fixture("panel_window_and_universe_real_data");
        let selected = instrument_at(&fixture, 1);
        let contract = PoolContract {
            base: PoolBase::Explicit(vec![selected]),
            include_delisted: true,
            permission_floor: Permission::Full,
            mask_fingerprint: None,
        };
        let panel = make_panel(
            &fixture,
            &["close"],
            PanelPriceBasis::Raw,
            Some(contract.clone()),
            fixture.as_of,
            false,
        );
        assert_eq!(panel.dates().len(), 3);
        assert_eq!(panel.instruments(), &[selected]);
        assert!(matches!(
            panel.version.universe(),
            Some(PoolSnapshotVersion::ExplicitContract { .. })
        ));

        // Both neighboring authentic observations remain in the archive.
        // Prod admits every date, so only spec.window can exclude them.
        let middle = panel.dates()[1];
        let middle_date = Date::try_from(middle).unwrap();
        let fields = vec![FieldName::new("close")];
        let spec = PanelSpec::try_new(
            &fixture.env.registry,
            &fixture.env.symbol_ids,
            "CN".to_string(),
            panel_inputs(&fixture, &fields, false),
            fields,
            DateRange::new(middle_date, middle_date).unwrap(),
            fixture.as_of,
            Frequency::D1,
            Some(contract),
            Usage::Research,
            PanelPriceBasis::Raw,
        )
        .unwrap();
        let narrow = fixture
            .pool
            .panel(&VisibilityCtx::Prod(ProdCtx), &fixture.calendar, &spec)
            .expect("real middle-session Panel");
        assert_eq!(narrow.dates(), &[middle]);
        assert_eq!(narrow.instruments(), &[selected]);
        assert_eq!(
            narrow.field_values(&FieldName::new("close")).unwrap()[0].to_bits(),
            panel.field_values(&FieldName::new("close")).unwrap()[1].to_bits()
        );
        assert_eq!(
            narrow.field_missing(&FieldName::new("close")).unwrap(),
            &panel.field_missing(&FieldName::new("close")).unwrap()[1..2]
        );
        assert_eq!(narrow.version.universe(), panel.version.universe());
        assert_ne!(narrow.version.fingerprint(), panel.version.fingerprint());
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn panel_snapshot_as_of_version_gate_real_data() {
        let fixture = real_panel_fixture("panel_snapshot_as_of_version_gate_real_data");
        let version = fixture
            .env
            .archive
            .try_current_version(&fixture.table.1)
            .expect("real dataset has a current DataVersion");
        let before_version = Timestamp::from_micros(version.created_at.micros() - 1);
        let contract = PoolContract {
            base: PoolBase::AllListed,
            include_delisted: true,
            permission_floor: Permission::Full,
            mask_fingerprint: None,
        };
        let mut members = (0..fixture.symbols.len())
            .map(|index| instrument_at(&fixture, index))
            .collect::<Vec<_>>();
        members.sort_by_key(|id| id.as_u64());
        fixture
            .pool
            .publish_snapshot(&contract, before_version, members, version)
            .expect("real-version membership publication must be accepted");
        // cr-064 (as_of ruling, corrected): the pre-lake past relaxes the
        // informational publication gate — the snapshot taken at
        // before_version is now READABLE at that instant (the timeline
        // lookup still honors taken_at ordering; only the gate is gone).
        let snapshot = fixture
            .pool
            .snapshot(&VisibilityCtx::Prod(ProdCtx), before_version, &contract)
            .expect("pre-lake relaxation: the informational gate is open");
        assert_eq!(snapshot.members.len(), fixture.symbols.len());
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn snapshot_contract_isolation_latest_at_or_before_real_data() {
        let fixture =
            real_panel_fixture("snapshot_contract_isolation_latest_at_or_before_real_data");
        let version = fixture
            .env
            .archive
            .try_current_version(&fixture.table.1)
            .expect("real dataset has a current DataVersion");
        let mut instruments = (0..fixture.symbols.len())
            .map(|index| instrument_at(&fixture, index))
            .collect::<Vec<_>>();
        instruments.sort_by_key(|id| id.as_u64());
        let full = PoolContract {
            base: PoolBase::AllListed,
            include_delisted: true,
            permission_floor: Permission::Full,
            mask_fingerprint: None,
        };
        let restricted = PoolContract {
            base: PoolBase::AllListed,
            include_delisted: true,
            permission_floor: Permission::Restricted,
            mask_fingerprint: None,
        };
        let first_at = fixture.as_of;
        let second_at = Timestamp::from_micros(fixture.as_of.micros() + 1);
        fixture
            .pool
            .publish_snapshot(&full, first_at, instruments[..1].to_vec(), version.clone())
            .unwrap();
        fixture
            .pool
            .publish_snapshot(&full, second_at, instruments.clone(), version.clone())
            .unwrap();
        fixture
            .pool
            .publish_snapshot(&restricted, first_at, instruments[1..].to_vec(), version)
            .unwrap();
        assert_eq!(
            fixture
                .pool
                .snapshot(&VisibilityCtx::Prod(ProdCtx), first_at, &full)
                .unwrap()
                .members,
            instruments[..1]
        );
        assert_eq!(
            fixture
                .pool
                .snapshot(&VisibilityCtx::Prod(ProdCtx), second_at, &full)
                .unwrap()
                .members,
            instruments
        );
        assert_eq!(
            fixture
                .pool
                .snapshot(&VisibilityCtx::Prod(ProdCtx), first_at, &restricted)
                .unwrap()
                .members,
            instruments[1..]
        );
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn panel_latest_index_snapshot_real_data() {
        use crate::storage::sources::tushare::hive::{
            checkpoint_logical_path, latest_pit_observed_at, pit_version_file, read_parquet,
        };
        use crate::storage::sources::tushare::universe::{cell_f64, cell_str};

        let anchor = "panel_latest_index_snapshot_real_data";
        let day = Date::from_civil(2025, 5, 30).unwrap();
        let mut source_fixture = crate::testkit::tushare_daily_symbols_window(
            anchor,
            day,
            day,
            Some(1),
            &["001391.SZ", "002007.SZ"],
        )
        .unwrap();
        // Membership versions belong to their own registered dataset, never
        // to the price bars used below. All rows remain authentic provider rows.
        let mut descriptor = source_fixture
            .env
            .registry
            .descriptor(&source_fixture.table.1)
            .unwrap()
            .clone();
        descriptor.name = "hs300_index_weight".into();
        descriptor.contract.fields = [
            ("index_code", FieldDType::Text, "1"),
            ("con_code", FieldDType::Text, "1"),
            ("trade_date", FieldDType::Count, "YYYYMMDD"),
            ("weight", FieldDType::Ratio, "%"),
        ]
        .into_iter()
        .map(|(name, dtype, unit)| FieldSpec {
            name: FieldName::new(name),
            dtype,
            unit: unit.into(),
            range: None,
        })
        .collect();
        let membership_dataset = source_fixture.env.registry.register(descriptor).unwrap();
        let fixture = panel_fixture_from_source(anchor, source_fixture);
        let root = crate::testkit::require_tushare_root(anchor).unwrap();
        let logical = checkpoint_logical_path("000300.SH").unwrap();
        let observed = latest_pit_observed_at(&root.join("pit"), "index_weight", &logical)
            .unwrap()
            .expect("real index-weight PIT observation");
        let source_path =
            pit_version_file(&root.join("pit"), "index_weight", &logical, &observed).unwrap();
        let batch = read_parquet(&source_path).unwrap();
        println!("index-weight source schema: {:?}", batch.schema());
        let dates = arrow::compute::cast(
            batch.column_by_name("trade_date").unwrap(),
            &arrow::datatypes::DataType::Int64,
        )
        .unwrap();
        let dates = dates
            .as_any()
            .downcast_ref::<arrow::array::Int64Array>()
            .unwrap();
        let observed_at = Timestamp::from_micros(
            chrono::NaiveDateTime::parse_from_str(&observed, "%Y%m%dT%H%M%S%fZ")
                .unwrap()
                .and_utc()
                .timestamp_micros()
                .try_into()
                .unwrap(),
        );
        let mut snapshots = Vec::new();
        for date in [20250530_i64, 20250630] {
            let mut rows = Vec::new();
            let mut members = Vec::new();
            for row in 0..batch.num_rows() {
                if cell_str(&batch, "index_code", row).as_deref() != Some("000300.SH")
                    || dates.value(row) != date
                {
                    continue;
                }
                let symbol = cell_str(&batch, "con_code", row).unwrap();
                let id = crate::storage::sources::stable_instrument_id(&symbol);
                let weight = cell_f64(&batch, "weight", row).unwrap();
                assert!(weight.is_finite() && weight >= 0.0);
                members.push(id);
                rows.push(TypedCleanRow {
                    instrument: Some(id),
                    values: vec![
                        (
                            FieldName::new("index_code"),
                            TypedValue::Text("000300.SH".into()),
                        ),
                        (FieldName::new("con_code"), TypedValue::Text(symbol)),
                        (FieldName::new("trade_date"), TypedValue::Integer(date)),
                        (FieldName::new("weight"), TypedValue::Number(weight)),
                    ],
                    missing: None,
                });
            }
            members.sort();
            assert_eq!(
                members.len(),
                300,
                "genuine CSI month-end observation {date}"
            );
            assert!(members.windows(2).all(|pair| pair[0] < pair[1]));
            let version = fixture
                .env
                .archive
                .append(CleanBatch {
                    // Archive computes the output identity from these exact
                    // provider rows. This is not a file-byte identity claim.
                    raw_version: DataVersion::new(membership_dataset, "", observed_at),
                    rows: CleanRows::Typed(rows),
                    marks: vec![QualityMark {
                        rule: "test-real-index-weight-projection".into(),
                        disposition: Disposition::Pass,
                        missing: None,
                        source: fixture.source,
                        at: observed_at,
                    }],
                    verdict: Disposition::Pass,
                })
                .unwrap();
            assert_eq!(version.dataset, membership_dataset);
            assert_eq!(version.created_at, observed_at);
            assert!(!version.fingerprint.is_empty());
            assert_ne!(version.fingerprint, "placeholder");
            snapshots.push((members, version));
        }
        assert_ne!(snapshots[0].1.fingerprint, snapshots[1].1.fingerprint);
        // Daily snapshot query points are 16:00 Asia/Shanghai (08:00 UTC),
        // not the source's original intraday publication timestamps.
        let first_at = Timestamp::from_civil_utc(2025, 5, 30, 8, 0, 0, 0).unwrap();
        let later_at = Timestamp::from_civil_utc(2025, 6, 30, 8, 0, 0, 0).unwrap();
        let contract = PoolContract {
            base: PoolBase::Index {
                index: crate::storage::sources::stable_instrument_id("000300.SH"),
                version: snapshots[0].1.clone(),
            },
            include_delisted: true,
            permission_floor: Permission::Full,
            mask_fingerprint: None,
        };
        for (at, (members, version)) in [first_at, later_at].into_iter().zip(&snapshots) {
            fixture
                .pool
                .publish_snapshot(&contract, at, members.clone(), version.clone())
                .unwrap();
        }
        let fields = vec![FieldName::new("close")];
        let spec = PanelSpec::try_new(
            &fixture.env.registry,
            &fixture.env.symbol_ids,
            "CN".into(),
            panel_inputs(&fixture, &fields, false),
            fields,
            fixture.window,
            Timestamp::from_micros(first_at.micros() - 1),
            Frequency::D1,
            Some(contract.clone()),
            Usage::Research,
            PanelPriceBasis::Raw,
        )
        .unwrap();
        assert!(matches!(
            fixture
                .pool
                .panel(&VisibilityCtx::Prod(ProdCtx), &fixture.calendar, &spec),
            Err(DataError::SnapshotUnavailable { .. })
        ));
        let raw = make_panel(
            &fixture,
            &["close"],
            PanelPriceBasis::Raw,
            None,
            fixture.as_of,
            false,
        );
        let mut versions = Vec::new();
        for (at, snapshot, expected_symbol) in [
            (
                Timestamp::from_civil_utc(2025, 6, 12, 8, 0, 0, 0).unwrap(),
                &snapshots[0],
                "002007.SZ",
            ),
            (later_at, &snapshots[1], "001391.SZ"),
        ] {
            let expected = crate::storage::sources::stable_instrument_id(expected_symbol);
            assert!(snapshot.0.contains(&expected));
            let panel = make_panel(
                &fixture,
                &["close"],
                PanelPriceBasis::Raw,
                Some(contract.clone()),
                at,
                false,
            );
            assert_eq!(panel.dates(), raw.dates());
            assert_eq!(panel.instruments(), &[expected]);
            assert_eq!(
                panel.version.universe(),
                Some(&PoolSnapshotVersion::Published(snapshot.1.clone()))
            );
            let column = raw
                .instruments()
                .iter()
                .position(|id| *id == expected)
                .unwrap();
            assert_eq!(
                panel.field_values(&FieldName::new("close")).unwrap()[0].to_bits(),
                raw.field_values(&FieldName::new("close")).unwrap()[column].to_bits()
            );
            assert_eq!(
                panel.field_missing(&FieldName::new("close")).unwrap()[0],
                raw.field_missing(&FieldName::new("close")).unwrap()[column]
            );
            assert!(panel.field_missing(&FieldName::new("close")).unwrap()[0].is_none());
            versions.push(panel.version.fingerprint().to_string());
        }
        assert_ne!(versions[0], versions[1]);
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn panel_price_basis_version_and_value_real_data() {
        let fixture = real_panel_fixture("panel_price_basis_version_and_value_real_data");
        let raw = make_panel(
            &fixture,
            &["close", "vwap", "amount"],
            PanelPriceBasis::Raw,
            None,
            fixture.as_of,
            false,
        );
        let adjusted = make_panel(
            &fixture,
            &["close", "vwap", "amount"],
            PanelPriceBasis::BackwardAdjusted {
                anchor: AdjustmentAnchor::FirstValid,
            },
            None,
            fixture.as_of,
            false,
        );
        assert_ne!(raw.version.fingerprint(), adjusted.version.fingerprint());
        assert_eq!(
            adjusted.version.price_basis(),
            PanelPriceBasis::BackwardAdjusted {
                anchor: AdjustmentAnchor::FirstValid,
            }
        );
        assert!(adjusted.version.inputs().iter().all(|input| {
            input
                .fields()
                .iter()
                .any(|field| field.as_str() == "adj_factor")
        }));

        let ctx = VisibilityCtx::Prod(ProdCtx);
        let adj_field = [FieldName::new("adj_factor")];
        // cr-064: stable instrument ids do not follow declaration order —
        // key the factor series by instrument id instead of position.
        let factors_by_id: std::collections::BTreeMap<
            crate::schema::types::InstrumentId,
            Vec<f64>,
        > = fixture
            .symbols
            .iter()
            .map(|symbol| {
                let id = crate::storage::sources::stable_instrument_id(symbol);
                let series = fixture
                    .pool
                    .slice(&ctx, &fixture.table.1, id, fixture.window, &adj_field)
                    .expect("real adj_factor slice")
                    .columns[0]
                    .1
                    .clone();
                (id, series)
            })
            .collect();
        for field in ["close", "vwap"] {
            let raw_values = raw.field_values(&FieldName::new(field)).unwrap();
            let adjusted_values = adjusted.field_values(&FieldName::new(field)).unwrap();
            for date in 0..raw.dates().len() {
                for instrument in 0..raw.instruments().len() {
                    let offset = date * raw.instruments().len() + instrument;
                    let series = &factors_by_id[&raw.instruments()[instrument]];
                    let expected = raw_values[offset] * series[date] / series[0];
                    assert_eq!(adjusted_values[offset].to_bits(), expected.to_bits());
                }
            }
        }
        assert_eq!(
            raw.field_values(&FieldName::new("amount"))
                .unwrap()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            adjusted
                .field_values(&FieldName::new("amount"))
                .unwrap()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn panel_version_d1_fingerprint_is_pinned() {
        // CR-201 §3.4: the Q1 frequency suffix must never move a D1 panel
        // fingerprint. The fixture below is fully synthetic and deterministic
        // (no lake, no clock): every byte of the pre-CR-201 hash stream is
        // fixed. The expected digest was computed independently over that
        // stream (sorted axes, dataset name, version fingerprint/created_at,
        // calendar lineage, raw basis, no universe, no code-history context)
        // and is pinned here as the D1 no-drift anchor.
        const EXPECTED: &str = "a80f26a92a659a78341f48f37219d8e20b24936965573ad46fd9643a9394cae3";
        let mut registry = DatasetRegistry::new();
        let catalog = registry.catalog().clone();
        let fields = vec![
            catalog.lookup("1d", "symbol").unwrap().clone(),
            catalog.lookup("1d", "trade_date").unwrap().clone(),
            catalog.lookup("1d", "close").unwrap().clone(),
        ];
        let dataset = registry
            .register(DatasetDescriptor {
                name: "cr201_d1_fingerprint_fixture".to_string(),
                market: "CN".to_string(),
                asset_class: AssetClass::Equity,
                contract: crate::storage::config::default_contract(fields),
                caliber: CaliberDecl { entries: vec![] },
                disclosure: DisclosureDecl {
                    ready_by: "18:00".to_string(),
                    pit_rule: PitRule::EarliestKnowable,
                },
                frequency: Frequency::D1,
                source: SourceId(1),
                storage: StorageHandle::new(1),
            })
            .unwrap();
        let instrument = crate::storage::sources::stable_instrument_id("cr201-d1-fixture");
        let as_of = Timestamp::from_micros(1_700_000_000_000_000);
        let version = DataVersion::new(
            dataset,
            "d1-fixture-version-v1",
            Timestamp::from_micros(1_700_000_000_000_000),
        );
        let dates = [
            TradingDate::from_days(19_724),
            TradingDate::from_days(19_725),
        ];
        let inputs = vec![PanelInputLineage::new(
            instrument,
            vec![FieldName::new("close")],
            version,
        )];
        let calendar = PanelCalendarLineage {
            source: "fixture_trade_cal".to_string(),
            market: "CN".to_string(),
            kind: CalendarKind::Trading,
            version: CalendarVersion::Official,
            published_at: Timestamp::from_micros(1_699_000_000_000_000),
            rule_schema: PANEL_CALENDAR_RULE_SCHEMA.to_string(),
            content_fingerprint: "fixture-calendar-v1".to_string(),
        };
        let built = PanelVersion::try_new_for_axes_with_code_history(
            &registry,
            vec![FieldName::new("close")],
            inputs,
            as_of,
            calendar,
            None,
            PanelPriceBasis::Raw,
            &dates,
            &[instrument],
            None,
        )
        .unwrap();
        assert_eq!(built.frequency(), Frequency::D1);
        assert!(built.q1_audit().is_none());
        assert_eq!(
            built.fingerprint(),
            EXPECTED,
            "D1 PanelVersion fingerprint must stay byte-identical to pre-CR-201"
        );
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn panel_cumulative_adjusted_and_raw_fields_real_data() {
        let fixture = real_panel_fixture("panel_cumulative_adjusted_and_raw_fields_real_data");
        let raw = make_panel(
            &fixture,
            &["open", "close", "vwap", "volume", "amount"],
            PanelPriceBasis::Raw,
            None,
            fixture.as_of,
            false,
        );
        let first_valid = make_panel(
            &fixture,
            &["close", "vwap", "amount"],
            PanelPriceBasis::BackwardAdjusted {
                anchor: AdjustmentAnchor::FirstValid,
            },
            None,
            fixture.as_of,
            false,
        );
        let cumulative = make_panel(
            &fixture,
            &[
                "open",
                "close",
                "vwap",
                "volume",
                "raw_open",
                "raw_close",
                "raw_vwap",
                "raw_volume",
                "amount",
                "adj_factor",
            ],
            PanelPriceBasis::BackwardAdjusted {
                anchor: AdjustmentAnchor::Cumulative,
            },
            None,
            fixture.as_of,
            false,
        );
        assert_ne!(raw.version.fingerprint(), cumulative.version.fingerprint());
        assert_ne!(
            first_valid.version.fingerprint(),
            cumulative.version.fingerprint()
        );
        let adj = cumulative
            .field_values(&FieldName::new("adj_factor"))
            .unwrap();
        for (adj_name, raw_name) in [
            ("open", "raw_open"),
            ("close", "raw_close"),
            ("vwap", "raw_vwap"),
        ] {
            let raw_slice = raw.field_values(&FieldName::new(adj_name)).unwrap();
            let cum_raw_slice = cumulative.field_values(&FieldName::new(raw_name)).unwrap();
            let cum_adj_slice = cumulative.field_values(&FieldName::new(adj_name)).unwrap();
            for offset in 0..raw_slice.len() {
                assert_eq!(cum_raw_slice[offset].to_bits(), raw_slice[offset].to_bits());
                assert_eq!(
                    cum_adj_slice[offset].to_bits(),
                    (raw_slice[offset] * adj[offset]).to_bits()
                );
            }
        }
        let raw_vol = raw.field_values(&FieldName::new("volume")).unwrap();
        let cum_raw_vol = cumulative
            .field_values(&FieldName::new("raw_volume"))
            .unwrap();
        let cum_vol = cumulative.field_values(&FieldName::new("volume")).unwrap();
        for offset in 0..raw_vol.len() {
            assert_eq!(cum_raw_vol[offset].to_bits(), raw_vol[offset].to_bits());
            assert_eq!(
                cum_vol[offset].to_bits(),
                (raw_vol[offset] / adj[offset]).to_bits()
            );
        }
    }

    #[test]
    fn panel_cumulative_rejects_invalid_adj_and_illegal_raw_basis() {
        let fixture = synthetic_panel_fixture();
        let raw_close = vec![FieldName::new("raw_close")];
        // `raw_*` fields are forbidden under `Raw`, `FirstValid`, and `Execution`.
        for (usage, basis) in [
            (Usage::Research, PanelPriceBasis::Raw),
            (
                Usage::Research,
                PanelPriceBasis::BackwardAdjusted {
                    anchor: AdjustmentAnchor::FirstValid,
                },
            ),
            (
                Usage::Execution,
                PanelPriceBasis::BackwardAdjusted {
                    anchor: AdjustmentAnchor::Cumulative,
                },
            ),
        ] {
            let inputs = panel_inputs(&fixture, &[FieldName::new("close")], false);
            assert!(
                PanelSpec::try_new(
                    &fixture.env.registry,
                    &fixture.env.symbol_ids,
                    "CN".to_string(),
                    inputs,
                    raw_close.clone(),
                    fixture.window,
                    fixture.as_of,
                    Frequency::D1,
                    None,
                    usage,
                    basis,
                )
                .is_err()
            );
        }
    }
}
