//! ADR-008 Stage 1a contract verification:
//! - Native Arrow/Parquet `ParquetFileSource::hive_scan` (replaces DataFusion)
//! - `Gateway::check` `DEBT-038` truth table (NaN + MissingReason::Missing, never 0.0)
//! - `Archive::event_stream` & `Pool::event_view` `DEBT-062` unclosed bar filtering

use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::{DatasetHandle, InstrumentId, SourceId};
use alfars_core::time::{CalendarFacts, CalendarKind, CalendarVersion};
use alfars_core::time::{
    Date, DateRange, Duration, ProdCtx, PseudoProdCtx, ResearchCtx, ResearchCutoff, Timestamp,
    TradingDate, VisibilityCtx,
};
use alfars_data::storage::sources::ParquetFileSource;
use alfars_data::{
    Archive, Bar, BarCompositionRule, BarEndpoint, CleanRows, CoverageDecl, DataContract,
    DataError, DatasetRegistry, DayPriceKind, Disposition, FeedEvent, FieldDType, FieldName,
    FieldSpec, FrequencySource, Gateway, LimitBenchmark, Master, MissingDecl, Pool, Precision,
    PriceBasisDecl, RawBatch, RawRow, RawRows, ReferenceKind, RoundMethod, RoundingRule, Store,
    SupplyStatus, TimestampSemantics, TradePhase, TypedRawRow, TypedValue, ValueRange, ZoneBasis,
};
use arrow::array::{Float64Array, LargeStringArray, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::ArrowWriter;
use std::fs::{self, File};
use std::path::Path;
use std::sync::Arc;

fn write_parquet_utf8(path: &Path, codes: &[&str], closes: &[f64], large_utf8: bool) {
    fs::create_dir_all(path.parent().expect("parent dir")).expect("mkdir");
    let code_field = if large_utf8 {
        Field::new("code", DataType::LargeUtf8, false)
    } else {
        Field::new("code", DataType::Utf8, false)
    };
    let schema = Arc::new(Schema::new(vec![
        code_field,
        Field::new("close", DataType::Float64, false),
        Field::new("volume", DataType::Float64, false),
    ]));
    let code_array: arrow::array::ArrayRef = if large_utf8 {
        Arc::new(LargeStringArray::from(codes.to_vec()))
    } else {
        Arc::new(StringArray::from(codes.to_vec()))
    };
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            code_array,
            Arc::new(Float64Array::from(closes.to_vec())),
            Arc::new(Float64Array::from(vec![100.0; codes.len()])),
        ],
    )
    .expect("batch");
    let file = File::create(path).expect("create parquet");
    let mut writer = ArrowWriter::try_new(file, schema, None).expect("writer");
    writer.write(&batch).expect("write");
    writer.close().expect("close");
}

#[test]
fn native_hive_scan_prunes_projects_filters_and_coerces_string_drift() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // Two-level hive layout with cross-year Utf8 -> LargeUtf8 drift and an out-of-window partition.
    write_parquet_utf8(
        &tmp.path()
            .join("year=2023/trade_date=20231229/part-0.parquet"),
        &["000001.SZ", "000002.SZ"],
        &[10.0, 20.0],
        false,
    );
    write_parquet_utf8(
        &tmp.path()
            .join("year=2024/trade_date=20240102/part-0.parquet"),
        &["000001.SZ", "000002.SZ"],
        &[11.5, 21.5],
        true,
    );
    write_parquet_utf8(
        &tmp.path()
            .join("year=2024/trade_date=20240105/part-0.parquet"),
        &["000001.SZ"],
        &[99.0],
        true,
    );

    let src = ParquetFileSource::new(SourceId(1), tmp.path().to_string_lossy().to_string())
        .with_partition_keys(&["year".to_string(), "trade_date".to_string()])
        .expect("partition keys")
        .with_symbol("000001.SZ");

    let window = DateRange::new(
        Date::from_civil(2023, 12, 29).expect("start"),
        Date::from_civil(2024, 1, 2).expect("end"),
    )
    .expect("window");

    // Projected scan: only code + close (+ injected trade_date partition key).
    let rows = src
        .hive_scan(Some(window), Some(&["code".into(), "close".into()]))
        .expect("hive_scan");
    assert_eq!(rows.len(), 2);

    // 2023-12-29 row (Utf8)
    assert!(
        rows[0]
            .values
            .contains(&(FieldName::new("code"), TypedValue::Text("000001.SZ".into())))
    );
    assert!(
        rows[0]
            .values
            .contains(&(FieldName::new("close"), TypedValue::Number(10.0)))
    );
    assert!(
        rows[0]
            .values
            .contains(&(FieldName::new("trade_date"), TypedValue::Integer(20231229)))
    );
    // Unprojected column must not appear.
    assert!(!rows[0].values.iter().any(|(f, _)| f.as_str() == "volume"));

    // 2024-01-02 row (LargeUtf8 coerced transparently)
    assert!(
        rows[1]
            .values
            .contains(&(FieldName::new("close"), TypedValue::Number(11.5)))
    );
    assert!(
        rows[1]
            .values
            .contains(&(FieldName::new("trade_date"), TypedValue::Integer(20240102)))
    );

    // Fail-closed on unknown requested column.
    let err = src
        .hive_scan(Some(window), Some(&["nonexistent_col".into()]))
        .expect_err("unknown column must fail closed");
    assert!(matches!(
        err,
        DataError::UnknownReference {
            kind: ReferenceKind::Field,
            ..
        }
    ));
}

fn minimal_contract() -> DataContract {
    DataContract {
        fields: vec![FieldSpec {
            name: FieldName::new("close"),
            dtype: FieldDType::Price,
            unit: "CNY".into(),
            range: Some(ValueRange {
                min: Some(0.0),
                max: Some(1_000.0),
                max_violation_rate: 1.0,
            }),
        }],
        timestamp: TimestampSemantics {
            zone: ZoneBasis::Utc,
            bar_endpoint: BarEndpoint::Close,
            precision: Precision::Micro,
        },
        missing: MissingDecl {
            three_state: true,
            max_consecutive_missing: 10,
            min_coverage: 0.0,
        },
        cross_rules: vec![],
        bar_composition: BarCompositionRule {
            default_components: vec![TradePhase::Continuous],
            allow_auction: false,
            allow_after_hours: false,
            block_isolated: false,
        },
        frequency_source: FrequencySource::Direct,
        coverage: CoverageDecl {
            start: None,
            end: None,
            gaps: vec![],
        },
        rounding: RoundingRule {
            method: RoundMethod::HalfUp,
            digits: 4,
        },
        supply: SupplyStatus::Active,
        price_basis: PriceBasisDecl {
            day_price: DayPriceKind::Close,
            limit_benchmark: LimitBenchmark::PrevClose,
        },
    }
}

fn empty_calendar() -> CalendarFacts {
    CalendarFacts {
        kind: CalendarKind::Trading,
        version: CalendarVersion::Official,
        market: "CN".into(),
        days: vec![],
        published_at: Timestamp::from_micros(0),
    }
}

#[test]
fn gateway_check_debt038_emits_nan_and_missing_never_zero_fill() {
    let gateway = Gateway::new();
    let contract = minimal_contract();
    let cal = empty_calendar();

    // Text rows: valid, bad parse, "NaN", "inf", empty
    let text_batch = RawBatch {
        source: SourceId(7),
        rows: RawRows::Text(vec![
            RawRow {
                fields: vec![
                    (FieldName::new("symbol"), "000001.SZ".into()),
                    (FieldName::new("close"), "12.5".into()),
                ],
            },
            RawRow {
                fields: vec![
                    (FieldName::new("symbol"), "000001.SZ".into()),
                    (FieldName::new("close"), "not_a_number".into()),
                ],
            },
            RawRow {
                fields: vec![
                    (FieldName::new("symbol"), "000001.SZ".into()),
                    (FieldName::new("close"), "NaN".into()),
                ],
            },
            RawRow {
                fields: vec![
                    (FieldName::new("symbol"), "000001.SZ".into()),
                    (FieldName::new("close"), "inf".into()),
                ],
            },
            RawRow {
                fields: vec![
                    (FieldName::new("symbol"), "000001.SZ".into()),
                    (FieldName::new("close"), "".into()),
                ],
            },
        ]),
        received_at: Timestamp::from_micros(100),
        encoding_applied: true,
    };
    let outcome = gateway.check(&text_batch, &contract, &cal);
    assert_eq!(outcome.verdict, Disposition::Repaired);
    let clean = outcome.batch.expect("clean batch");
    let CleanRows::Numeric(rows) = clean.rows else {
        panic!("expected numeric rows");
    };
    assert_eq!(rows.len(), 5);
    assert_eq!(rows[0].fields[0].1, 12.5);
    assert_eq!(rows[0].missing, None);

    for bad_row in &rows[1..=3] {
        assert!(
            bad_row.fields[0].1.is_nan(),
            "parse/non-finite failure must emit NaN, never 0.0"
        );
        assert_eq!(bad_row.missing, Some(MissingReason::Missing));
    }
    assert!(rows[4].fields[0].1.is_nan());
    assert_eq!(rows[4].missing, Some(MissingReason::Missing));

    let parse_marks: Vec<_> = outcome
        .marks
        .iter()
        .filter(|m| m.rule == "parse:close")
        .collect();
    assert_eq!(parse_marks.len(), 3);
    assert!(
        parse_marks
            .iter()
            .all(|m| m.missing == Some(MissingReason::Missing))
    );

    // Typed row dtype mismatch must also emit NaN + MissingReason::Missing, never 0.0.
    let typed_batch = RawBatch {
        source: SourceId(7),
        rows: RawRows::Typed(vec![TypedRawRow {
            values: vec![
                (
                    FieldName::new("symbol"),
                    TypedValue::Text("000001.SZ".into()),
                ),
                (FieldName::new("close"), TypedValue::Flag(true)),
            ],
        }]),
        received_at: Timestamp::from_micros(200),
        encoding_applied: true,
    };
    let typed_outcome = gateway.check(&typed_batch, &contract, &cal);
    let CleanRows::Numeric(typed_rows) = typed_outcome.batch.expect("batch").rows else {
        panic!("expected numeric rows");
    };
    assert!(typed_rows[0].fields[0].1.is_nan());
    assert_eq!(typed_rows[0].missing, Some(MissingReason::Missing));
    assert!(
        typed_outcome
            .marks
            .iter()
            .any(|m| m.rule == "dtype:close" && m.missing == Some(MissingReason::Missing))
    );
}

#[test]
fn archive_and_pool_debt062_filter_unclosed_bars_under_research_and_pseudoprod() {
    let store = Store::new();
    let archive = Arc::new(Archive::new(&store));
    let reg = DatasetRegistry::new();
    let master = Master::new(&archive, &reg);
    let pool = Pool::new(archive.clone(), &master, &reg);

    let ds = DatasetHandle::new(1);
    let inst = InstrumentId(42);
    let day = Date::from_civil(2024, 6, 3).expect("day");
    let day_start_micros = u64::from(day.days()) * 86_400_000_000;
    let t1 = Timestamp::from_micros(day_start_micros + 1_000);
    let t2 = Timestamp::from_micros(day_start_micros + 2_000);

    let make_bar = |close_at: Timestamp, closed: bool, close: f64| FeedEvent::Bar {
        bar: Bar {
            instrument: inst,
            open: 10.0,
            high: 11.0,
            low: 9.5,
            close,
            volume: 100.0,
            amount: 1000.0,
            open_at: close_at,
            close_at,
            components: vec![TradePhase::Continuous],
            closed,
            mark: None,
        },
        source: SourceId(1),
        mark: None,
    };

    let events = vec![make_bar(t1, true, 10.5), make_bar(t2, false, 99.9)];
    archive
        .append_events(&ds, events.clone(), SourceId(1))
        .expect("append_events");
    pool.insert_events(ds, vec![(inst, events)])
        .expect("insert_events");

    let window = DateRange::new(day, day).expect("window");
    let research_ctx = VisibilityCtx::Research(ResearchCtx::new(
        ResearchCutoff::on(TradingDate::from_days(u64::from(day.days()) + 1)),
        0,
    ));
    let pseudo_ctx = VisibilityCtx::PseudoProd(PseudoProdCtx::starting_at(Timestamp::from_micros(
        t2.micros() + 1_000,
    )));
    let prod_ctx = VisibilityCtx::Prod(ProdCtx);

    // Archive::event_stream filters out unclosed bars in Research & PseudoProd, retains in Prod.
    let res_stream = archive
        .event_stream(&research_ctx, &ds, window)
        .expect("research stream");
    assert_eq!(res_stream.len(), 1);
    let pseudo_stream = archive
        .event_stream(&pseudo_ctx, &ds, window)
        .expect("pseudoprod stream");
    assert_eq!(pseudo_stream.len(), 1);
    let prod_stream = archive
        .event_stream(&prod_ctx, &ds, window)
        .expect("prod stream");
    assert_eq!(prod_stream.len(), 2);

    // Pool::event_view also excludes unclosed bars.
    let view = pool
        .event_view(
            &research_ctx,
            &ds,
            &[inst],
            Duration::from_micros(10_000),
            t2,
            None,
        )
        .expect("event_view");
    assert_eq!(view.events.len(), 1);
    assert_eq!(view.events[0].1.len(), 1);
    assert!(matches!(
        &view.events[0].1[0],
        FeedEvent::Bar { bar, .. } if bar.closed && (bar.close - 10.5).abs() < 1e-12
    ));
}

#[test]
fn stage3_schema_time_util_and_zero_alloc_date_comparison_contracts()
-> Result<(), Box<dyn std::error::Error>> {
    use alfars_data::schema::time_util::{
        epoch_day_to_ymd_i64, epoch_days_to_iso, epoch_days_to_naive_date,
        naive_date_to_epoch_days, naive_date_to_ymd_i64, naive_date_to_ymd_str, parse_date_i64,
        parse_date_literal_str, parse_date_str, parse_date_str_to_ymd, str_date_le_ymd,
    };
    use chrono::NaiveDate;

    // Pre-1970, Unix epoch, leap day, and post-2050 round-trip parity.
    for (y, m, d, expected_epoch) in [
        (1969, 12, 31, -1_i32),
        (1970, 1, 1, 0_i32),
        (2024, 2, 29, 19_782_i32),
        (2099, 12, 31, 47_481_i32),
    ] {
        let nd = NaiveDate::from_ymd_opt(y, m, d).ok_or("valid civil date")?;
        assert_eq!(naive_date_to_epoch_days(nd), expected_epoch);
        assert_eq!(epoch_days_to_naive_date(expected_epoch), Some(nd));
        let ymd = i64::from(y) * 10_000 + i64::from(m) * 100 + i64::from(d);
        assert_eq!(naive_date_to_ymd_i64(nd), ymd);
        assert_eq!(epoch_day_to_ymd_i64(expected_epoch), ymd);
        assert_eq!(parse_date_i64(ymd), Some(nd));
        let compact = naive_date_to_ymd_str(nd);
        let iso = epoch_days_to_iso(expected_epoch).ok_or("iso")?;
        assert_eq!(parse_date_str(&compact), Some(nd));
        assert_eq!(parse_date_str(&iso), Some(nd));
        assert_eq!(parse_date_str_to_ymd(&compact), Some(ymd));
        assert_eq!(parse_date_str_to_ymd(&iso), Some(ymd));
        assert_eq!(parse_date_literal_str(&iso), Some(nd));
    }

    // Zero-allocation `str_date_le_ymd` matches `s.replace('-', "") <= ymd` across edge cases.
    let bound = "20240229";
    for sample in [
        "20240228",
        "20240229",
        "20240301",
        "2024-02-28",
        "2024-02-29",
        "2024-03-01",
        "2024-02-29T09:30:00",
        "2023-12-31",
        "",
    ] {
        let oracle = sample.replace('-', "").as_str() <= bound;
        assert_eq!(
            str_date_le_ymd(sample, bound),
            oracle,
            "mismatch for sample={sample:?}"
        );
    }
    assert_eq!(parse_date_literal_str("2024-02-29T00:00:00"), None);
    Ok(())
}

#[test]
fn stage3_data_pool_trading_date_fidelity_and_visibility_contracts()
-> Result<(), Box<dyn std::error::Error>> {
    use alfars_core::ids::{DataVersion, SchemaVersion};
    use alfars_data::DataPool;

    let version = DataVersion {
        dataset: DatasetHandle(7),
        schema: SchemaVersion::new(1, 0),
        fingerprint: "stage3-price-ver".to_string(),
        created_at: Timestamp::from_micros(0),
        supersedes: None,
    };
    let pool = DataPool::new(version.clone());
    let inst = InstrumentId(42);
    let d1 = Date::from_civil(2024, 1, 2).ok_or("d1")?;
    let d2 = Date::from_civil(2024, 1, 3).ok_or("d2")?;
    let td1 = TradingDate::from_days(u64::from(d1.days()));
    let td2 = TradingDate::from_days(u64::from(d2.days()));

    // Insert succeeds and preserves full TradingDate key (including >u32::MAX values without truncation).
    pool.insert(inst, td1, 12.34)?;
    pool.insert(inst, TradingDate::from_days(u64::from(u32::MAX) + 1), 99.0)?;

    // Research cutoff on d1 admits d1 only, even when window spans [d1, d2].
    let ctx = VisibilityCtx::Research(ResearchCtx::new(ResearchCutoff::on(td1), 0));
    let window = DateRange::new(d1, d2).ok_or("window")?;
    let view = pool.prices(&ctx, &[inst], window)?;
    assert_eq!(view.dates, vec![td1]);
    assert_eq!(view.prices, vec![12.34]);
    assert_eq!(view.data_version, version);

    // Expanding cutoff to d2 without a price for d2 fails closed with PriceUnavailable.
    let ctx_d2 = VisibilityCtx::Research(ResearchCtx::new(ResearchCutoff::on(td2), 0));
    let err = pool.prices(&ctx_d2, &[inst], window);
    assert!(matches!(err, Err(DataError::PriceUnavailable { .. })));
    Ok(())
}

#[test]
fn panel_core_try_new_parallel_validation_reports_first_failing_offset() {
    use alfars_data::PanelCore;

    let dates: Vec<TradingDate> = (0..500u64).map(TradingDate::from_days).collect();
    let instruments: Vec<InstrumentId> = (1..=1000u64).map(InstrumentId).collect();
    let n = dates.len() * instruments.len();
    assert!(n >= 500_000);
    let mut values = vec![1.0f64; n];
    let mut missing = vec![None; n];
    // Inject faults across multiple 65_536-element chunks to exercise rayon parallel validation.
    values[70_000] = f64::INFINITY;
    values[200_000] = 42.0;
    missing[200_000] = Some(MissingReason::Missing);
    values[400_000] = f64::NAN;

    for _ in 0..20 {
        let err = PanelCore::try_new(
            1,
            dates.clone(),
            instruments.clone(),
            values.clone(),
            missing.clone(),
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("offset 70000"),
            "expected deterministic first offset 70000, got: {err}"
        );
    }
}
