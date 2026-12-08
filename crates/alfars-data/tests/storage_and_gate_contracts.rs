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
    pool.insert_events(ds, vec![(inst, events)]);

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
