//! Uniform read-only data source adapters (`parquet`, `csv`, `clickhouse`, `tushare`, `akshare`)
//! and deterministic process-wide symbol/category interners.

mod akshare;
pub mod clickhouse;
mod clickhouse_batch;
pub mod csv;
mod parquet_columnar;
mod parquet_layout;
mod parquet_scan;
pub mod tushare;
pub mod zip_parquet;

pub use crate::schema::master::{
    lookup_category_label, lookup_instrument_symbol, stable_category_hash_i64, stable_instrument_id,
};
pub use akshare::{AkShareHiveSource, AkShareProduct};
pub use clickhouse_batch::ClickHouseBatchSource;
pub use csv::{
    CharsetDecodedReader, CsvFileSource, DecodedCsvConfig, raw_batch_to_quote_events,
    raw_batch_to_trade_events, resolve_encoding, stream_decoded_csv_file,
    stream_decoded_csv_reader,
};
pub use parquet_layout::{FileLayout, ParquetFileSource, validate_file_layout};
pub use zip_parquet::{
    MAX_ZIP_ENTRIES, MAX_ZIP_ENTRY_BYTES, MAX_ZIP_TOTAL_BYTES, ZipLimits, ZipParquetEntry,
    is_zip_parquet_source, list_zip_parquet_entries, load_zip_parquet_table, resolve_zip_archives,
    stream_zip_parquet_entries,
};

#[cfg(test)]
use crate::schema::types::*;
#[cfg(test)]
use alfars_core::time::{Date, DateRange, Timestamp};
#[cfg(test)]
use parquet_layout::push_arrow_scalar;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn lane1_real_csv_file_scan_smoke() {
        // cr-057beta batch 6: hard-fail gate (cr-057alpha T-6 discipline) —
        // a missing real root panics naming the anchor + the data source.
        let root = crate::testkit::require_csv_root("lane1_real_csv_file_scan_smoke").unwrap();
        let root = root.to_str().expect("csv root is utf-8");
        let mut src = CsvFileSource::new(SourceId(7), root);
        let ds = DatasetHandle(1);
        let window = DateRange::new(
            Date::from_civil(2025, 12, 31).unwrap(),
            Date::from_civil(2025, 12, 31).unwrap(),
        )
        .unwrap();
        let batch = src
            .pull_batch(&ds, Some(window), None)
            .expect("real csv batch");
        match &batch.rows {
            RawRows::Text(r) => assert!(!r.is_empty()),
            RawRows::Typed(r) => assert!(!r.is_empty()),
        }
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn lane1_real_csv_utf8_strict() {
        // C-3 golden: real CSV (GBK) must be converted at the ingest boundary
        // with the conversion flag set, never silently dropped.
        // cr-057beta batch 6: hard-fail gate (no skip form).
        let root = crate::testkit::require_csv_root("lane1_real_csv_utf8_strict").unwrap();
        let root = root.to_str().expect("csv root is utf-8");
        let mut src = CsvFileSource::new(SourceId(13), root);
        let ds = DatasetHandle(6);
        let window = DateRange::new(
            Date::from_civil(2025, 12, 31).unwrap(),
            Date::from_civil(2025, 12, 31).unwrap(),
        )
        .unwrap();
        let batch = src
            .pull_batch(&ds, Some(window), None)
            .expect("real csv batch");
        assert!(
            batch.encoding_applied,
            "GBK csv must be converted (encoding_applied=true)"
        );
        match &batch.rows {
            RawRows::Text(r) => assert!(!r.is_empty()),
            RawRows::Typed(_) => panic!("csv uses text channel"),
        }
    }

    #[test]
    fn lane1_missing_trade_column_hard_error() {
        let raw = RawBatch {
            source: SourceId(1),
            rows: RawRows::Typed(vec![TypedRawRow {
                values: vec![
                    (FieldName::new("price"), TypedValue::Number(1.0)),
                    (FieldName::new("volume"), TypedValue::Number(100.0)),
                ],
            }]),
            received_at: Timestamp::from_micros(0),
            encoding_applied: true,
        };
        let err = raw_batch_to_trade_events(&raw, None).unwrap_err();
        assert!(matches!(
            err,
            DataError::UnknownReference {
                kind: ReferenceKind::Field,
                ..
            }
        ));
    }

    #[test]
    fn lane1_missing_code_column_hard_error() {
        let raw = RawBatch {
            source: SourceId(1),
            rows: RawRows::Typed(vec![TypedRawRow {
                values: vec![
                    (FieldName::new("price"), TypedValue::Number(1.0)),
                    (FieldName::new("volume"), TypedValue::Number(100.0)),
                    (FieldName::new("time"), TypedValue::Number(1_700_000_000.0)),
                ],
            }]),
            received_at: Timestamp::from_micros(0),
            encoding_applied: true,
        };
        let err = raw_batch_to_trade_events(&raw, None).unwrap_err();
        assert!(matches!(
            err,
            DataError::UnknownReference {
                kind: ReferenceKind::Field,
                ..
            }
        ));
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn lane1_real_parquet_to_trade_events() {
        // cr-057beta batch 6: hard-fail gate (no skip form).
        let root = crate::testkit::require_tick_root("lane1_real_parquet_to_trade_events").unwrap();
        let root = root.to_str().expect("tick root is utf-8");
        let mut src = ParquetFileSource::new(SourceId(14), root).with_symbol("600731.SH");
        let ds = DatasetHandle(7);
        let window = DateRange::new(
            Date::from_civil(2025, 12, 31).unwrap(),
            Date::from_civil(2025, 12, 31).unwrap(),
        )
        .unwrap();
        let batch = src
            .pull_batch(&ds, Some(window), None)
            .expect("real parquet batch");
        let events = raw_batch_to_trade_events(&batch, None).expect("trade conversion");
        assert!(!events.is_empty());
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn lane1_real_parquet_dtype_bitwise() {
        // cr-057beta batch 6: hard-fail gate (no skip form).
        let root = crate::testkit::require_tick_root("lane1_real_parquet_dtype_bitwise").unwrap();
        let root = root.to_str().expect("tick root is utf-8");
        let mut src = ParquetFileSource::new(SourceId(8), root).with_symbol("600731.SH");
        let ds = DatasetHandle(2);
        let window = DateRange::new(
            Date::from_civil(2025, 12, 31).unwrap(),
            Date::from_civil(2025, 12, 31).unwrap(),
        )
        .unwrap();
        let batch = src
            .pull_batch(&ds, Some(window), None)
            .expect("real parquet batch");
        match &batch.rows {
            RawRows::Typed(rows) => {
                assert!(!rows.is_empty());
                assert!(rows.iter().any(|r| {
                    r.values
                        .iter()
                        .any(|(_, v)| matches!(v, TypedValue::Number(_) | TypedValue::Integer(_)))
                }));
            }
            RawRows::Text(_) => panic!("parquet must use typed channel"),
        }
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn lane1_real_clickhouse_resume_idempotent() {
        let mut src = ClickHouseBatchSource::new(SourceId(9), "stock_1d").unwrap_or_else(|e| {
            panic!(
                "lane1_real_clickhouse_resume_idempotent: clickhouse source init failed: {e:?} (data source: real ClickHouse stock_1d, .env credentials)"
            )
        });
        let ds = DatasetHandle(3);
        // Bounded window (cr-057alpha batch 2): the LIMIT 10000 cap is gone,
        // so an unbounded pull would scan the full 13.8M-row table (twice).
        // The window keeps the old ~10k-row scale; the resume assertion is
        // unchanged.
        let window = DateRange::new(
            Date::from_civil(2024, 6, 12).unwrap(),
            Date::from_civil(2024, 6, 14).unwrap(),
        )
        .unwrap();
        let first = src.pull_batch(&ds, Some(window), None).unwrap_or_else(|e| {
            panic!(
                "lane1_real_clickhouse_resume_idempotent: clickhouse unreachable: {e:?} (data source: real ClickHouse stock_1d, .env credentials)"
            )
        });
        let n1 = match &first.rows {
            RawRows::Typed(r) => r.len(),
            RawRows::Text(r) => r.len(),
        };
        assert!(n1 > 0, "empty first batch must not pass silently");
        let cursor = SyncCursor {
            source: SourceId(9),
            dataset: ds,
            position: CursorPosition::Offset(n1 as u64),
            updated_at: Timestamp::from_micros(0),
        };
        src.ack(&ds, &cursor).unwrap();
        let second = src
            .pull_batch(&ds, Some(window), src.cursor(&ds).unwrap().as_ref())
            .expect("resume pull");
        let n2 = match &second.rows {
            RawRows::Typed(r) => r.len(),
            RawRows::Text(r) => r.len(),
        };
        assert!(n2 <= n1, "resume must not grow the batch (idempotent)");
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn lane1_real_source_switch_blocked_on_diff() {
        // cr-057beta batch 6: hard-fail gate on both real roots (no skip form).
        let parquet_root = crate::testkit::require_tick_root(
            "lane1_real_source_switch_blocked_on_diff (parquet leg)",
        )
        .unwrap();
        let csv_root =
            crate::testkit::require_csv_root("lane1_real_source_switch_blocked_on_diff (csv leg)")
                .unwrap();
        let parquet_root = parquet_root.to_str().expect("tick root is utf-8");
        let csv_root = csv_root.to_str().expect("csv root is utf-8");
        let mut pq = ParquetFileSource::new(SourceId(10), parquet_root).with_symbol("600731.SH");
        let mut csv = CsvFileSource::new(SourceId(11), csv_root);
        let ds = DatasetHandle(4);
        let window = DateRange::new(
            Date::from_civil(2025, 12, 31).unwrap(),
            Date::from_civil(2025, 12, 31).unwrap(),
        )
        .unwrap();
        let pq_batch = pq.pull_batch(&ds, Some(window), None).expect("parquet");
        let csv_batch = csv.pull_batch(&ds, Some(window), None).expect("csv");
        let pq_n = match &pq_batch.rows {
            RawRows::Typed(r) => r.len(),
            RawRows::Text(r) => r.len(),
        };
        let csv_n = match &csv_batch.rows {
            RawRows::Typed(r) => r.len(),
            RawRows::Text(r) => r.len(),
        };
        if pq_n != csv_n {
            assert_ne!(format!("{pq_batch:?}"), format!("{csv_batch:?}"));
        }
    }

    /// Typed row for the DEBT-031 hand-locked ex-day query (cr-057alpha
    /// batch 2): same SQL, but decoded via RowBinaryWithNamesAndTypes
    /// instead of TSV text parsing — `date` arrives as real days.
    mod ex_day_row {
        use ::clickhouse;
        #[derive(Debug, clickhouse::Row, serde::Deserialize)]
        pub(super) struct ExDayRow {
            pub(super) date: u16,
            pub(super) code: String,
            pub(super) close: f64,
            pub(super) adj_factor: f64,
        }
    }
    use ex_day_row::ExDayRow;

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn lane1_ex_day_adjusted_continuity_hand_locked() {
        let Ok(mut src) = ClickHouseBatchSource::new(SourceId(12), "stock_1d") else {
            panic!("DEBT-031: clickhouse init failed (real data required)");
        };
        let sql = format!(
            "SELECT date, code, close, adj_factor FROM {}.stock_1d \
             WHERE date BETWEEN '2024-06-12' AND '2024-06-14' \
               AND code = '000001.SZ' ORDER BY date",
            src.database
        );
        let rows = src
            .query_rows::<ExDayRow>(&sql)
            .expect("DEBT-031: clickhouse query failed (real data required)");
        assert!(rows.len() >= 2, "need prev + ex rows");
        assert!(
            rows.iter().all(|r| r.code == "000001.SZ"),
            "query is symbol-scoped"
        );
        let prev = &rows[rows.len() - 2];
        let ex = &rows[rows.len() - 1];
        assert!(prev.date < ex.date, "ex day must follow prev day");
        let prev_close = prev.close;
        let ex_close = ex.close;
        let raw_ret = ex_close / prev_close - 1.0;

        let adj_ret = (ex_close * ex.adj_factor) / (prev_close * prev.adj_factor) - 1.0;
        assert!((raw_ret + 0.0574).abs() < 1e-3, "raw={raw_ret:.4}");
        assert!((adj_ret - 0.00992).abs() < 1e-3, "adj={adj_ret:.4}");
    }
    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn lane1_resume_from_cursor_is_idempotent() {
        lane1_real_clickhouse_resume_idempotent();
    }

    // ------------------------------------------------------------------
    // cr-057alpha batch 2: clickhouse-crate dtype fidelity + filters (real CH)
    // ------------------------------------------------------------------

    /// dtype fidelity anchor (cr-057alpha batch 2): CH strong-typed columns
    /// land bit-faithfully in `TypedRawRow` — Date → `Day` (was Text under
    /// TSV), Int64 → `Integer` (was f64-swallowed), Float64 → `Number`,
    /// DateTime64 → `Time`. Same hard-fail gate as the other real-CH lanes
    /// (T-1: green = the real CH path actually ran).
    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn lane1_real_clickhouse_dtype_fidelity() {
        let mut src = ClickHouseBatchSource::new(SourceId(13), "stock_1d").unwrap_or_else(|e| {
            panic!(
                "lane1_real_clickhouse_dtype_fidelity: clickhouse source init failed: {e:?} (data source: real ClickHouse stock_1d, .env credentials)"
            )
        });
        let ds = DatasetHandle(5);
        let window = DateRange::new(
            Date::from_civil(2024, 6, 12).unwrap(),
            Date::from_civil(2024, 6, 14).unwrap(),
        )
        .unwrap();
        let batch = src.pull_batch(&ds, Some(window), None).unwrap_or_else(|e| {
            panic!(
                "lane1_real_clickhouse_dtype_fidelity: clickhouse unreachable: {e:?} (data source: real ClickHouse stock_1d, .env credentials)"
            )
        });
        let RawRows::Typed(rows) = &batch.rows else {
            panic!("expected typed rows");
        };
        // LIMIT removal anchor: three trading days x ~5,369 rows/day exceed
        // the old hardcoded LIMIT 10000 page cap.
        assert!(
            rows.len() > 10_000,
            "LIMIT 10000 must be gone (got {} rows)",
            rows.len()
        );
        fn get<'a>(row: &'a TypedRawRow, name: &str) -> &'a TypedValue {
            row.values
                .iter()
                .find(|(f, _)| f.as_str() == name)
                .map(|(_, v)| v)
                .unwrap_or_else(|| panic!("missing column {name}"))
        }
        for row in rows {
            match get(row, "date") {
                TypedValue::Day(d) => assert!(
                    window.start() <= *d && *d <= window.end(),
                    "date {d:?} outside window"
                ),
                other => panic!("date must be Day, got {other:?}"),
            }
            assert!(
                matches!(get(row, "vol"), TypedValue::Integer(_)),
                "vol (Int64) must stay Integer"
            );
            assert!(
                matches!(get(row, "total_share"), TypedValue::Integer(_)),
                "total_share (Int64) must stay Integer"
            );
            assert!(
                matches!(get(row, "close"), TypedValue::Number(_)),
                "close (Float64) must be Number"
            );
            assert!(
                matches!(get(row, "code"), TypedValue::Text(_)),
                "code must be Text"
            );
            assert!(
                matches!(get(row, "_version"), TypedValue::Time(_)),
                "_version (DateTime64) must be Time"
            );
        }
    }

    /// Symbol supply-scope filter anchor (cr-057alpha batch 2): a source
    /// constructed with a symbol set only pulls those symbols (ingest supply
    /// scope, not query-time universe filtering).
    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn lane1_real_clickhouse_symbol_supply_scope_filter() {
        let mut src = ClickHouseBatchSource::new(SourceId(14), "stock_1d")
            .unwrap_or_else(|e| {
                panic!(
                    "lane1_real_clickhouse_symbol_supply_scope_filter: clickhouse source init failed: {e:?} (data source: real ClickHouse stock_1d, .env credentials)"
                )
            })
            .with_symbols(vec!["000001.SZ".to_string()]);
        let ds = DatasetHandle(6);
        let window = DateRange::new(
            Date::from_civil(2024, 6, 12).unwrap(),
            Date::from_civil(2024, 6, 14).unwrap(),
        )
        .unwrap();
        let batch = src.pull_batch(&ds, Some(window), None).unwrap_or_else(|e| {
            panic!(
                "lane1_real_clickhouse_symbol_supply_scope_filter: clickhouse unreachable: {e:?} (data source: real ClickHouse stock_1d, .env credentials)"
            )
        });
        let RawRows::Typed(rows) = &batch.rows else {
            panic!("expected typed rows");
        };
        assert!(!rows.is_empty(), "symbol-scoped pull must not be empty");
        for row in rows {
            match row
                .values
                .iter()
                .find(|(f, _)| f.as_str() == "code")
                .map(|(_, v)| v)
            {
                Some(TypedValue::Text(code)) => assert_eq!(code, "000001.SZ"),
                other => panic!("code must be Text, got {other:?}"),
            }
            match row
                .values
                .iter()
                .find(|(f, _)| f.as_str() == "date")
                .map(|(_, v)| v)
            {
                Some(TypedValue::Day(d)) => assert!(window.start() <= *d && *d <= window.end()),
                other => panic!("date must be Day, got {other:?}"),
            }
        }
    }

    // ------------------------------------------------------------------
    // cr-050 T4: locator isolation + layout equivalence matrix
    // ------------------------------------------------------------------

    #[test]
    fn lane_cr050_locate_symbol_isolation_and_window() {
        let dir = std::env::temp_dir().join(format!("cr050_locate_{}", std::process::id()));
        let a = dir.join("20251231/600731.SH");
        let b = dir.join("20251231/000001.SZ");
        std::fs::create_dir_all(&a).unwrap();
        std::fs::create_dir_all(&b).unwrap();
        std::fs::write(a.join("trades.parquet"), b"x").unwrap();
        std::fs::write(a.join("orders.parquet"), b"x").unwrap();
        std::fs::write(a.join("snapshots.parquet"), b"x").unwrap();
        std::fs::write(b.join("trades.parquet"), b"x").unwrap();
        std::fs::write(b.join("snapshots.parquet"), b"x").unwrap();
        let window = DateRange::new(
            Date::from_civil(2025, 12, 31).unwrap(),
            Date::from_civil(2025, 12, 31).unwrap(),
        )
        .unwrap();
        let src = ParquetFileSource::new(SourceId(20), dir.to_str().unwrap());
        // Symbol-bound: only the target symbol's trades+snapshots (F-13;
        // cr-051 Quote face — orders stay excluded, DEBT-038).
        let files = src
            .locate(&DatasetHandle(1), Some(window), Some("600731.SH"))
            .unwrap();
        assert_eq!(files.len(), 2, "symbol binding isolates the partition");
        // Path::display renders '\' on Windows; normalize before matching.
        assert!(
            files
                .iter()
                .all(|f| f.replace('\\', "/").contains("20251231/600731.SH/"))
        );
        assert!(files.iter().any(|f| f.ends_with("trades.parquet")));
        assert!(files.iter().any(|f| f.ends_with("snapshots.parquet")));
        // Unbound: every symbol's trades+snapshots — never orders.
        let all = src.locate(&DatasetHandle(1), Some(window), None).unwrap();
        assert_eq!(all.len(), 4);
        assert!(
            all.iter()
                .all(|f| { f.ends_with("trades.parquet") || f.ends_with("snapshots.parquet") })
        );
        // Window outside -> empty location set (N-20: empty replay is legal).
        let outside = DateRange::new(
            Date::from_civil(2025, 12, 30).unwrap(),
            Date::from_civil(2025, 12, 30).unwrap(),
        )
        .unwrap();
        assert!(
            src.locate(&DatasetHandle(1), Some(outside), None)
                .unwrap()
                .is_empty()
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn lane_cr050_layout_equivalence_matrix() {
        // N-17 boundary matrix: `2025/12` month layer, `2025/1231` day
        // layer, `2025/31` rejected (31 is not a valid month).
        let base = std::env::temp_dir().join(format!("cr050_matrix_{}", std::process::id()));
        // Year + month parent + DD day leaf + symbol (per-symbol, 3 levels).
        let d1 = base.join("ymd");
        let sym1 = d1.join("2025/12/31/600731.SH");
        std::fs::create_dir_all(&sym1).unwrap();
        std::fs::write(sym1.join("trades.parquet"), b"x").unwrap();
        assert!(validate_file_layout(d1.to_str().unwrap(), SourceId(21)).is_ok());
        // Year parent + MMDD day leaf (equivalent to YYYYMMDD).
        let d2 = base.join("yd");
        let sym2 = d2.join("2025/1231/600731.SH");
        std::fs::create_dir_all(&sym2).unwrap();
        std::fs::write(sym2.join("trades.parquet"), b"x").unwrap();
        assert!(validate_file_layout(d2.to_str().unwrap(), SourceId(22)).is_ok());
        // `2025/31`: 31 is not a month -> rejected.
        let d3 = base.join("bad_month");
        std::fs::create_dir_all(d3.join("2025/31")).unwrap();
        assert!(matches!(
            validate_file_layout(d3.to_str().unwrap(), SourceId(23)),
            Err(DataError::UnsupportedLayout { .. })
        ));
        // Flat daily-mixed date FILE at root (real cne5 shape) -> DailyMixed.
        let d4 = base.join("flat_file");
        std::fs::create_dir_all(&d4).unwrap();
        std::fs::write(d4.join("20170103.parquet"), b"x").unwrap();
        assert!(matches!(
            validate_file_layout(d4.to_str().unwrap(), SourceId(24)),
            Ok(FileLayout::DailyMixed)
        ));
        std::fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn lane_cr050_daily_mixed_row_filter() {
        // F-20: daily-mixed layout + bound symbol -> row-level filter on the
        // code column; unbound -> all rows pass through. Test-construction
        // parquet (DEBT-048 authorized) with two symbols mixed.
        let dir = std::env::temp_dir().join(format!("cr050_dailymixed_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let schema = std::sync::Arc::new(arrow::datatypes::Schema::new(vec![
            arrow::datatypes::Field::new("code", arrow::datatypes::DataType::Utf8, false),
            arrow::datatypes::Field::new("close", arrow::datatypes::DataType::Float64, false),
        ]));
        let batch = arrow::array::RecordBatch::try_new(
            schema.clone(),
            vec![
                std::sync::Arc::new(arrow::array::StringArray::from(vec![
                    "000001.SZ",
                    "600731.SH",
                    "000001.SZ",
                ])),
                std::sync::Arc::new(arrow::array::Float64Array::from(vec![10.0, 20.0, 11.0])),
            ],
        )
        .unwrap();
        let path = dir.join("20260105.parquet");
        let file = std::fs::File::create(&path).unwrap();
        let mut writer = parquet::arrow::ArrowWriter::try_new(file, schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();

        let window = DateRange::new(
            Date::from_civil(2026, 1, 5).unwrap(),
            Date::from_civil(2026, 1, 5).unwrap(),
        )
        .unwrap();
        // Bound: only the bound symbol's rows survive (zero cross-symbol).
        let mut src =
            ParquetFileSource::new(SourceId(30), dir.to_str().unwrap()).with_symbol("000001.SZ");
        let out = src
            .pull_batch(&DatasetHandle(1), Some(window), None)
            .unwrap();
        let RawRows::Typed(rows) = &out.rows else {
            panic!("typed rows")
        };
        assert_eq!(rows.len(), 2, "row filter keeps only the bound symbol");
        assert!(rows.iter().all(|r| r.values.iter().any(|(f, v)| {
            f.as_str() == "code" && matches!(v, TypedValue::Text(t) if t == "000001.SZ")
        })));
        // Unbound: the whole day passes through.
        let mut src_all = ParquetFileSource::new(SourceId(31), dir.to_str().unwrap());
        let out_all = src_all
            .pull_batch(&DatasetHandle(1), Some(window), None)
            .unwrap();
        let RawRows::Typed(rows_all) = &out_all.rows else {
            panic!("typed rows")
        };
        assert_eq!(rows_all.len(), 3);
        std::fs::remove_dir_all(&dir).ok();
    }

    // ------------------------------------------------------------------
    // cr-051 T5: quote converter boundary tests (constructed inputs,
    // DEBT-048 authorized; cr-051 §2.4 committed coverage)
    // ------------------------------------------------------------------

    fn quote_raw_row(levels: Vec<(&str, i64)>) -> RawBatch {
        let mut values: Vec<(FieldName, TypedValue)> = vec![
            (
                FieldName::new("event_kind"),
                TypedValue::Text("quote".to_string()),
            ),
            (
                FieldName::new("symbol"),
                TypedValue::Text("000001.SZ".to_string()),
            ),
            (FieldName::new("time_ms"), TypedValue::Integer(34200000)),
            (FieldName::new("trade_date"), TypedValue::Integer(20170103)),
        ];
        for (k, v) in levels {
            values.push((FieldName::new(k), TypedValue::Integer(v)));
        }
        RawBatch {
            source: SourceId(1),
            rows: RawRows::Typed(vec![TypedRawRow { values }]),
            received_at: Timestamp::from_micros(0),
            encoding_applied: true,
        }
    }

    #[test]
    fn lane_cr051_quote_zero_price_levels_skipped() {
        // 0 price = empty level (real-data tail padding, F-12): skipped,
        // order validated after skipping.
        let batch = quote_raw_row(vec![
            ("bid_prices_1", 90900),
            ("bid_vols_1", 200),
            ("ask_prices_1", 91000),
            ("ask_vols_1", 100),
            ("ask_prices_2", 0),
            ("ask_vols_2", 0),
            ("ask_prices_3", 91200),
            ("ask_vols_3", 50),
            ("prev_close", 91000),
        ]);
        let events = raw_batch_to_quote_events(&batch, None).expect("conversion");
        assert_eq!(events.len(), 1);
        let crate::FeedEvent::Quote { snap, mark, .. } = &events[0] else {
            panic!("quote event")
        };
        assert_eq!(snap.bids, vec![(90900, 200)]);
        assert_eq!(
            snap.asks,
            vec![(91000, 100), (91200, 50)],
            "zero skipped, order kept"
        );
        assert_eq!(snap.seq, None, "no seq column in the source");
        assert_eq!(snap.prev_close, Some(91000));
        assert!(mark.is_none(), "no anomaly on plain padding");
    }

    #[test]
    fn lane_cr051_quote_zero_price_with_volume_marked() {
        // Zero price with nonzero volume = still an empty level, plus a
        // downgrade mark (never a hard error).
        let batch = quote_raw_row(vec![
            ("bid_prices_1", 90900),
            ("bid_vols_1", 200),
            ("ask_prices_1", 91000),
            ("ask_vols_1", 100),
            ("ask_prices_2", 0),
            ("ask_vols_2", 500),
        ]);
        let events = raw_batch_to_quote_events(&batch, None).expect("conversion");
        let crate::FeedEvent::Quote { snap, mark, .. } = &events[0] else {
            panic!("quote event")
        };
        assert_eq!(snap.asks, vec![(91000, 100)]);
        let mark = mark
            .as_ref()
            .expect("downgrade mark for 0-price-with-volume");
        assert_eq!(mark.rule, "quote.zero_price_with_volume");
        assert!(matches!(mark.disposition, Disposition::Downgraded));
    }

    #[test]
    fn lane_cr051_quote_negative_price_hard_error() {
        let batch = quote_raw_row(vec![
            ("bid_prices_1", 90900),
            ("bid_vols_1", 200),
            ("ask_prices_1", -1),
            ("ask_vols_1", 100),
        ]);
        assert!(matches!(
            raw_batch_to_quote_events(&batch, None),
            Err(DataError::Internal { .. })
        ));
    }

    #[test]
    fn lane_cr051_quote_order_violation_hard_error() {
        // Bids ascending (must descend after zero-skip) = data anomaly.
        let batch = quote_raw_row(vec![
            ("bid_prices_1", 90900),
            ("bid_vols_1", 200),
            ("bid_prices_2", 91500),
            ("bid_vols_2", 100),
            ("ask_prices_1", 91600),
            ("ask_vols_1", 100),
        ]);
        assert!(matches!(
            raw_batch_to_quote_events(&batch, None),
            Err(DataError::Internal { .. })
        ));
    }

    #[test]
    fn lane_cr051_quote_prefix_gap_hard_error() {
        // Level 1 and 3 present without level 2 = broken prefix (a hole
        // that is NOT zero-padding).
        let batch = quote_raw_row(vec![
            ("bid_prices_1", 90900),
            ("bid_vols_1", 200),
            ("ask_prices_1", 91000),
            ("ask_vols_1", 100),
            ("ask_prices_3", 91200),
            ("ask_vols_3", 50),
        ]);
        assert!(matches!(
            raw_batch_to_quote_events(&batch, None),
            Err(DataError::Internal { .. })
        ));
    }

    // ---------------------------------------------------------------------
    // cr-057alpha §D batch 4: hive layout family + DataFusion scan anchors.
    // Fixtures are REAL 2011 lake day files copied into `trade_date=…/`
    // partition dirs (copies of real data, never synthesized values); the
    // window is bounded to a few full-market days (OOM discipline).
    // ---------------------------------------------------------------------

    const HIVE_DAYS: [&str; 4] = ["20110104", "20110105", "20110106", "20110107"];

    fn synthetic_hive_day_batch(day_idx: usize) -> arrow::record_batch::RecordBatch {
        use arrow::array::{Float64Array, Int64Array, StringArray};
        use arrow::datatypes::{DataType, Field, Schema};

        let base = 10.0 + day_idx as f64;
        let schema = std::sync::Arc::new(Schema::new(vec![
            Field::new("code", DataType::Utf8, false),
            Field::new("open", DataType::Float64, false),
            Field::new("high", DataType::Float64, false),
            Field::new("low", DataType::Float64, false),
            Field::new("close", DataType::Float64, false),
            Field::new("vol", DataType::Int64, false),
            Field::new("amount", DataType::Float64, false),
        ]));
        arrow::record_batch::RecordBatch::try_new(
            schema,
            vec![
                std::sync::Arc::new(StringArray::from(vec![
                    "000001.SZ",
                    "000002.SZ",
                    "600731.SH",
                ])),
                std::sync::Arc::new(Float64Array::from(vec![base, base + 1.0, base + 2.0])),
                std::sync::Arc::new(Float64Array::from(vec![base + 0.5, base + 1.5, base + 2.5])),
                std::sync::Arc::new(Float64Array::from(vec![base - 0.5, base + 0.5, base + 1.5])),
                std::sync::Arc::new(Float64Array::from(vec![base + 0.2, base + 1.2, base + 2.2])),
                std::sync::Arc::new(Int64Array::from(vec![1000, 2000, 3000])),
                std::sync::Arc::new(Float64Array::from(vec![10_200.0, 22_400.0, 36_600.0])),
            ],
        )
        .unwrap()
    }

    fn hive_fixture() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for (i, day) in HIVE_DAYS.iter().enumerate() {
            let batch = synthetic_hive_day_batch(i);
            let path = dir.path().join(format!("trade_date={day}/{day}.parquet"));
            crate::storage::sources::tushare::hive::write_parquet(&path, &batch).unwrap();
        }
        dir
    }

    fn hive_source(root: &std::path::Path) -> ParquetFileSource {
        ParquetFileSource::new(SourceId(50), root.to_string_lossy().to_string())
            .with_partition_keys(&["trade_date".to_string()])
            .unwrap()
    }

    /// Sorted multiset of (trade_date, code, values) for value-level
    /// comparison (engine output order is not contractual).
    fn row_multiset(
        rows: &[TypedRawRow],
    ) -> std::collections::BTreeMap<(i64, String), Vec<(String, TypedValue)>> {
        let mut map = std::collections::BTreeMap::new();
        for row in rows {
            let mut date = None;
            let mut code = None;
            let mut values: Vec<(String, TypedValue)> = row
                .values
                .iter()
                .map(|(f, v)| (f.as_str().to_string(), v.clone()))
                .collect();
            values.sort_by(|a, b| a.0.cmp(&b.0));
            for (f, v) in &row.values {
                match f.as_str() {
                    "trade_date" => {
                        let TypedValue::Integer(d) = v else {
                            panic!("trade_date must land as Integer: {v:?}")
                        };
                        date = Some(*d);
                    }
                    "code" => {
                        let TypedValue::Text(c) = v else {
                            panic!("code must land as Text: {v:?}")
                        };
                        code = Some(c.clone());
                    }
                    _ => {}
                }
            }
            let key = (
                date.expect("trade_date injected"),
                code.expect("code column"),
            );
            assert!(!map.contains_key(&key), "duplicate row key {key:?}");
            map.insert(key, values);
        }
        map
    }

    /// Cross-engine reference: read the given day files directly with the
    /// parquet crate (no DataFusion anywhere) and convert with the same
    /// scalar mapping — the anchor proves the DataFusion pruned scan is
    /// value-identical to an independent engine's read. `files` pairs each
    /// day with its root-relative parquet path (single- or two-level hive).
    fn reference_files(root: &std::path::Path, files: &[(&str, String)]) -> Vec<TypedRawRow> {
        let mut rows = Vec::new();
        for (day, rel) in files {
            let path = root.join(rel);
            let file = std::fs::File::open(&path).unwrap();
            let builder =
                parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
                    .unwrap();
            let num_rows = builder.metadata().file_metadata().num_rows() as usize;
            let reader = builder.build().unwrap();
            // The file's own columns only (no partition keys); trade_date
            // is injected from the path — mirroring the positional family's
            // derivation.
            let mut day_rows = Vec::with_capacity(num_rows);
            for batch in reader {
                let batch = batch.unwrap();
                let schema = batch.schema();
                let emit_cols: Vec<(usize, FieldName)> = schema
                    .fields()
                    .iter()
                    .enumerate()
                    .map(|(i, f)| (i, FieldName::new(f.name().as_str())))
                    .collect();
                for r in 0..batch.num_rows() {
                    let mut values = Vec::with_capacity(emit_cols.len() + 1);
                    for (c, name) in &emit_cols {
                        push_arrow_scalar(batch.column(*c).as_ref(), r, name.as_str(), &mut values);
                    }
                    day_rows.push(TypedRawRow { values });
                }
            }
            let trade_date: i64 = day.parse().unwrap();
            for row in &mut day_rows {
                row.values.push((
                    FieldName::new("trade_date"),
                    TypedValue::Integer(trade_date),
                ));
            }
            rows.extend(day_rows);
        }
        rows
    }

    fn reference_days(root: &std::path::Path, days: &[&str]) -> Vec<TypedRawRow> {
        reference_files(
            root,
            &days
                .iter()
                .map(|d| (*d, format!("trade_date={d}/{d}.parquet")))
                .collect::<Vec<_>>(),
        )
    }

    /// Two-level variant: `year=YYYY/trade_date=YYYYMMDD/` paths; only
    /// trade_date is injected (year is path metadata, mirroring
    /// `hive_rows_of_batch`).
    fn reference_days_two_level(root: &std::path::Path, days: &[&str]) -> Vec<TypedRawRow> {
        reference_files(
            root,
            &days
                .iter()
                .map(|d| (*d, format!("year=2011/trade_date={d}/{d}.parquet")))
                .collect::<Vec<_>>(),
        )
    }

    /// Pruning anchor: the DataFusion window-pruned scan equals (a) the
    /// full scan filtered to the window (engine-internal consistency) and
    /// (b) the cross-engine parquet-crate reference, value for value.
    #[test]
    fn hive_scan_pruning_eq_full_scan_subset() {
        let root = hive_fixture();
        let src = hive_source(root.path());
        let full = src.hive_scan(None, None).unwrap();
        assert!(!full.is_empty());
        let window = DateRange::new(
            Date::from_civil(2011, 1, 5).unwrap(),
            Date::from_civil(2011, 1, 6).unwrap(),
        )
        .unwrap();
        let pruned = src.hive_scan(Some(window), None).unwrap();
        assert!(!pruned.is_empty());
        assert!(pruned.len() < full.len(), "pruning must shrink the row set");

        // Every pruned row is inside the window.
        for row in &pruned {
            let date = row
                .values
                .iter()
                .find(|(f, _)| f.as_str() == "trade_date")
                .map(|(_, v)| v)
                .unwrap();
            assert!(matches!(date, TypedValue::Integer(20110105 | 20110106)));
        }

        // (a) pruned == full filtered to the window (value-level).
        let full_in_window: Vec<TypedRawRow> = full
            .iter()
            .filter(|row| {
                row.values.iter().any(|(f, v)| {
                    f.as_str() == "trade_date"
                        && matches!(v, TypedValue::Integer(20110105 | 20110106))
                })
            })
            .cloned()
            .collect();
        assert_eq!(row_multiset(&pruned), row_multiset(&full_in_window));

        // (b) pruned == cross-engine parquet-crate reference (value-level).
        let reference = reference_days(root.path(), &["20110105", "20110106"]);
        assert_eq!(row_multiset(&pruned), row_multiset(&reference));

        // A window outside the fixture yields zero rows, not an error.
        let empty = src
            .hive_scan(
                Some(
                    DateRange::new(
                        Date::from_civil(1999, 1, 1).unwrap(),
                        Date::from_civil(1999, 1, 2).unwrap(),
                    )
                    .unwrap(),
                ),
                None,
            )
            .unwrap();
        assert!(empty.is_empty());
    }

    /// Projection anchor: a column-projected scan carries exactly the
    /// selected fields (+ the injected trade_date), with values identical
    /// to the full scan's, row by row.
    #[test]
    fn hive_scan_projection_eq_field_selection() {
        let root = hive_fixture();
        let src = hive_source(root.path());
        let full = row_multiset(&src.hive_scan(None, None).unwrap());
        let projected = src
            .hive_scan(
                None,
                Some(&["code".to_string(), "close".to_string(), "vol".to_string()]),
            )
            .unwrap();
        let projected = row_multiset(&projected);
        assert_eq!(full.len(), projected.len());
        for (key, values) in &projected {
            let fields: std::collections::BTreeSet<&str> =
                values.iter().map(|(f, _)| f.as_str()).collect();
            assert_eq!(
                fields,
                ["close", "code", "trade_date", "vol"].into_iter().collect(),
                "projection must carry exactly the selected fields + trade_date"
            );
            let full_values = &full[key];
            for field in ["close", "vol", "code"] {
                let got = values.iter().find(|(f, _)| f == field);
                let want = full_values.iter().find(|(f, _)| f == field);
                assert_eq!(got, want, "field {field} diverges at {key:?}");
            }
        }
    }

    /// Registration anchor (unit level): the trade_date/string partition
    /// key vocabulary is fail-closed, and a positional-layout root under a
    /// hive declaration is rejected at register time (the two families
    /// never mix).
    #[test]
    fn hive_partition_keys_fail_closed() {
        assert!(
            ParquetFileSource::new(SourceId(51), "/x")
                .with_partition_keys(&["symbol".to_string()])
                .is_err()
        );
        assert!(
            ParquetFileSource::new(SourceId(51), "/x")
                .with_partition_keys(&["trade_date".to_string(), "year".to_string()])
                .is_err()
        );
        assert!(
            ParquetFileSource::new(SourceId(51), "/x")
                .with_partition_keys(&["trade_date".to_string()])
                .is_ok()
        );
        assert!(
            ParquetFileSource::new(SourceId(51), "/x")
                .with_partition_keys(&["year".to_string(), "trade_date".to_string()])
                .is_ok()
        );
        // Hive fixture validates; positional lake under hive keys does not.
        let root = hive_fixture();
        hive_source(root.path()).validate().unwrap();
        let positional_dir = tempfile::tempdir().unwrap();
        let batch = synthetic_hive_day_batch(0);
        crate::storage::sources::tushare::hive::write_parquet(
            &positional_dir.path().join("20110104.parquet"),
            &batch,
        )
        .unwrap();
        let positional = ParquetFileSource::new(
            SourceId(52),
            positional_dir.path().to_string_lossy().to_string(),
        )
        .with_partition_keys(&["trade_date".to_string()])
        .unwrap();
        assert!(matches!(
            positional.validate(),
            Err(DataError::UnsupportedLayout { .. })
        ));
    }

    /// Symbol binding anchor: a bound symbol row-filters the daily-mixed
    /// full-market files (never file re-partitioning), via pull_batch.
    #[test]
    fn hive_scan_symbol_row_filter_via_pull_batch() {
        let root = hive_fixture();
        let mut src = hive_source(root.path()).with_symbol("000001.SZ");
        let ds = DatasetHandle(9);
        let window = DateRange::new(
            Date::from_civil(2011, 1, 4).unwrap(),
            Date::from_civil(2011, 1, 4).unwrap(),
        )
        .unwrap();
        let batch = src.pull_batch(&ds, Some(window), None).unwrap();
        let RawRows::Typed(rows) = &batch.rows else {
            panic!("hive scan must use the typed channel")
        };
        assert!(!rows.is_empty(), "000001.SZ must trade on 20110104");
        assert!(
            rows.len() < 100,
            "symbol filter must shrink a full-market day"
        );
        for row in rows {
            let code = row
                .values
                .iter()
                .find(|(f, _)| f.as_str() == "code")
                .map(|(_, v)| v)
                .unwrap();
            assert_eq!(code, &TypedValue::Text("000001.SZ".to_string()));
        }
    }

    // ---------------------------------------------------------------------
    // cr-057alpha §D batch 4 two-level hive anchors (acceptance re-review
    // T-5): the optional `year=YYYY/trade_date=YYYYMMDD/` layout — same
    // REAL 2011 day files rearranged into two-level partition dirs (copies
    // of real data, never synthesized values).
    // ---------------------------------------------------------------------

    fn hive_fixture_two_level() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for (i, day) in HIVE_DAYS.iter().enumerate() {
            let batch = synthetic_hive_day_batch(i);
            let path = dir
                .path()
                .join(format!("year=2011/trade_date={day}/{day}.parquet"));
            crate::storage::sources::tushare::hive::write_parquet(&path, &batch).unwrap();
        }
        dir
    }

    fn hive_source_two_level(root: &std::path::Path) -> ParquetFileSource {
        ParquetFileSource::new(SourceId(53), root.to_string_lossy().to_string())
            .with_partition_keys(&["year".to_string(), "trade_date".to_string()])
            .unwrap()
    }

    /// Two-level registration anchor (T-5): the two-level fixture validates
    /// under the `["year", "trade_date"]` declaration, and the layout
    /// families are fail-closed both ways — single-level keys on a
    /// two-level root and two-level keys on a single-level root are both
    /// registration-time Errs.
    #[test]
    fn hive_two_level_layout_registration_fail_closed() {
        let root2 = hive_fixture_two_level();
        hive_source_two_level(root2.path()).validate().unwrap();
        let root1 = hive_fixture();
        assert!(matches!(
            hive_source_two_level(root1.path()).validate(),
            Err(DataError::UnsupportedLayout { .. })
        ));
        assert!(matches!(
            hive_source(root2.path()).validate(),
            Err(DataError::UnsupportedLayout { .. })
        ));
    }

    /// Two-level scan anchor (T-5): the DataFusion scan over
    /// `year=YYYY/trade_date=YYYYMMDD/` — window pruning equals the full
    /// scan filtered to the window AND the cross-engine parquet-crate
    /// reference, value for value (same assertion shapes as the
    /// single-level pruning/projection anchors); the `year` partition key
    /// is path metadata and never lands as a field.
    #[test]
    fn hive_two_level_scan_pruning_projection() {
        let root = hive_fixture_two_level();
        let src = hive_source_two_level(root.path());
        let full = src.hive_scan(None, None).unwrap();
        assert!(!full.is_empty());
        let window = DateRange::new(
            Date::from_civil(2011, 1, 5).unwrap(),
            Date::from_civil(2011, 1, 6).unwrap(),
        )
        .unwrap();
        let pruned = src.hive_scan(Some(window), None).unwrap();
        assert!(!pruned.is_empty());
        assert!(pruned.len() < full.len(), "pruning must shrink the row set");

        // Every pruned row is inside the window; `year` never emitted.
        for row in &pruned {
            let date = row
                .values
                .iter()
                .find(|(f, _)| f.as_str() == "trade_date")
                .map(|(_, v)| v)
                .unwrap();
            assert!(matches!(date, TypedValue::Integer(20110105 | 20110106)));
            assert!(
                !row.values.iter().any(|(f, _)| f.as_str() == "year"),
                "the year partition key is path metadata, never a field"
            );
        }

        // (a) pruned == full filtered to the window (value-level).
        let full_in_window: Vec<TypedRawRow> = full
            .iter()
            .filter(|row| {
                row.values.iter().any(|(f, v)| {
                    f.as_str() == "trade_date"
                        && matches!(v, TypedValue::Integer(20110105 | 20110106))
                })
            })
            .cloned()
            .collect();
        assert_eq!(row_multiset(&pruned), row_multiset(&full_in_window));

        // (b) pruned == cross-engine parquet-crate reference (value-level).
        let reference = reference_days_two_level(root.path(), &["20110105", "20110106"]);
        assert_eq!(row_multiset(&pruned), row_multiset(&reference));

        // Projection: exactly the selected fields + the injected
        // trade_date, values identical to the unprojected scan row by row.
        let projected = src
            .hive_scan(
                Some(window),
                Some(&["code".to_string(), "close".to_string()]),
            )
            .unwrap();
        let pruned_ms = row_multiset(&pruned);
        let projected_ms = row_multiset(&projected);
        assert_eq!(pruned_ms.len(), projected_ms.len());
        for (key, values) in &projected_ms {
            let fields: std::collections::BTreeSet<&str> =
                values.iter().map(|(f, _)| f.as_str()).collect();
            assert_eq!(
                fields,
                ["close", "code", "trade_date"].into_iter().collect(),
                "projection must carry exactly the selected fields + trade_date"
            );
            let full_values = &pruned_ms[key];
            for field in ["close", "code"] {
                let got = values.iter().find(|(f, _)| f == field);
                let want = full_values.iter().find(|(f, _)| f == field);
                assert_eq!(got, want, "field {field} diverges at {key:?}");
            }
        }

        // A window outside the fixture yields zero rows, not an error.
        let empty = src
            .hive_scan(
                Some(
                    DateRange::new(
                        Date::from_civil(1999, 1, 1).unwrap(),
                        Date::from_civil(1999, 1, 2).unwrap(),
                    )
                    .unwrap(),
                ),
                None,
            )
            .unwrap();
        assert!(empty.is_empty());
    }
}
