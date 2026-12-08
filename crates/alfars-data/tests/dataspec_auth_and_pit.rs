//! v0.13.0 L1 `alfars-data` DataSpec unit & integration tests:
//! - AF-120: Non-dropping partial `DataSpec.rename` with target-override collision safety
//! - AF-135: String predicate snake_case aliases (`starts_with`, `ends_with`, `contains`)
//! - AF-130: Causal string-column panel lookup on `InMemoryTableSource` & `AssembledDataEnv`
//! - AF-131: `FuturesRollJoin` `sub_dominant`, `<slot>_dte`, optional `expiry_col` (`YYMM` + CZCE),
//!   and strictly causal forward-adjusted `roll_factor` / `roll_adj_{open,high,low,close}`
//! - AF-147: Pure declarative read-only ClickHouse `TableSource` (SQL builder, injection/DML/window
//!   rejection, native date literals, credential-free fingerprint/cache key, redaction,
//!   and in-process HTTP mock server with real Parquet payload + `?readonly=1` + cache hit)

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use arrow::array::{Array, Float64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use chrono::NaiveDate;
use parquet::arrow::ArrowWriter;

use alfars_core::ids::SourceId;
use alfars_data::panel::dataspec::{
    ClickHouseDateFormat, ClickHouseTableSpec, DataSpec, DataTable, DslEvalContext,
    FuturesRollJoin, InMemoryEnvOptions, InMemoryTableSource, JoinSpec, SourceRef, TableSource,
    assemble_in_memory_env, assemble_no_foreign, build_clickhouse_select_sql,
    compute_clickhouse_cache_key, ensure_readonly_url, eval_dsl_bool_mask, fingerprint_source,
    load_clickhouse_table_with_env, parse_contract_expiry_date, redact_sensitive,
    validate_ch_ident, validate_ch_table_ident, validate_ch_where_clause,
};
use alfars_data::{DataError, SourceSchemaMap};

fn d(y: i32, m: u32, day: u32) -> NaiveDate {
    NaiveDate::from_ymd_opt(y, m, day).expect("valid date")
}

fn str_vec(table: &DataTable, col: &str) -> Vec<Option<String>> {
    let arr = table.column(col).expect("missing col").to_str_array();
    (0..arr.len())
        .map(|i| (!arr.is_null(i)).then(|| arr.value(i).to_string()))
        .collect()
}

fn f64_vec(table: &DataTable, col: &str) -> Vec<Option<f64>> {
    let (v, m) = table.column(col).expect("missing col").to_f64_with_valid();
    v.into_iter()
        .zip(m)
        .map(|(x, ok)| (ok != 0 && x.is_finite()).then_some(x))
        .collect()
}

fn assert_bit_exact_opt_slice(actual: &[Option<f64>], expected: &[Option<f64>]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        match (a, e) {
            (None, None) => {}
            (Some(av), Some(ev)) => {
                assert_eq!(
                    av.to_bits(),
                    ev.to_bits(),
                    "bit-exact mismatch at index {i}: actual={av} expected={ev}"
                );
            }
            _ => assert_eq!(a, e, "nullness mismatch at index {i}"),
        }
    }
}

fn assert_close(actual: Option<f64>, expected: f64, tol: f64) {
    let v = actual.expect("expected finite value");
    assert!(
        (v - expected).abs() <= tol,
        "expected {expected} ± {tol}, got {v}"
    );
}

fn make_primary_batch(rows: &[(&str, &str, f64)]) -> RecordBatch {
    let syms: Vec<&str> = rows.iter().map(|r| r.0).collect();
    let dts: Vec<&str> = rows.iter().map(|r| r.1).collect();
    let closes: Vec<f64> = rows.iter().map(|r| r.2).collect();
    RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("close", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(syms)),
            Arc::new(StringArray::from(dts)),
            Arc::new(Float64Array::from(closes)),
        ],
    )
    .expect("valid batch")
}

// ---------------------------------------------------------------------------
// 1. AF-120: Non-dropping partial DataSpec.rename
// ---------------------------------------------------------------------------

#[test]
fn test_af120_partial_rename_preserves_unmentioned_columns_and_overrides_target() {
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("close", DataType::Float64, false),
            Field::new("dominant_close", DataType::Float64, false),
            Field::new("dominant_high", DataType::Float64, false),
            Field::new("dominant_low", DataType::Float64, false),
            Field::new("dominant_vol", DataType::Float64, false),
            Field::new("dominant_oi", DataType::Float64, false),
            Field::new("dominant_contract", DataType::Utf8, false),
            Field::new("roll_adj_ret", DataType::Float64, false),
            Field::new("is_roll_day", DataType::Float64, false),
            Field::new("adj_factor", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["RB", "RB"])),
            Arc::new(StringArray::from(vec!["20240102", "20240103"])),
            Arc::new(Float64Array::from(vec![100.0, 101.0])), // stale primary close
            Arc::new(Float64Array::from(vec![4000.0, 4040.0])), // dominant close to override "close"
            Arc::new(Float64Array::from(vec![4050.0, 4080.0])),
            Arc::new(Float64Array::from(vec![3980.0, 4010.0])),
            Arc::new(Float64Array::from(vec![10000.0, 12000.0])),
            Arc::new(Float64Array::from(vec![500.0, 600.0])),
            Arc::new(StringArray::from(vec!["RB2405", "RB2405"])),
            Arc::new(Float64Array::from(vec![0.0, 0.01])),
            Arc::new(Float64Array::from(vec![0.0, 0.0])),
            Arc::new(Float64Array::from(vec![1.0, 1.0])),
        ],
    )
    .unwrap();
    let table = Arc::new(DataTable::from_record_batch(&batch).unwrap());

    let mut ren = BTreeMap::new();
    ren.insert("dominant_close".to_string(), "close".to_string());
    let opts = InMemoryEnvOptions {
        rename: Some(ren),
        ..InMemoryEnvOptions::default()
    };

    let (env, meta) = assemble_in_memory_env(table, &opts).unwrap();

    // Explicit rename overrides pre-existing "close" cleanly without collision
    assert_eq!(
        meta.rename_map.get("dominant_close").map(String::as_str),
        Some("close")
    );
    assert!(
        !meta.rename_map.contains_key("close"),
        "pre-existing physical 'close' must be excluded when 'dominant_close' targets 'close'"
    );
    // Symbol & date columns auto-resolved
    assert_eq!(
        meta.rename_map.get("ts_code").map(String::as_str),
        Some("symbol")
    );
    assert_eq!(
        meta.rename_map.get("trade_date").map(String::as_str),
        Some("trade_date")
    );
    // All unmentioned columns preserved!
    for expected_col in [
        "dominant_high",
        "dominant_low",
        "dominant_vol",
        "dominant_oi",
        "dominant_contract",
        "roll_adj_ret",
        "is_roll_day",
        "adj_factor",
    ] {
        assert_eq!(
            meta.rename_map.get(expected_col).map(String::as_str),
            Some(expected_col),
            "unmentioned column {expected_col:?} must be preserved"
        );
    }

    // Verify no duplicate canonical targets exist
    let targets: Vec<&String> = meta.rename_map.values().collect();
    let uniq_targets: std::collections::HashSet<&String> = targets.iter().copied().collect();
    assert_eq!(targets.len(), uniq_targets.len());

    // Verify string column lookup still sees dominant_contract
    assert!(env.has_string_column("dominant_contract"));
}

#[test]
fn test_af120_partial_rename_preserves_futures_roll_join_outputs() {
    let primary = make_primary_batch(&[("RB", "20240102", 99.0), ("RB", "20240103", 99.5)]);
    let fut_contracts = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("fut_code", DataType::Utf8, false),
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("open", DataType::Float64, false),
            Field::new("high", DataType::Float64, false),
            Field::new("low", DataType::Float64, false),
            Field::new("close", DataType::Float64, false),
            Field::new("oi", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["RB"; 4])),
            Arc::new(StringArray::from(vec![
                "RB2405", "RB2410", "RB2405", "RB2410",
            ])),
            Arc::new(StringArray::from(vec![
                "20240102", "20240102", "20240103", "20240103",
            ])),
            Arc::new(Float64Array::from(vec![3990.0, 3890.0, 4010.0, 3910.0])),
            Arc::new(Float64Array::from(vec![4020.0, 3920.0, 4060.0, 3950.0])),
            Arc::new(Float64Array::from(vec![3980.0, 3880.0, 4000.0, 3900.0])),
            Arc::new(Float64Array::from(vec![4000.0, 3900.0, 4040.0, 3939.0])),
            Arc::new(Float64Array::from(vec![500.0, 200.0, 600.0, 250.0])),
        ],
    )
    .unwrap();

    let mut roll = FuturesRollJoin::new(TableSource::new(fut_contracts));
    roll.expiry_col = None;
    roll.slots = vec!["dominant".into(), "sub_dominant".into()];
    roll.fields = vec![
        "open".into(),
        "high".into(),
        "low".into(),
        "close".into(),
        "oi".into(),
    ];

    let mut spec = DataSpec::new(TableSource::new(primary));
    spec.joins.push(JoinSpec::FuturesRoll(roll));
    let assembled = assemble_no_foreign(&spec, Some(d(2024, 1, 3)), None).unwrap();

    let mut ren = BTreeMap::new();
    ren.insert("roll_adj_close".to_string(), "close".to_string());
    let opts = InMemoryEnvOptions {
        rename: Some(ren),
        ..InMemoryEnvOptions::default()
    };
    let (_env, meta) = assemble_in_memory_env(Arc::new(assembled.table), &opts).unwrap();

    assert_eq!(
        meta.rename_map.get("roll_adj_close").map(String::as_str),
        Some("close")
    );
    assert!(!meta.rename_map.contains_key("close"));
    for col in [
        "dominant_close",
        "dominant_high",
        "dominant_low",
        "dominant_dte",
        "sub_dominant_close",
        "sub_dominant_dte",
        "roll_factor",
        "roll_adj_ret",
        "is_roll_day",
        "dominant_contract",
        "sub_dominant_contract",
    ] {
        assert!(
            meta.rename_map.contains_key(col),
            "FuturesRollJoin output {col:?} must survive partial rename"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. AF-135: String predicate snake_case aliases in DataSpec.row_filter
// ---------------------------------------------------------------------------

#[test]
fn test_af135_string_predicate_snake_case_aliases_and_negation() {
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("name", DataType::Utf8, true),
            Field::new("close", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec![
                "600001.SH",
                "000002.SZ",
                "600999.SH",
                "300001.SZ",
                "688001.SH",
            ])),
            Arc::new(StringArray::from(vec!["20240102"; 5])),
            Arc::new(StringArray::from(vec![
                Some("Alpha"),
                Some("*ST Beta"),
                Some("Gamma ST"),
                None,
                Some("Delta"),
            ])),
            Arc::new(Float64Array::from(vec![10.0, 20.0, 30.0, 40.0, 50.0])),
        ],
    )
    .unwrap();
    let table = DataTable::from_record_batch(&batch).unwrap();
    let ctx = DslEvalContext {
        key_col: Some("ts_code"),
        date_col: Some("trade_date"),
        ..DslEvalContext::default()
    };

    let pairs = [
        ("starts_with(ts_code, '60')", "startswith(ts_code, '60')"),
        ("~starts_with(ts_code, '60')", "~startswith(ts_code, '60')"),
        (
            "not starts_with(ts_code, '60')",
            "not startswith(ts_code, '60')",
        ),
        ("ends_with(ts_code, '.SH')", "endswith(ts_code, '.SH')"),
        ("~ends_with(ts_code, '.SH')", "~endswith(ts_code, '.SH')"),
        (
            "not(ends_with(ts_code, '.SH'))",
            "not(endswith(ts_code, '.SH'))",
        ),
        ("contains(name, 'ST')", "contains_str(name, 'ST')"),
        ("~contains(name, 'ST')", "~contains_str(name, 'ST')"),
        ("not contains(name, 'ST')", "not contains_str(name, 'ST')"),
    ];

    for (snake, legacy) in pairs {
        let m_snake = eval_dsl_bool_mask(snake, &table, &ctx).unwrap();
        let m_legacy = eval_dsl_bool_mask(legacy, &table, &ctx).unwrap();
        assert_eq!(
            m_snake, m_legacy,
            "mismatch between {snake:?} and {legacy:?}"
        );
    }

    // End-to-end inside DataSpec.row_filter
    let mut spec = DataSpec::new(TableSource::new(batch));
    spec.row_filter = Some(
        "starts_with(ts_code, '6') & ends_with(ts_code, '.SH') & ~contains(name, 'ST')".into(),
    );
    let out = assemble_no_foreign(&spec, Some(d(2024, 1, 2)), None).unwrap();
    assert_eq!(
        str_vec(&out.table, "ts_code"),
        vec![Some("600001.SH".into()), Some("688001.SH".into())]
    );
}

// ---------------------------------------------------------------------------
// 3. AF-130: L1 causal string-column panel lookup
// ---------------------------------------------------------------------------

#[test]
fn test_af130_string_column_panel_lookup_respects_cutoff_and_renames() {
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("close", DataType::Float64, false),
            Field::new("dominant_contract", DataType::Utf8, true),
            Field::new("raw_sector", DataType::Utf8, true),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["RB", "CU", "RB", "CU", "RB", "CU"])),
            Arc::new(StringArray::from(vec![
                "20240102", "20240102", "20240103", "20240103", "20240104", "20240104",
            ])),
            Arc::new(Float64Array::from(vec![
                4000.0, 68000.0, 4040.0, 68500.0, 4100.0, 69000.0,
            ])),
            Arc::new(StringArray::from(vec![
                Some("RB2405"),
                Some("CU2403"),
                Some("RB2410"),
                None,
                Some("RB2410_FUTURE"),
                Some("CU2405_FUTURE"),
            ])),
            Arc::new(StringArray::from(vec![
                Some("ferrous"),
                Some("metals"),
                Some("ferrous"),
                Some("metals"),
                Some("ferrous"),
                Some("metals"),
            ])),
        ],
    )
    .unwrap();

    // Assemble with physical cutoff = 2024-01-03 (drops 2024-01-04 rows)
    let spec = DataSpec::new(TableSource::new(batch));
    let assembled = assemble_no_foreign(&spec, Some(d(2024, 1, 3)), None).unwrap();

    let mut ren = BTreeMap::new();
    ren.insert("raw_sector".to_string(), "sector".to_string());
    let opts = InMemoryEnvOptions {
        rename: Some(ren),
        ..InMemoryEnvOptions::default()
    };
    let table_arc = Arc::new(assembled.table);
    let (env, _meta) = assemble_in_memory_env(Arc::clone(&table_arc), &opts).unwrap();

    assert!(env.has_string_column("dominant_contract"));
    assert!(env.has_string_column("sector"));
    assert!(env.has_string_column("raw_sector"));
    assert!(!env.has_string_column("close"));
    assert!(!env.has_string_column("does_not_exist"));

    let str_cols = env.string_column_names();
    assert!(str_cols.contains(&"dominant_contract".to_string()));
    assert!(str_cols.contains(&"sector".to_string()));

    let query_dates = vec![d(2024, 1, 2), d(2024, 1, 3), d(2024, 1, 4)];
    let query_codes = vec!["CU".to_string(), "RB".to_string(), "AL".to_string()];

    let panel = env
        .string_column_panel("dominant_contract", &query_dates, &query_codes)
        .unwrap();
    assert_eq!(panel.len(), 3 * 3);
    assert_eq!(
        panel,
        vec![
            // 2024-01-02: CU, RB, AL
            Some("CU2403".into()),
            Some("RB2405".into()),
            None,
            // 2024-01-03: CU (null in table), RB, AL
            None,
            Some("RB2410".into()),
            None,
            // 2024-01-04: physically cut off -> all None (zero future leakage!)
            None,
            None,
            None,
        ]
    );

    // Canonical renamed column lookup works too
    let sector_panel = env
        .string_column_panel("sector", &[d(2024, 1, 2)], &["RB".into(), "CU".into()])
        .unwrap();
    assert_eq!(
        sector_panel,
        vec![Some("ferrous".into()), Some("metals".into())]
    );

    // Non-string column returns Contract error; missing column returns UnknownReference
    assert!(matches!(
        env.string_column_panel("close", &query_dates, &query_codes),
        Err(DataError::Contract { .. })
    ));
    assert!(matches!(
        env.string_column_panel("missing_col", &query_dates, &query_codes),
        Err(DataError::UnknownReference { .. })
    ));

    // Direct InMemoryTableSource API
    let direct_src = InMemoryTableSource::new(
        SourceId(1),
        table_arc,
        SourceSchemaMap {
            entries: Vec::new(),
        },
        "trade_date".to_string(),
        Some("ts_code".to_string()),
    )
    .unwrap();
    assert!(direct_src.has_string_column("dominant_contract"));
    assert_eq!(
        direct_src
            .string_column_panel("dominant_contract", &[d(2024, 1, 2)], &["RB".into()])
            .unwrap(),
        vec![Some("RB2405".into())]
    );
}

// ---------------------------------------------------------------------------
// 4. AF-131: FuturesRollJoin term-structure & forward-adjusted roll fields
// ---------------------------------------------------------------------------

#[test]
fn test_af131_parse_contract_expiry_yymm_and_czce_deterministic() {
    // 4-digit YYMM codes (with and without exchange suffix)
    assert_eq!(
        parse_contract_expiry_date("cu2405", d(2024, 1, 10)),
        Some(d(2024, 5, 15))
    );
    assert_eq!(
        parse_contract_expiry_date("IF2306.CFX", d(2023, 2, 1)),
        Some(d(2023, 6, 15))
    );
    assert_eq!(
        parse_contract_expiry_date("RB2501.SHF", d(2024, 10, 15)),
        Some(d(2025, 1, 15))
    );
    // Century boundary strictly from trade_date
    assert_eq!(
        parse_contract_expiry_date("CU0003", d(1999, 11, 1)),
        Some(d(2000, 3, 15))
    );
    assert_eq!(
        parse_contract_expiry_date("CU9912", d(2000, 1, 5)),
        Some(d(1999, 12, 15))
    );

    // 3-digit CZCE YMM codes
    assert_eq!(
        parse_contract_expiry_date("TA405", d(2024, 1, 10)),
        Some(d(2024, 5, 15))
    );
    assert_eq!(
        parse_contract_expiry_date("MA309.ZCE", d(2023, 3, 1)),
        Some(d(2023, 9, 15))
    );
    // CZCE decade wraparound strictly from trade_date
    assert_eq!(
        parse_contract_expiry_date("TA001.ZCE", d(2019, 10, 1)),
        Some(d(2020, 1, 15))
    );
    assert_eq!(
        parse_contract_expiry_date("TA911.ZCE", d(2020, 1, 10)),
        Some(d(2019, 11, 15))
    );

    // Invalid / synthetic index codes return None
    assert_eq!(parse_contract_expiry_date("CU8888", d(2024, 1, 10)), None);
    assert_eq!(parse_contract_expiry_date("CU9999", d(2024, 1, 10)), None);
    assert_eq!(parse_contract_expiry_date("2405", d(2024, 1, 10)), None);
    assert_eq!(parse_contract_expiry_date("RB", d(2024, 1, 10)), None);
}

#[test]
fn test_af131_futures_roll_sub_dominant_dte_roll_factor_and_truncation_invariance() {
    // 5 trading days, 3 contracts for product RB:
    // RB2405 (expiry 2024-05-15), RB2409 (expiry 2024-09-15), RB2410 (expiry 2024-10-15)
    // Day 0 (2024-01-02): RB2405 oi=500 close=4000; RB2409 oi=100 close=3950; RB2410 oi=300 close=3900
    //   -> dom=RB2405 (init near), sub_dom=None (idx < lag=1), rf=1.0
    // Day 1 (2024-01-03): RB2405 oi=400 close=4040 (+1%); RB2409 oi=700 close=3989.5 (+1%); RB2410 oi=200 close=3939 (+1%)
    //   -> lagged(Day 0): dom=RB2405 (500), sub_dom=RB2410 (300 > 100, expiry > 2405), rf=1.0
    // Day 2 (2024-01-04): RB2405 oi=200 close=4050; RB2409 oi=500 close=4029.395 (+1%); RB2410 oi=900 close=3978.39 (+1%)
    //   -> lagged(Day 1): RB2409 (700) overtakes -> ROLL DAY 1!
    //   -> dom=RB2409, sub_dom=RB2410 (only expiry > 2409 when monotonic_forward=true)
    //   -> rf[2] = 1.0 * (prev_old=4040.0 / prev_new=3989.5)
    //   -> roll_adj_close[2] = 4029.395 * (4040.0 / 3989.5) = 4080.4 (exact +1% over 4040.0!)
    // Day 3 (2024-01-05): RB2405 oi=100 close=4060; RB2409 oi=300 close=4070; RB2410 oi=1000 close=4018.1739 (+1%)
    //   -> lagged(Day 2): RB2410 (900) overtakes -> ROLL DAY 2!
    //   -> dom=RB2410, sub_dom=None (no contract has expiry > 2410 when monotonic_forward=true!)
    //   -> rf[3] = rf[2] * (prev_old=4029.395 / prev_new=3978.39)
    // Day 4 (2024-01-08): RB2405 oi=50 close=4070; RB2409 oi=250 close=4080; RB2410 oi=1100 close=4058.355639 (+1%)
    //   -> lagged(Day 3): dom=RB2410, sub_dom=None, rf[4] = rf[3]
    let primary = make_primary_batch(&[
        ("RB", "20240102", 4000.0),
        ("RB", "20240103", 4040.0),
        ("RB", "20240104", 4029.395),
        ("RB", "20240105", 4018.1739),
        ("RB", "20240108", 4058.355639),
    ]);

    let rows: Vec<(&str, &str, f64, f64, f64, f64, f64)> = vec![
        // (contract, date, open, high, low, close, oi)
        (
            "RB2405.SHF",
            "20240102",
            3990.0,
            4010.0,
            3985.0,
            4000.0,
            500.0,
        ),
        (
            "RB2409.SHF",
            "20240102",
            3940.0,
            3960.0,
            3935.0,
            3950.0,
            100.0,
        ),
        (
            "RB2410.SHF",
            "20240102",
            3890.0,
            3910.0,
            3885.0,
            3900.0,
            300.0,
        ),
        (
            "RB2405.SHF",
            "20240103",
            4010.0,
            4050.0,
            4000.0,
            4040.0,
            400.0,
        ),
        (
            "RB2409.SHF",
            "20240103",
            3960.0,
            4000.0,
            3950.0,
            3989.5,
            700.0,
        ),
        (
            "RB2410.SHF",
            "20240103",
            3910.0,
            3950.0,
            3900.0,
            3939.0,
            200.0,
        ),
        (
            "RB2405.SHF",
            "20240104",
            4040.0,
            4060.0,
            4030.0,
            4050.0,
            200.0,
        ),
        (
            "RB2409.SHF",
            "20240104",
            4000.0,
            4040.0,
            3990.0,
            4029.395,
            500.0,
        ),
        (
            "RB2410.SHF",
            "20240104",
            3945.0,
            3990.0,
            3940.0,
            3978.39,
            900.0,
        ),
        (
            "RB2405.SHF",
            "20240105",
            4050.0,
            4070.0,
            4040.0,
            4060.0,
            100.0,
        ),
        (
            "RB2409.SHF",
            "20240105",
            4030.0,
            4080.0,
            4020.0,
            4070.0,
            300.0,
        ),
        (
            "RB2410.SHF",
            "20240105",
            3985.0,
            4030.0,
            3980.0,
            4018.1739,
            1000.0,
        ),
        (
            "RB2405.SHF",
            "20240108",
            4060.0,
            4080.0,
            4050.0,
            4070.0,
            50.0,
        ),
        (
            "RB2409.SHF",
            "20240108",
            4070.0,
            4090.0,
            4060.0,
            4080.0,
            250.0,
        ),
        (
            "RB2410.SHF",
            "20240108",
            4020.0,
            4070.0,
            4010.0,
            4058.355639,
            1100.0,
        ),
    ];
    let n = rows.len();
    let fut_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("fut_code", DataType::Utf8, false),
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("open", DataType::Float64, false),
            Field::new("high", DataType::Float64, false),
            Field::new("low", DataType::Float64, false),
            Field::new("close", DataType::Float64, false),
            Field::new("oi", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["RB"; n])),
            Arc::new(StringArray::from(
                rows.iter().map(|r| r.0).collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter().map(|r| r.1).collect::<Vec<_>>(),
            )),
            Arc::new(Float64Array::from(
                rows.iter().map(|r| r.2).collect::<Vec<_>>(),
            )),
            Arc::new(Float64Array::from(
                rows.iter().map(|r| r.3).collect::<Vec<_>>(),
            )),
            Arc::new(Float64Array::from(
                rows.iter().map(|r| r.4).collect::<Vec<_>>(),
            )),
            Arc::new(Float64Array::from(
                rows.iter().map(|r| r.5).collect::<Vec<_>>(),
            )),
            Arc::new(Float64Array::from(
                rows.iter().map(|r| r.6).collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap();

    // 1) expiry_col = Some("nonexistent") MUST fail closed
    let mut bad_roll = FuturesRollJoin::new(TableSource::new(fut_batch.clone()));
    bad_roll.expiry_col = Some("nonexistent".into());
    let mut bad_spec = DataSpec::new(TableSource::new(primary.clone()));
    bad_spec.joins.push(JoinSpec::FuturesRoll(bad_roll));
    assert!(assemble_no_foreign(&bad_spec, None, None).is_err());

    // 2) Full monotonic_forward=true run with expiry_col=None (parsed from YYMM!)
    let mut roll = FuturesRollJoin::new(TableSource::new(fut_batch.clone()));
    roll.expiry_col = None;
    roll.monotonic_forward = true;
    roll.slots = vec![
        "dominant".into(),
        "sub_dominant".into(),
        "near".into(),
        "next".into(),
        "far".into(),
    ];
    roll.fields = vec![
        "open".into(),
        "high".into(),
        "low".into(),
        "close".into(),
        "oi".into(),
    ];

    let mut spec = DataSpec::new(TableSource::new(primary.clone()));
    spec.joins.push(JoinSpec::FuturesRoll(roll));

    let full = assemble_no_foreign(&spec, Some(d(2024, 1, 8)), None).unwrap();

    assert_eq!(
        str_vec(&full.table, "dominant_contract"),
        vec![
            Some("RB2405.SHF".into()),
            Some("RB2405.SHF".into()),
            Some("RB2409.SHF".into()),
            Some("RB2410.SHF".into()),
            Some("RB2410.SHF".into()),
        ]
    );
    assert_eq!(
        str_vec(&full.table, "sub_dominant_contract"),
        vec![
            None,                      // idx=0 < lag=1
            Some("RB2410.SHF".into()), // Day 0 lag: RB2410 oi=300 > RB2409 oi=100
            Some("RB2410.SHF".into()), // Day 1 lag: expiry > 2409 -> only RB2410
            None,                      // dom=RB2410, no expiry > 2410!
            None,
        ]
    );

    // Check DTEs (calendar days to 15th of parsed YYMM)
    let dom_dte = f64_vec(&full.table, "dominant_dte");
    assert_eq!(
        dom_dte,
        vec![
            Some((d(2024, 5, 15) - d(2024, 1, 2)).num_days() as f64),
            Some((d(2024, 5, 15) - d(2024, 1, 3)).num_days() as f64),
            Some((d(2024, 9, 15) - d(2024, 1, 4)).num_days() as f64),
            Some((d(2024, 10, 15) - d(2024, 1, 5)).num_days() as f64),
            Some((d(2024, 10, 15) - d(2024, 1, 8)).num_days() as f64),
        ]
    );
    let sub_dte = f64_vec(&full.table, "sub_dominant_dte");
    assert_eq!(
        sub_dte,
        vec![
            None,
            Some((d(2024, 10, 15) - d(2024, 1, 3)).num_days() as f64),
            Some((d(2024, 10, 15) - d(2024, 1, 4)).num_days() as f64),
            None,
            None,
        ]
    );
    assert!(full.table.has_column("near_dte"));
    assert!(full.table.has_column("next_dte"));
    assert!(full.table.has_column("far_dte"));

    // Check causal forward-adjusted roll_factor and roll_adj_{open,high,low,close}
    let rf = f64_vec(&full.table, "roll_factor");
    let rf2_expected = 4040.0 / 3989.5;
    let rf3_expected = rf2_expected * (4029.395 / 3978.39);
    assert_close(rf[0], 1.0, 1e-15);
    assert_close(rf[1], 1.0, 1e-15);
    assert_close(rf[2], rf2_expected, 1e-12);
    assert_close(rf[3], rf3_expected, 1e-12);
    assert_close(rf[4], rf3_expected, 1e-12);

    let rac = f64_vec(&full.table, "roll_adj_close");
    let rao = f64_vec(&full.table, "roll_adj_open");
    assert!(full.table.has_column("roll_adj_high"));
    assert!(full.table.has_column("roll_adj_low"));
    // Every consecutive return of roll_adj_close matches exact +1% (zero roll-gap jump!)
    for i in 1..5 {
        let implied_ret = rac[i].unwrap() / rac[i - 1].unwrap() - 1.0;
        assert!(
            (implied_ret - 0.01).abs() < 1e-11,
            "roll_adj_close return at day {i} must be 0.01 without roll gap, got {implied_ret}"
        );
    }
    assert_close(rao[2], 4000.0 * rf2_expected, 1e-12);

    // 3) Strict truncation invariance (tol = 0.0, bit-exact) at every intermediate cutoff!
    for (k, cut) in [
        (1, d(2024, 1, 2)),
        (2, d(2024, 1, 3)),
        (3, d(2024, 1, 4)),
        (4, d(2024, 1, 5)),
    ] {
        let trunc = assemble_no_foreign(&spec, Some(cut), None).unwrap();
        assert_eq!(
            str_vec(&trunc.table, "dominant_contract"),
            str_vec(&full.table, "dominant_contract")[..k]
        );
        assert_eq!(
            str_vec(&trunc.table, "sub_dominant_contract"),
            str_vec(&full.table, "sub_dominant_contract")[..k]
        );
        for col in [
            "roll_factor",
            "roll_adj_open",
            "roll_adj_high",
            "roll_adj_low",
            "roll_adj_close",
            "roll_adj_ret",
            "dominant_dte",
            "sub_dominant_dte",
        ] {
            assert_bit_exact_opt_slice(
                &f64_vec(&trunc.table, col),
                &f64_vec(&full.table, col)[..k],
            );
        }
    }

    // 4) Non-monotonic mode allows earlier-expiry unexpired contract as sub_dominant
    let mut roll_non_mono = FuturesRollJoin::new(TableSource::new(fut_batch));
    roll_non_mono.expiry_col = None;
    roll_non_mono.monotonic_forward = false;
    roll_non_mono.slots = vec!["dominant".into(), "sub_dominant".into()];
    roll_non_mono.fields = vec!["close".into(), "oi".into()];
    let mut spec_nm = DataSpec::new(TableSource::new(primary));
    spec_nm.joins.push(JoinSpec::FuturesRoll(roll_non_mono));
    let out_nm = assemble_no_foreign(&spec_nm, Some(d(2024, 1, 5)), None).unwrap();
    // On Day 3 (2024-01-05): dom=RB2410, lagged Day 2 OI has RB2409=500 > RB2405=200 -> RB2409!
    assert_eq!(
        str_vec(&out_nm.table, "sub_dominant_contract")[3],
        Some("RB2409.SHF".into())
    );
}

#[test]
fn test_af131_czce_3digit_contracts_end_to_end() {
    let primary = make_primary_batch(&[("TA", "20240102", 5900.0), ("TA", "20240103", 5950.0)]);
    let czce_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("fut_code", DataType::Utf8, false),
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("trade_date", DataType::Utf8, false),
            Field::new("close", DataType::Float64, false),
            Field::new("oi", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["TA"; 4])),
            Arc::new(StringArray::from(vec![
                "TA405.ZCE",
                "TA409.ZCE",
                "TA405.ZCE",
                "TA409.ZCE",
            ])),
            Arc::new(StringArray::from(vec![
                "20240102", "20240102", "20240103", "20240103",
            ])),
            Arc::new(Float64Array::from(vec![5900.0, 5850.0, 5950.0, 5890.0])),
            Arc::new(Float64Array::from(vec![800.0, 300.0, 820.0, 310.0])),
        ],
    )
    .unwrap();

    let mut roll = FuturesRollJoin::new(TableSource::new(czce_batch));
    roll.expiry_col = None;
    roll.slots = vec!["dominant".into(), "sub_dominant".into()];
    roll.fields = vec!["close".into(), "oi".into()];

    let mut spec = DataSpec::new(TableSource::new(primary));
    spec.joins.push(JoinSpec::FuturesRoll(roll));

    let out = assemble_no_foreign(&spec, Some(d(2024, 1, 3)), None).unwrap();
    assert_eq!(
        str_vec(&out.table, "dominant_contract"),
        vec![Some("TA405.ZCE".into()), Some("TA405.ZCE".into())]
    );
    assert_eq!(
        str_vec(&out.table, "sub_dominant_contract"),
        vec![None, Some("TA409.ZCE".into())]
    );
    assert_eq!(
        f64_vec(&out.table, "dominant_dte"),
        vec![
            Some((d(2024, 5, 15) - d(2024, 1, 2)).num_days() as f64),
            Some((d(2024, 5, 15) - d(2024, 1, 3)).num_days() as f64),
        ]
    );
    assert_eq!(
        f64_vec(&out.table, "sub_dominant_dte")[1],
        Some((d(2024, 9, 15) - d(2024, 1, 3)).num_days() as f64)
    );
}

// ---------------------------------------------------------------------------
// 5. AF-147: Pure declarative read-only ClickHouse TableSource
// ---------------------------------------------------------------------------

#[test]
fn test_af147_sql_builder_and_native_date_literals() {
    let spec = ClickHouseTableSpec::new("stock_1d")
        .with_columns(vec!["ts_code".into(), "trade_date".into(), "close".into()])
        .with_where_clause("exchange IN ('SHFE', 'DCE') AND volume > 0")
        .with_final(true)
        .with_dedup_order_by("updated_at")
        .with_max_rows(5000);

    let sql_date = build_clickhouse_select_sql(
        &spec,
        Some("quant"),
        Some("ts_code"),
        Some("trade_date"),
        Some(ClickHouseDateFormat::Date),
        Some(d(2024, 12, 31)),
        Some(d(2024, 1, 1)),
    )
    .unwrap();
    assert_eq!(
        sql_date,
        "SELECT ts_code, trade_date, close FROM quant.stock_1d FINAL \
         WHERE (exchange IN ('SHFE', 'DCE') AND volume > 0) \
         AND trade_date <= toDate('2024-12-31') \
         AND trade_date >= toDate('2024-01-01') \
         ORDER BY updated_at DESC LIMIT 1 BY (ts_code, trade_date) \
         LIMIT 5000 FORMAT Parquet"
    );

    let sql_int = build_clickhouse_select_sql(
        &ClickHouseTableSpec::new("mkt.daily"),
        Some("ignored_when_qualified"),
        Some("ts_code"),
        Some("trade_date"),
        Some(ClickHouseDateFormat::YmdInt),
        Some(d(2024, 12, 31)),
        Some(d(2024, 1, 2)),
    )
    .unwrap();
    assert!(
        sql_int.contains("FROM mkt.daily WHERE trade_date <= 20241231 AND trade_date >= 20240102")
    );
    assert!(sql_int.ends_with("FORMAT Parquet"));

    let sql_str = build_clickhouse_select_sql(
        &ClickHouseTableSpec::new("daily"),
        None,
        Some("ts_code"),
        Some("trade_date"),
        Some(ClickHouseDateFormat::YmdStr),
        Some(d(2024, 12, 31)),
        None,
    )
    .unwrap();
    assert!(sql_str.contains("trade_date <= '20241231'"));

    assert_eq!(
        ClickHouseDateFormat::parse_opt(Some("ymd_iso")).unwrap(),
        Some(ClickHouseDateFormat::YmdIso)
    );
    let sql_iso = build_clickhouse_select_sql(
        &ClickHouseTableSpec::new("daily").with_date_format("ymd_iso"),
        None,
        Some("ts_code"),
        Some("trade_date"),
        Some(ClickHouseDateFormat::YmdIso),
        Some(d(2024, 12, 31)),
        Some(d(2024, 1, 2)),
    )
    .unwrap();
    assert!(sql_iso.contains("trade_date <= '2024-12-31'"));
    assert!(sql_iso.contains("trade_date >= '2024-01-02'"));

    let sql_dt = build_clickhouse_select_sql(
        &ClickHouseTableSpec::new("bars"),
        None,
        Some("ts_code"),
        Some("bar_ts"),
        Some(ClickHouseDateFormat::DateTime),
        Some(d(2024, 12, 31)),
        Some(d(2024, 12, 1)),
    )
    .unwrap();
    assert!(sql_dt.contains("bar_ts <= '2024-12-31 23:59:59.999999'"));
    assert!(sql_dt.contains("bar_ts >= '2024-12-01 00:00:00.000000'"));

    // ClickHouse type inference
    assert_eq!(
        ClickHouseDateFormat::infer_from_ch_type("Date").unwrap(),
        ClickHouseDateFormat::Date
    );
    assert_eq!(
        ClickHouseDateFormat::infer_from_ch_type("Nullable(Date32)").unwrap(),
        ClickHouseDateFormat::Date
    );
    assert_eq!(
        ClickHouseDateFormat::infer_from_ch_type("UInt32").unwrap(),
        ClickHouseDateFormat::YmdInt
    );
    assert_eq!(
        ClickHouseDateFormat::infer_from_ch_type("LowCardinality(String)").unwrap(),
        ClickHouseDateFormat::YmdStr
    );
    assert_eq!(
        ClickHouseDateFormat::infer_from_ch_type("FixedString(8)").unwrap(),
        ClickHouseDateFormat::YmdStr
    );
    assert_eq!(
        ClickHouseDateFormat::infer_from_ch_type("DateTime64(3, 'Asia/Shanghai')").unwrap(),
        ClickHouseDateFormat::DateTime
    );
    assert!(ClickHouseDateFormat::infer_from_ch_type("Float64").is_err());
}

#[test]
fn test_af147_sql_injection_dml_and_window_rejection() {
    // Identifier rejection
    for bad_ident in [
        "",
        "1bad",
        "col; DROP TABLE x",
        "col--comment",
        "col/*c*/",
        "col space",
        "`col`",
        "col'quote",
    ] {
        assert!(
            validate_ch_ident(bad_ident, "test").is_err(),
            "must reject identifier {bad_ident:?}"
        );
    }
    for bad_tbl in ["", "a.b.c", "db.tbl; DROP", "db..tbl", ".tbl", "db."] {
        assert!(
            validate_ch_table_ident(bad_tbl).is_err(),
            "must reject table {bad_tbl:?}"
        );
    }

    // Malicious where_clause rejection
    for bad_where in [
        "",
        "   ",
        "1=1; DROP TABLE stock_1d",
        "exchange = 'SHFE' -- comment",
        "/* sneaky */ volume > 0",
        "ts_code IN (SELECT ts_code FROM other_table)",
        "LEAD(close, 1) OVER (ORDER BY trade_date) > close",
        "LAG(close, 1) OVER () > 0",
        "1=1 UNION SELECT * FROM system.users",
        "1=1 INTO OUTFILE '/tmp/pwn'",
        "1=1 FORMAT JSONEachRow",
        "1=1 SETTINGS readonly=0",
        "INSERT INTO stock_1d VALUES (1)",
        "DELETE FROM stock_1d",
        "ALTER TABLE stock_1d DROP PARTITION '2024'",
        "TRUNCATE TABLE stock_1d",
        "url('http://attacker.local', 'CSV')",
        "sleep(5) = 0",
        "exchange = 'unterminated",
        "(volume > 0",
        "volume > 0)",
        "exchange = \"double_quoted\"",
    ] {
        assert!(
            validate_ch_where_clause(bad_where).is_err(),
            "must reject malicious where_clause {bad_where:?}"
        );
    }

    // Safe declarative predicates accepted
    for ok_where in [
        "exchange = 'SHFE'",
        "exchange IN ('SHFE', 'DCE', 'CZCE') AND volume > 0",
        "is_st = 0 AND (close >= 1.5 OR amount > 10000)",
        "ts_code LIKE '60%' AND status IS NOT NULL AND NOT (flag = 'D')",
    ] {
        assert!(
            validate_ch_where_clause(ok_where).is_ok(),
            "must accept safe where_clause {ok_where:?}"
        );
    }
}

#[test]
fn test_af147_credential_free_fingerprint_cache_key_and_redaction() {
    let spec_a = ClickHouseTableSpec::new("stock_1d")
        .with_columns(vec!["ts_code".into(), "trade_date".into(), "close".into()])
        .with_where_clause("volume > 0")
        .with_url_env("MY_PROD_URL_A")
        .with_user_env("MY_PROD_USER_A")
        .with_password_env("MY_PROD_PASS_A")
        .with_database_env("MY_PROD_DB_A")
        .with_cache_dir("/tmp/cache_a")
        .with_timeout_secs(30);

    let spec_b = ClickHouseTableSpec::new("stock_1d")
        .with_columns(vec!["ts_code".into(), "trade_date".into(), "close".into()])
        .with_where_clause("volume > 0")
        .with_url_env("OTHER_HOST_URL_B")
        .with_user_env("OTHER_USER_B")
        .with_password_env("OTHER_PASS_B")
        .with_database_env("OTHER_DB_B")
        .with_cache_dir("/tmp/cache_b")
        .with_timeout_secs(300);

    // JSON, fingerprint, and cache key must be 100% invariant to connection/env/cache settings
    assert_eq!(spec_a.to_json_value(), spec_b.to_json_value());
    let json_str = serde_json::to_string(&spec_a.to_json_value()).unwrap();
    for forbidden in [
        "MY_PROD_URL_A",
        "MY_PROD_USER_A",
        "MY_PROD_PASS_A",
        "MY_PROD_DB_A",
        "cache_a",
    ] {
        assert!(!json_str.contains(forbidden));
    }

    let ts_a = TableSource::new(SourceRef::ClickHouse(spec_a.clone()));
    let ts_b = TableSource::new(SourceRef::ClickHouse(spec_b.clone()));
    let fp_a = fingerprint_source(&ts_a, Some(d(2024, 1, 10)), Some(d(2024, 1, 1)), None).unwrap();
    let fp_b = fingerprint_source(&ts_b, Some(d(2024, 1, 10)), Some(d(2024, 1, 1)), None).unwrap();
    assert_eq!(fp_a, fp_b);

    let key_a = compute_clickhouse_cache_key(
        &spec_a,
        Some("ts_code"),
        Some("trade_date"),
        Some(d(2024, 1, 1)),
        Some(d(2024, 1, 10)),
    );
    let key_b = compute_clickhouse_cache_key(
        &spec_b,
        Some("ts_code"),
        Some("trade_date"),
        Some(d(2024, 1, 1)),
        Some(d(2024, 1, 10)),
    );
    assert_eq!(key_a, key_b);
    assert_eq!(key_a.len(), 64);

    // Warning #5: two TableSources sharing a ClickHouseTableSpec with dedup_order_by
    // and different key_col must produce distinct disk cache keys (no cache collision).
    let dedup_spec = ClickHouseTableSpec::new("stock_1d")
        .with_dedup_order_by("updated_at")
        .with_date_format("ymd_iso");
    let key_ts = compute_clickhouse_cache_key(
        &dedup_spec,
        Some("ts_code"),
        Some("trade_date"),
        Some(d(2024, 1, 1)),
        Some(d(2024, 1, 10)),
    );
    let key_fut = compute_clickhouse_cache_key(
        &dedup_spec,
        Some("fut_code"),
        Some("trade_date"),
        Some(d(2024, 1, 1)),
        Some(d(2024, 1, 10)),
    );
    assert_ne!(
        key_ts, key_fut,
        "different key_col with dedup_order_by must never collide in disk cache"
    );

    // ensure_readonly_url always forces readonly=1 even if caller tries readonly=0
    assert_eq!(
        ensure_readonly_url("http://127.0.0.1:8123").unwrap(),
        "http://127.0.0.1:8123/?readonly=1"
    );
    assert_eq!(
        ensure_readonly_url("http://127.0.0.1:8123/?readonly=0&database=quant").unwrap(),
        "http://127.0.0.1:8123/?database=quant&readonly=1"
    );

    // Credential & host redaction
    let raw_err = "error sending request for url (http://alice:s3cr3tPass@198.51.100.40:8123/?password=s3cr3tPass&readonly=1): Authorization: Basic YWxpY2U6czNjcjN0";
    let clean = redact_sensitive(
        raw_err,
        &[
            "http://198.51.100.40:8123",
            "198.51.100.40",
            "alice",
            "s3cr3tPass",
        ],
    );
    for secret in ["198.51.100.40", "alice", "s3cr3tPass", "YWxpY2U6czNjcjN0"] {
        assert!(
            !clean.contains(secret),
            "redacted message still leaked {secret:?}: {clean}"
        );
    }
}

fn serialize_table_to_parquet_bytes(table: &DataTable) -> Vec<u8> {
    let batch = table.to_record_batch().expect("to_record_batch");
    let mut buf = Vec::new();
    {
        let mut writer =
            ArrowWriter::try_new(&mut buf, batch.schema(), None).expect("ArrowWriter::try_new");
        writer.write(&batch).expect("writer.write");
        writer.close().expect("writer.close");
    }
    buf
}

#[derive(Debug, Clone)]
struct RecordedHttpReq {
    request_line: String,
    headers: String,
    body: String,
}

fn read_http_request(stream: &mut std::net::TcpStream) -> Option<RecordedHttpReq> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut header_end: Option<usize> = None;
    let mut content_len: usize = 0;

    loop {
        let n = stream.read(&mut chunk).ok()?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
        if header_end.is_none()
            && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
        {
            header_end = Some(pos + 4);
            let hdr_str = String::from_utf8_lossy(&buf[..pos]);
            for line in hdr_str.lines() {
                if let Some((k, v)) = line.split_once(':')
                    && k.trim().eq_ignore_ascii_case("content-length")
                {
                    content_len = v.trim().parse::<usize>().unwrap_or(0);
                }
            }
        }
        if let Some(hend) = header_end
            && buf.len() >= hend + content_len
        {
            break;
        }
    }

    let hend = header_end?;
    let hdr_text = String::from_utf8_lossy(&buf[..hend - 4]).to_string();
    let mut lines = hdr_text.lines();
    let request_line = lines.next().unwrap_or("").to_string();
    let headers = lines.collect::<Vec<_>>().join("\n");
    let body_end = (hend + content_len).min(buf.len());
    let body = String::from_utf8_lossy(&buf[hend..body_end]).to_string();
    Some(RecordedHttpReq {
        request_line,
        headers,
        body,
    })
}

#[test]
fn test_af147_mock_http_server_readonly_cutoff_auto_probe_cache_and_error_redaction() {
    let tmp_dir = tempfile::tempdir().unwrap();
    let cache_dir = tmp_dir.path().join("ch_cache");

    // Prepare real Parquet payloads: filtered (<= 2024-01-03) vs full
    let filtered_tbl = DataTable::from_record_batch(&make_primary_batch(&[
        ("000001.SZ", "20240102", 10.5),
        ("000001.SZ", "20240103", 10.8),
    ]))
    .unwrap();
    let parquet_bytes = serialize_table_to_parquet_bytes(&filtered_tbl);

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let recorded = Arc::new(Mutex::new(Vec::<RecordedHttpReq>::new()));
    let hit_count = Arc::new(AtomicUsize::new(0));

    let rec_bg = Arc::clone(&recorded);
    let hits_bg = Arc::clone(&hit_count);
    let pq_bg = parquet_bytes.clone();

    let server_handle = thread::spawn(move || {
        // Expect 3 requests total:
        // 1) DESCRIBE TABLE (auto date_format probe)
        // 2) SELECT ... FORMAT Parquet (data fetch)
        // 3) Error test (simulated HTTP 500 leaking host/password -> must be redacted)
        for _ in 0..3 {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let Some(req) = read_http_request(&mut stream) else {
                break;
            };
            hits_bg.fetch_add(1, Ordering::SeqCst);
            let body_upper = req.body.to_ascii_uppercase();
            rec_bg.lock().unwrap().push(req.clone());

            if body_upper.contains("ERR_TABLE") {
                let err_body = format!(
                    "DB::Exception: auth failed for user mock_user password super_secret_pw on http://{addr}/"
                );
                let resp = format!(
                    "HTTP/1.1 500 Internal Server Error\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    err_body.len(),
                    err_body
                );
                let _ = stream.write_all(resp.as_bytes());
            } else if body_upper.starts_with("DESCRIBE TABLE") {
                let describe_body = "ts_code\tString\ntrade_date\tDate\nclose\tFloat64\n";
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    describe_body.len(),
                    describe_body
                );
                let _ = stream.write_all(resp.as_bytes());
            } else {
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    pq_bg.len()
                );
                let _ = stream.write_all(hdr.as_bytes());
                let _ = stream.write_all(&pq_bg);
            }
            let _ = stream.flush();
        }
    });

    // Use injectable env closure so the test stays 100% safe (#![forbid(unsafe_code)]) and thread-safe
    let url_env = "ALFARS_TEST_AF147_URL";
    let user_env = "ALFARS_TEST_AF147_USER";
    let pass_env = "ALFARS_TEST_AF147_PASS";
    let db_env = "ALFARS_TEST_AF147_DB";

    let mut env_map = BTreeMap::new();
    env_map.insert(url_env.to_string(), format!("http://{addr}/?readonly=0"));
    env_map.insert(user_env.to_string(), "mock_user".to_string());
    env_map.insert(pass_env.to_string(), "super_secret_pw".to_string());
    env_map.insert(db_env.to_string(), "quant".to_string());

    let ch_spec = ClickHouseTableSpec::new("stock_1d")
        .with_columns(vec!["ts_code".into(), "trade_date".into(), "close".into()])
        .with_date_format("auto")
        .with_cache_dir(cache_dir.clone())
        .with_url_env(url_env)
        .with_user_env(user_env)
        .with_password_env(pass_env)
        .with_database_env(db_env)
        .with_timeout_secs(10);

    // First call: hits mock server (DESCRIBE + SELECT), populates local Parquet cache
    let out1 = load_clickhouse_table_with_env(
        &ch_spec,
        "ts_code",
        Some("trade_date"),
        Some(d(2024, 1, 3)),
        None,
        |k| env_map.get(k).cloned(),
    )
    .unwrap();
    assert_eq!(out1.num_rows(), 2);
    assert_eq!(f64_vec(&out1, "close"), vec![Some(10.5), Some(10.8)]);
    assert_eq!(hit_count.load(Ordering::SeqCst), 2);

    // Inspect recorded HTTP requests: verify ?readonly=1 forced, Basic auth sent, native cutoff pushdown
    {
        let reqs = recorded.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        for req in reqs.iter() {
            assert!(
                req.request_line.contains("readonly=1") && !req.request_line.contains("readonly=0"),
                "every ClickHouse HTTP request must force readonly=1: {:?}",
                req.request_line
            );
            assert!(
                req.headers
                    .to_ascii_lowercase()
                    .contains("authorization: basic "),
                "expected Basic auth header: {:?}",
                req.headers
            );
        }
        assert!(reqs[0].body.starts_with("DESCRIBE TABLE quant.stock_1d"));
        assert!(
            reqs[1]
                .body
                .contains("SELECT ts_code, trade_date, close FROM quant.stock_1d")
        );
        assert!(reqs[1].body.contains("trade_date <= toDate('2024-01-03')"));
        assert!(reqs[1].body.ends_with("FORMAT Parquet"));
    }

    // Second call through full DataSpec + assemble_no_foreign with same cutoff:
    // MUST hit local Parquet disk cache offline (zero HTTP calls, even with URL env unset!)
    let spec = DataSpec::new(TableSource::new(ch_spec));
    let out2 = assemble_no_foreign(&spec, Some(d(2024, 1, 3)), None).unwrap();
    assert_eq!(
        hit_count.load(Ordering::SeqCst),
        2,
        "must be a 100% disk cache hit"
    );
    assert_eq!(f64_vec(&out2.table, "close"), vec![Some(10.5), Some(10.8)]);

    // Third call: error redaction check against mock HTTP 500 leaking host/user/password
    env_map.insert(url_env.to_string(), format!("http://{addr}"));
    let err_spec = ClickHouseTableSpec::new("err_table")
        .with_date_format("date")
        .with_url_env(url_env)
        .with_user_env(user_env)
        .with_password_env(pass_env)
        .with_database_env(db_env)
        .with_timeout_secs(10);
    let err =
        load_clickhouse_table_with_env(&err_spec, "ts_code", Some("trade_date"), None, None, |k| {
            env_map.get(k).cloned()
        })
        .unwrap_err();
    let err_msg = format!("{err:?}");
    for secret in [
        "mock_user",
        "super_secret_pw",
        "127.0.0.1",
        &addr.to_string(),
    ] {
        assert!(
            !err_msg.contains(secret),
            "ClickHouse error leaked sensitive value {secret:?}: {err_msg}"
        );
    }

    server_handle.join().unwrap();
}

// ---------------------------------------------------------------------------
// 6. AF-151: Post-query cutoff verification & cache poisoning guard
// ---------------------------------------------------------------------------

#[test]
fn test_af151_leaky_clickhouse_server_fails_closed_without_writing_cache() {
    let tmp_dir = tempfile::tempdir().unwrap();
    let cache_dir = tmp_dir.path().join("ch_cache_leaky");

    // Leaky server ignores WHERE trade_date <= '20240115' and returns post-cutoff row 20240120.
    let leaky_tbl = DataTable::from_record_batch(&make_primary_batch(&[
        ("000001.SZ", "20240110", 10.1),
        ("000001.SZ", "20240115", 10.5),
        ("000001.SZ", "20240120", 12.0),
    ]))
    .unwrap();
    let leaky_parquet = serialize_table_to_parquet_bytes(&leaky_tbl);

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let pq_bg = leaky_parquet.clone();
    let recorded = Arc::new(Mutex::new(Vec::<RecordedHttpReq>::new()));
    let rec_bg = Arc::clone(&recorded);

    let server_handle = thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept()
            && let Some(req) = read_http_request(&mut stream)
        {
            rec_bg.lock().unwrap().push(req);
            let hdr = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                pq_bg.len()
            );
            let _ = stream.write_all(hdr.as_bytes());
            let _ = stream.write_all(&pq_bg);
            let _ = stream.flush();
        }
    });

    let url_env = "ALFARS_TEST_AF151_URL";
    let mut env_map = BTreeMap::new();
    env_map.insert(url_env.to_string(), format!("http://{addr}"));

    let ch_spec = ClickHouseTableSpec::new("stock_1d")
        .with_columns(vec!["ts_code".into(), "trade_date".into(), "close".into()])
        .with_date_format("ymd_str")
        .with_cache_dir(cache_dir.clone())
        .with_url_env(url_env)
        .with_timeout_secs(10);

    let err = load_clickhouse_table_with_env(
        &ch_spec,
        "ts_code",
        Some("trade_date"),
        Some(d(2024, 1, 15)),
        None,
        |k| env_map.get(k).cloned(),
    )
    .unwrap_err();

    match err {
        DataError::VisibilityBreach { ref reason } => {
            assert!(
                reason.contains("2024-01-15") && reason.contains("2024-01-20"),
                "expected cutoff and post-cutoff date in VisibilityBreach reason, got: {reason}"
            );
        }
        other => panic!("expected DataError::VisibilityBreach, got: {other:?}"),
    }

    // Verify server received the pushed-down cutoff query
    {
        let reqs = recorded.lock().unwrap();
        assert_eq!(reqs.len(), 1);
        assert!(reqs[0].body.contains("trade_date <= '20240115'"));
    }

    // Cache directory must either not exist or contain zero .parquet / .tmp* files
    if cache_dir.exists() {
        let entries: Vec<String> = std::fs::read_dir(&cache_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert!(
            entries.is_empty(),
            "leaky server response must not create any .parquet or .tmp* cache files, found: {entries:?}"
        );
    }

    server_handle.join().unwrap();
}

#[test]
fn test_af151_tampered_cache_file_fails_closed() {
    let tmp_dir = tempfile::tempdir().unwrap();
    let cache_dir = tmp_dir.path().join("ch_cache_tampered");
    std::fs::create_dir_all(&cache_dir).unwrap();

    let cutoff = d(2024, 1, 15);
    let ch_spec = ClickHouseTableSpec::new("stock_1d")
        .with_columns(vec!["ts_code".into(), "trade_date".into(), "close".into()])
        .with_date_format("ymd_str")
        .with_cache_dir(cache_dir.clone())
        .with_timeout_secs(10);

    let cache_key = compute_clickhouse_cache_key(
        &ch_spec,
        Some("ts_code"),
        Some("trade_date"),
        None,
        Some(cutoff),
    );
    let cached_path = cache_dir.join(format!("ch_{cache_key}.parquet"));

    // Write a tampered Parquet file containing a post-cutoff row at the exact cache path
    let tampered_tbl = DataTable::from_record_batch(&make_primary_batch(&[
        ("000001.SZ", "20240112", 10.2),
        ("000001.SZ", "20240120", 12.5),
    ]))
    .unwrap();
    let tampered_bytes = serialize_table_to_parquet_bytes(&tampered_tbl);
    std::fs::write(&cached_path, tampered_bytes).unwrap();

    // Offline cache-hit path (no URL env set) must fail closed with VisibilityBreach
    let err = load_clickhouse_table_with_env(
        &ch_spec,
        "ts_code",
        Some("trade_date"),
        Some(cutoff),
        None,
        |_| None,
    )
    .unwrap_err();

    match err {
        DataError::VisibilityBreach { ref reason } => {
            assert!(
                reason.contains("2024-01-15") && reason.contains("2024-01-20"),
                "expected cutoff and post-cutoff date in VisibilityBreach reason, got: {reason}"
            );
        }
        other => panic!("expected DataError::VisibilityBreach, got: {other:?}"),
    }

    // Tampered cache file missing the date column on a non-empty table must also fail closed
    let missing_date_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("ts_code", DataType::Utf8, false),
            Field::new("close", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(vec!["000001.SZ"])),
            Arc::new(Float64Array::from(vec![10.2])),
        ],
    )
    .unwrap();
    let missing_date_tbl = DataTable::from_record_batch(&missing_date_batch).unwrap();
    std::fs::write(
        &cached_path,
        serialize_table_to_parquet_bytes(&missing_date_tbl),
    )
    .unwrap();

    let err_missing = load_clickhouse_table_with_env(
        &ch_spec,
        "ts_code",
        Some("trade_date"),
        Some(cutoff),
        None,
        |_| None,
    )
    .unwrap_err();
    assert!(
        matches!(err_missing, DataError::VisibilityBreach { .. }),
        "expected VisibilityBreach when non-empty table misses date_col, got: {err_missing:?}"
    );
}
