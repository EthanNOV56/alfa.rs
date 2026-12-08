//! End-to-end pure-Rust integration tests for L3 `DataSpec` + `ForeignAsset` +
//! direct in-memory `AlfarsLab` construction (`from_data_table`, `from_parquet_direct`,
//! `from_data_spec_direct`, `rebind_data_table`, zero temp files).
//!
//! All fixtures are explicitly labeled synthetic mathematical/PIT verification panels.

use std::collections::BTreeMap;

use arrow::array::StringArray;
use chrono::{Datelike, Duration, NaiveDate};

use alfars_data::panel::dataspec::{
    ColumnData, DataSpec, DataTable, ForeignAsset, InMemoryEnvOptions, StaticJoin, TableSource,
    UniverseSpec, left_join_sidecar_table, write_table_parquet,
};
use alfars_lab::AlfarsLab;
use alfars_lab::dataspec::{DirectLabOptions, SidecarJoinInput};
use alfars_lab::factor_matrix::{
    FactorMatrixCandidate, FactorMatrixRequest, eval_raw_factor_matrix, eval_universe_mask_matrix,
    run_factor_matrix,
};
use alfars_lab::records::FactorValueRecord;

fn eval_single_factor(lab: &mut AlfarsLab, expr: &str) -> FactorValueRecord {
    let candidates = [FactorMatrixCandidate {
        key: "f0".into(),
        aliases: Vec::new(),
        name: "f0".into(),
        expression: expr.into(),
        direction: "long".into(),
        class: None,
        factor_id: None,
    }];
    let req = FactorMatrixRequest {
        universe: None,
        mask: None,
        frequency: alfars_core::time::Frequency::D1,
        market: "CN",
        candidates: &candidates,
        max_task_allocation_bytes: 2 * 1024 * 1024 * 1024,
        max_threads: Some(2),
        cache_dir: None,
        caller_retained_bytes: 0,
    };
    let mut recs = Vec::new();
    let outcome = run_factor_matrix(lab, &req, &mut |v| {
        recs.push(v.record);
        Ok(())
    })
    .expect("run_factor_matrix succeeds");
    assert!(
        outcome.failures.is_empty(),
        "unexpected eval errors: {:?}",
        outcome.failures
    );
    recs.pop().expect("one factor record")
}

fn business_dates(start: NaiveDate, count: usize) -> Vec<String> {
    let mut out = Vec::with_capacity(count);
    let mut cur = start;
    while out.len() < count {
        if cur.weekday().num_days_from_monday() < 5 {
            out.push(cur.format("%Y%m%d").to_string());
        }
        cur += Duration::days(1);
    }
    out
}

fn make_stock_table(dates: &[String], syms: &[String]) -> DataTable {
    let n = dates.len() * syms.len();
    let mut td = Vec::with_capacity(n);
    let mut ts = Vec::with_capacity(n);
    let mut open = Vec::with_capacity(n);
    let mut high = Vec::with_capacity(n);
    let mut low = Vec::with_capacity(n);
    let mut close = Vec::with_capacity(n);
    let mut vwap = Vec::with_capacity(n);
    let mut vol = Vec::with_capacity(n);
    let mut amt = Vec::with_capacity(n);

    for (si, sym) in syms.iter().enumerate() {
        for (di, d) in dates.iter().enumerate() {
            td.push(d.as_str());
            ts.push(sym.as_str());
            let c = 10.0 + (si as f64) * 2.0 + (di as f64) * 0.1;
            open.push(c - 0.1);
            high.push(c + 0.5);
            low.push(c - 0.5);
            close.push(c);
            vwap.push(c);
            vol.push(10_000.0 + (si as f64) * 100.0);
            amt.push(((si + 1) as f64) * 1e7);
        }
    }

    DataTable::try_new(vec![
        ("trade_date".into(), ColumnData::Str(StringArray::from(td))),
        ("ts_code".into(), ColumnData::Str(StringArray::from(ts))),
        ("open".into(), ColumnData::f64_non_null(open)),
        ("high".into(), ColumnData::f64_non_null(high)),
        ("low".into(), ColumnData::f64_non_null(low)),
        ("close".into(), ColumnData::f64_non_null(close)),
        ("vwap".into(), ColumnData::f64_non_null(vwap)),
        ("volume".into(), ColumnData::f64_non_null(vol)),
        ("amount".into(), ColumnData::f64_non_null(amt)),
    ])
    .unwrap()
}

fn make_cb_table(dates: &[String], cb_syms: &[String], stk_syms: &[String]) -> DataTable {
    let n = dates.len() * cb_syms.len();
    let mut td = Vec::with_capacity(n);
    let mut ts = Vec::with_capacity(n);
    let mut fk = Vec::with_capacity(n);
    let mut open = Vec::with_capacity(n);
    let mut high = Vec::with_capacity(n);
    let mut low = Vec::with_capacity(n);
    let mut close = Vec::with_capacity(n);
    let mut vwap = Vec::with_capacity(n);
    let mut vol = Vec::with_capacity(n);
    let mut amt = Vec::with_capacity(n);

    for (si, (cb, stk)) in cb_syms.iter().zip(stk_syms.iter()).enumerate() {
        for (di, d) in dates.iter().enumerate() {
            td.push(d.as_str());
            ts.push(cb.as_str());
            fk.push(stk.as_str());
            let c = 100.0 + (si as f64) + (di as f64) * 0.2;
            open.push(c - 0.1);
            high.push(c + 0.5);
            low.push(c - 0.5);
            close.push(c);
            vwap.push(c);
            vol.push(1_000.0);
            amt.push(((si + 1) as f64) * 5e6);
        }
    }

    DataTable::try_new(vec![
        ("trade_date".into(), ColumnData::Str(StringArray::from(td))),
        ("ts_code".into(), ColumnData::Str(StringArray::from(ts))),
        ("stk_code".into(), ColumnData::Str(StringArray::from(fk))),
        ("open".into(), ColumnData::f64_non_null(open)),
        ("high".into(), ColumnData::f64_non_null(high)),
        ("low".into(), ColumnData::f64_non_null(low)),
        ("close".into(), ColumnData::f64_non_null(close)),
        ("vwap".into(), ColumnData::f64_non_null(vwap)),
        ("volume".into(), ColumnData::f64_non_null(vol)),
        ("amount".into(), ColumnData::f64_non_null(amt)),
    ])
    .unwrap()
}

#[test]
fn test_from_data_table_and_sidecar_rebind_in_memory() {
    let dates = business_dates(NaiveDate::from_ymd_opt(2024, 1, 2).unwrap(), 15);
    let syms = vec!["000001.SZ".into(), "000002.SZ".into(), "600000.SH".into()];
    let tbl = make_stock_table(&dates, &syms);

    let opts = DirectLabOptions {
        env_opts: InMemoryEnvOptions {
            allow_custom_fields: true,
            cutoff: Some(NaiveDate::from_ymd_opt(2024, 1, 22).unwrap()),
            ..Default::default()
        },
        data_range: Some((
            NaiveDate::from_ymd_opt(2024, 1, 2).unwrap(),
            NaiveDate::from_ymd_opt(2024, 1, 22).unwrap(),
        )),
    };

    let mut built = AlfarsLab::from_data_table(tbl, opts).expect("from_data_table succeeds");
    assert_eq!(built.meta.symbols.len(), 3);

    // Evaluate a factor directly over the in-memory Pool (zero disk I/O!)
    let eval_out = eval_single_factor(&mut built.lab, "ts_mean(close, 3)");
    assert_eq!(eval_out.dates().len(), 15);
    assert_eq!(eval_out.values().len(), 45);

    // Sidecar join + in-place rebind preserves cutoff & data_range
    let side_tbl = DataTable::try_new(vec![
        (
            "ts_code".into(),
            ColumnData::Str(StringArray::from(vec![
                "000001.SZ",
                "000002.SZ",
                "600000.SH",
            ])),
        ),
        (
            "sector".into(),
            ColumnData::Str(StringArray::from(vec!["bank", "real_estate", "bank"])),
        ),
        (
            "score".into(),
            ColumnData::f64_non_null(vec![1.0, 2.0, 3.0]),
        ),
    ])
    .unwrap();

    let (joined, attached) =
        left_join_sidecar_table(&built.table, &side_tbl, &["ts_code".into()], None, None)
            .expect("sidecar left join succeeds");
    assert_eq!(attached, vec!["sector".to_string(), "score".to_string()]);

    let rebind_opts = InMemoryEnvOptions {
        allow_custom_fields: true,
        cutoff: Some(NaiveDate::from_ymd_opt(2024, 1, 22).unwrap()),
        ..Default::default()
    };
    built
        .lab
        .rebind_data_table(std::sync::Arc::new(joined), &rebind_opts)
        .expect("rebind succeeds");

    let score_out = eval_single_factor(&mut built.lab, "score");
    assert!(
        score_out
            .values()
            .iter()
            .any(|v| v.is_some_and(|x| (x - 1.0).abs() < 1e-12))
    );
}

#[test]
fn test_from_data_spec_direct_with_foreign_asset_two_tier_and_post_derived() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();

    let dates = business_dates(NaiveDate::from_ymd_opt(2024, 1, 2).unwrap(), 40);
    let stk_syms: Vec<String> = (0..12).map(|i| format!("{:06}.SH", 600000 + i)).collect();
    let cb_syms: Vec<String> = (0..4).map(|i| format!("1100{:02}.SH", i)).collect();

    let stk_tbl = make_stock_table(&dates, &stk_syms);
    let cb_tbl = make_cb_table(&dates[20..], &cb_syms, &stk_syms[..4]);

    let stk_pq = root.join("stk.parquet");
    let cb_pq = root.join("cb.parquet");
    write_table_parquet(&stk_tbl, &stk_pq, false).unwrap();
    write_table_parquet(&cb_tbl, &cb_pq, false).unwrap();

    let basic_tbl = DataTable::try_new(vec![
        (
            "ts_code".into(),
            ColumnData::Str(StringArray::from(
                stk_syms.iter().map(String::as_str).collect::<Vec<_>>(),
            )),
        ),
        (
            "list_date".into(),
            ColumnData::Str(StringArray::from(vec!["20200102"; stk_syms.len()])),
        ),
    ])
    .unwrap();
    let basic_pq = root.join("basic.parquet");
    write_table_parquet(&basic_tbl, &basic_pq, false).unwrap();

    let u_hard = UniverseSpec::try_new("stk_hard", "ge(close, 5.0)", None, None).unwrap();
    let u_top = UniverseSpec::try_new(
        "stk_top",
        "gt(cs_rank_pct(amount), 0.25)",
        Some("stk_hard".into()),
        None,
    )
    .unwrap();

    let mut stk_spec = DataSpec::new(TableSource::new(&stk_pq));
    stk_spec.joins.push(StaticJoin::new(&basic_pq).into());
    stk_spec.universes = vec![u_hard, u_top];

    let mut fa = ForeignAsset::new(stk_spec);
    fa.foreign_key = "stk_code".into();
    fa.target_key = "ts_code".into();
    fa.project_fields = Some(vec![
        ("stk_close".into(), "close".into()),
        ("stk_ma5".into(), "ts_mean(close, 5)".into()),
    ]);
    fa.project_universes = Some(vec!["stk_hard".into(), "stk_top".into()]);
    fa.lookback_days = Some(10);

    let cb_u =
        UniverseSpec::try_new("cb_elig", "underlying.in_universe('stk_hard')", None, None).unwrap();

    let mut cb_spec = DataSpec::new(TableSource::new(&cb_pq));
    cb_spec.foreign_assets.insert("underlying".into(), fa);
    // Auto-deferred derived referencing projected ForeignAsset field!
    cb_spec
        .derived
        .push(("parity_ratio".into(), "close / stk_close".into()));
    cb_spec
        .post_derived
        .push(("ma_spread".into(), "stk_close - stk_ma5".into()));
    cb_spec.universes = vec![cb_u];

    let cutoff = NaiveDate::parse_from_str(dates.last().unwrap(), "%Y%m%d").unwrap();
    let warmup = NaiveDate::parse_from_str(&dates[20], "%Y%m%d").unwrap();

    // 1) Pure in-memory boot (cache_dir = None -> zero temp files written!)
    let (mut built, avail_dates, avail_syms, cache_hit) = AlfarsLab::from_data_spec_direct(
        &cb_spec,
        Some(cutoff),
        Some(warmup),
        Some((warmup, cutoff)),
        None,
        "CN",
        "research",
    )
    .expect("from_data_spec_direct succeeds");

    assert!(!cache_hit);
    assert_eq!(avail_dates.len(), 20);
    assert_eq!(avail_syms.len(), 4);
    assert!(built.table.has_column("stk_close"));
    assert!(built.table.has_column("__fa__underlying__stk_close"));
    assert!(built.table.has_column("__fa_univ__underlying__stk_hard"));
    assert!(built.table.has_column("__fa_univ__underlying__stk_top"));
    assert!(built.table.has_column("parity_ratio"));
    assert!(built.table.has_column("ma_spread"));

    // Evaluate both projected field and post-derived field via AlfarsLab
    // (row 0 is None due to the mandatory 1-session lag guard; rows 1..end are exact close/stk_close)
    let pr = eval_single_factor(&mut built.lab, "parity_ratio");
    assert_eq!(pr.dates().len(), 20);
    assert!(pr.values()[..4].iter().all(|v| v.is_none()));
    assert!(
        pr.values()[4..]
            .iter()
            .all(|v| v.is_some_and(|x| x.is_finite() && x > 0.0)),
        "parity_ratio values[4..]: {:?}",
        &pr.values()[4..pr.values().len().min(12)]
    );

    // Evaluate cascading ForeignAsset universe directly in AlfarsLab
    let u_mat =
        eval_universe_mask_matrix(&mut built.lab, "cb_elig", 2 * 1024 * 1024 * 1024, Some(2))
            .expect("eval cb_elig universe succeeds");
    assert_eq!(u_mat.dates.len(), 20);
    assert!(u_mat.values.iter().all(|&v| v == 1.0));

    // 2) Cache-backed boot writes cache on miss and hits on second call
    let cache_dir = root.join("cache");
    let (_, _, _, hit1) = AlfarsLab::from_data_spec_direct(
        &cb_spec,
        Some(cutoff),
        Some(warmup),
        Some((warmup, cutoff)),
        Some(&cache_dir),
        "CN",
        "research",
    )
    .expect("cache miss boot succeeds");
    assert!(!hit1);

    let (_, _, _, hit2) = AlfarsLab::from_data_spec_direct(
        &cb_spec,
        Some(cutoff),
        Some(warmup),
        Some((warmup, cutoff)),
        Some(&cache_dir),
        "CN",
        "research",
    )
    .expect("cache hit boot succeeds");
    assert!(hit2);
}

#[test]
fn test_from_parquet_direct_with_sidecar_and_cutoff() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();

    let dates = business_dates(NaiveDate::from_ymd_opt(2024, 1, 2).unwrap(), 10);
    let syms = vec!["000001.SZ".into(), "000002.SZ".into()];
    let tbl = make_stock_table(&dates, &syms);
    let pq = root.join("panel.parquet");
    write_table_parquet(&tbl, &pq, false).unwrap();

    let side_tbl = DataTable::try_new(vec![
        (
            "ts_code".into(),
            ColumnData::Str(StringArray::from(vec!["000001.SZ", "000002.SZ"])),
        ),
        ("beta".into(), ColumnData::f64_non_null(vec![1.2, 0.8])),
    ])
    .unwrap();
    let sidecars = vec![SidecarJoinInput {
        table: side_tbl,
        on: vec!["ts_code".into()],
        fields: Some(vec!["beta".into()]),
        aliases: Some(BTreeMap::from([("beta".into(), "mkt_beta".into())])),
    }];

    let cut = NaiveDate::parse_from_str(&dates[4], "%Y%m%d").unwrap();
    let opts = DirectLabOptions {
        env_opts: InMemoryEnvOptions {
            allow_custom_fields: true,
            cutoff: Some(cut),
            ..Default::default()
        },
        data_range: Some((NaiveDate::parse_from_str(&dates[0], "%Y%m%d").unwrap(), cut)),
    };

    let mut built = AlfarsLab::from_parquet_direct(&pq, &sidecars, None, None, opts)
        .expect("from_parquet_direct succeeds");
    assert_eq!(built.table.num_rows(), 10); // 5 dates x 2 symbols (physically truncated!)
    let out = eval_single_factor(&mut built.lab, "mkt_beta");
    assert_eq!(out.dates().len(), 5);
    assert!(
        out.values()
            .iter()
            .any(|v| v.is_some_and(|x| (x - 1.2).abs() < 1e-12))
    );
}

#[test]
fn af082_dataspec_derived_and_expr_dsl_share_untruncated_calendar_with_zero_drift() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let root = tmp.path();

    // Synthetic static exchange calendar covering 2022-01-04..=2022-01-14
    // (explicitly includes post-cutoff trading dates 2022-01-12 and 2022-01-13).
    let cal_dates = vec![
        "20220104", "20220105", "20220106", "20220107", "20220110", "20220111", "20220112",
        "20220113", "20220114",
    ];
    let cal_tbl = DataTable::try_new(vec![
        (
            "cal_date".into(),
            ColumnData::Str(StringArray::from(cal_dates.clone())),
        ),
        (
            "is_open".into(),
            ColumnData::I64 {
                values: vec![1; cal_dates.len()],
                valid: None,
            },
        ),
    ])
    .expect("valid calendar table");
    let cal_pq = root.join("trade_cal.parquet");
    write_table_parquet(&cal_tbl, &cal_pq, false).expect("write cal parquet");

    // Synthetic panel spanning 2022-01-04..=2022-01-13 with YYYYMMDD numeric columns
    // (`td_num`, `fut_num`) so Stage-2 Expr DSL exercises AF-082 YYYYMMDD decoding.
    let panel_dates = &cal_dates[..8];
    let syms = ["000001.SZ", "000002.SZ"];
    let n = panel_dates.len() * syms.len();
    let mut td = Vec::with_capacity(n);
    let mut ts = Vec::with_capacity(n);
    let mut open = Vec::with_capacity(n);
    let mut high = Vec::with_capacity(n);
    let mut low = Vec::with_capacity(n);
    let mut close = Vec::with_capacity(n);
    let mut vwap = Vec::with_capacity(n);
    let mut vol = Vec::with_capacity(n);
    let mut amt = Vec::with_capacity(n);
    let mut td_num = Vec::with_capacity(n);
    let mut fut_num = Vec::with_capacity(n);

    for (si, &sym) in syms.iter().enumerate() {
        for (di, &d) in panel_dates.iter().enumerate() {
            td.push(d);
            ts.push(sym);
            let c = 10.0 + (si as f64) + (di as f64) * 0.1;
            open.push(c - 0.1);
            high.push(c + 0.2);
            low.push(c - 0.2);
            close.push(c);
            vwap.push(c);
            vol.push(10_000.0);
            amt.push(1e7);
            td_num.push(d.parse::<f64>().expect("valid YYYYMMDD float"));
            fut_num.push(20220113.0);
        }
    }

    let panel_tbl = DataTable::try_new(vec![
        ("trade_date".into(), ColumnData::Str(StringArray::from(td))),
        ("ts_code".into(), ColumnData::Str(StringArray::from(ts))),
        ("open".into(), ColumnData::f64_non_null(open)),
        ("high".into(), ColumnData::f64_non_null(high)),
        ("low".into(), ColumnData::f64_non_null(low)),
        ("close".into(), ColumnData::f64_non_null(close)),
        ("vwap".into(), ColumnData::f64_non_null(vwap)),
        ("volume".into(), ColumnData::f64_non_null(vol)),
        ("amount".into(), ColumnData::f64_non_null(amt)),
        ("td_num".into(), ColumnData::f64_non_null(td_num)),
        ("fut_num".into(), ColumnData::f64_non_null(fut_num)),
    ])
    .expect("valid panel table");
    let panel_pq = root.join("panel.parquet");
    write_table_parquet(&panel_tbl, &panel_pq, false).expect("write panel parquet");

    let mut spec = DataSpec::new(TableSource::new(&panel_pq));
    spec.calendar = Some(TableSource::new(&cal_pq));
    spec.allow_custom_fields = true;
    spec.derived.push((
        "rem_derived".into(),
        "cal_trading_days_between(trade_date, \"20220113\")".into(),
    ));

    let assert_cutoff_exact = |cutoff_str: &str,
                               expected: &[f64],
                               cache_dir: Option<&std::path::Path>,
                               expect_cache_hit: bool| {
        let cutoff = NaiveDate::parse_from_str(cutoff_str, "%Y-%m-%d").expect("valid cutoff");
        let (mut built, avail_dates, avail_syms, cache_hit) = AlfarsLab::from_data_spec_direct(
            &spec,
            Some(cutoff),
            None,
            None,
            cache_dir,
            "CN",
            "research",
        )
        .expect("from_data_spec_direct succeeds");
        assert_eq!(cache_hit, expect_cache_hit);
        assert_eq!(avail_dates.len(), expected.len());
        assert_eq!(avail_syms.len(), syms.len());

        // Lab static calendar must retain all 9 untruncated trading days despite cutoff.
        let full_cal = built
            .lab
            .full_trading_calendar_days()
            .expect("static calendar available");
        assert_eq!(full_cal.len(), cal_dates.len());

        // 1) Stage-1 DataSpec.derived column evaluated through Stage-2 raw factor matrix
        let derived_raw = eval_raw_factor_matrix(
            &mut built.lab,
            "rem_derived",
            "long",
            None,
            None,
            "CN",
            1024 * 1024 * 1024,
            Some(2),
        )
        .expect("eval rem_derived succeeds");
        // 2) Stage-2 Expr DSL `cal_trading_days_between(td_num, fut_num)` on YYYYMMDD floats
        let dsl_raw = eval_raw_factor_matrix(
            &mut built.lab,
            "cal_trading_days_between(td_num, fut_num)",
            "long",
            None,
            None,
            "CN",
            1024 * 1024 * 1024,
            Some(2),
        )
        .expect("eval Expr DSL cal_trading_days_between succeeds");

        assert_eq!(derived_raw.dates.len(), expected.len());
        assert_eq!(dsl_raw.dates.len(), expected.len());
        let n_assets = derived_raw.codes.len();
        assert_eq!(n_assets, syms.len());

        for (r, &exp) in expected.iter().enumerate() {
            for c in 0..n_assets {
                let d_val = derived_raw.values[r * n_assets + c];
                let e_val = dsl_raw.values[r * n_assets + c];
                assert_eq!(
                    d_val.to_bits(),
                    exp.to_bits(),
                    "cutoff={cutoff_str} DataSpec.derived row={r} col={c}: expected {exp}, got {d_val}"
                );
                assert_eq!(
                    e_val.to_bits(),
                    exp.to_bits(),
                    "cutoff={cutoff_str} Expr DSL row={r} col={c}: expected {exp}, got {e_val}"
                );
            }
        }
    };

    // cutoff = 2022-01-11 -> [7.0, 6.0, 5.0, 4.0, 3.0, 2.0] (in-memory, cache miss, cache hit)
    let exp_11 = [7.0, 6.0, 5.0, 4.0, 3.0, 2.0];
    assert_cutoff_exact("2022-01-11", &exp_11, None, false);
    let cache_dir = root.join("cache");
    assert_cutoff_exact("2022-01-11", &exp_11, Some(&cache_dir), false);
    assert_cutoff_exact("2022-01-11", &exp_11, Some(&cache_dir), true);

    // cutoff = 2022-01-07 -> [7.0, 6.0, 5.0, 4.0] (tol = 0.0 prefix truncation invariance)
    let exp_07 = [7.0, 6.0, 5.0, 4.0];
    assert_cutoff_exact("2022-01-07", &exp_07, None, false);
}
