//! Integration tests for `alfars_lab::pipeline`.

use std::collections::BTreeMap;

use alfars_lab::execution::reports::ExecutionSpec;
use alfars_lab::pipeline::{
    BlendSpec, BlendWeights, LgbmSpec, LinearSpec, ModelSpec, PipelineSpec, TruncationAuditReport,
    TruncationAuditRow, UniverseSpecDto, compare_aligned_matrices, count_universe_mismatches,
};

#[test]
fn pipeline_spec_canonical_json_and_fingerprint_are_order_independent() {
    let make_spec = |factors: Vec<(String, String)>| PipelineSpec {
        name: Some("demo".into()),
        mask: Some("u_mask".into()),
        universes: vec![UniverseSpecDto {
            name: "u_mask".into(),
            expr: "gt(close, 0)".into(),
            parent: None,
            description: None,
        }],
        factors,
        external_factor_hashes: BTreeMap::new(),
        learned_features: None,
        models: Some(vec![
            (
                "ridge".into(),
                ModelSpec::Linear(LinearSpec {
                    model: "ridge_cv".into(),
                    cadence_days: 15,
                    post_zscore: true,
                    ..LinearSpec::default()
                }),
            ),
            (
                "lgbm".into(),
                ModelSpec::Lgbm(LgbmSpec {
                    n_estimators: 32,
                    ..LgbmSpec::default()
                }),
            ),
        ]),
        blend: Some(BlendSpec {
            method: "zscore_average".into(),
            weights: Some(BlendWeights::Named(BTreeMap::from([
                ("ridge".to_string(), 0.6),
                ("lgbm".to_string(), 0.4),
            ]))),
            mask: None,
            missing_policy: "renormalize".into(),
        }),
        optimizer_json: None,
        direct_weights_guardrail: None,
        execution: Some(ExecutionSpec::default()),
    };

    let p1 = make_spec(vec![
        ("f1".into(), "neg(close)".into()),
        ("f2".into(), "ts_mean(close, 5)".into()),
    ]);
    let p2 = make_spec(vec![
        ("f2".into(), "ts_mean(close, 5)".into()),
        ("f1".into(), "neg(close)".into()),
    ]);

    assert_eq!(p1.to_canonical_json(Some(2)), p2.to_canonical_json(Some(2)));
    assert_eq!(p1.fingerprint(), p2.fingerprint());
    assert_eq!(p1.fingerprint().len(), 16);
}

#[test]
fn compare_aligned_matrices_exact_nan_mismatch_and_future_zero() {
    let f_dates = vec![
        "2024-01-02".into(),
        "2024-01-03".into(),
        "2024-01-04".into(),
    ];
    let f_syms = vec!["A".into(), "B".into(), "FUTURE".into()];
    let f_vals = vec![
        1.0,
        f64::NAN,
        0.0, // 2024-01-02
        2.0,
        3.0,
        0.0, // 2024-01-03
        4.0,
        5.0,
        0.25, // 2024-01-04
    ];

    let t_dates = vec!["2024-01-02".into(), "2024-01-03".into()];
    let t_syms = vec!["A".into(), "B".into()];
    let t_vals = vec![1.0, f64::NAN, 2.0, 3.0];

    let res = compare_aligned_matrices(
        &f_dates,
        &f_syms,
        &f_vals,
        &t_dates,
        &t_syms,
        &t_vals,
        Some("2024-01-02"),
        "2024-01-03",
        true,
    );
    assert_eq!(res.max_abs_diff, 0.0);
    assert_eq!(res.n_dates, 2);
    assert_eq!(res.n_symbols, 2);

    let mut leaked = f_vals.clone();
    leaked[2] = 0.05;
    let res_leak = compare_aligned_matrices(
        &f_dates,
        &f_syms,
        &leaked,
        &t_dates,
        &t_syms,
        &t_vals,
        None,
        "2024-01-03",
        true,
    );
    assert!((res_leak.max_abs_diff - 0.05).abs() < 1e-12);

    let t_nan_mismatch = vec![1.0, 0.0, 2.0, 3.0];
    let res_nan = compare_aligned_matrices(
        &f_dates,
        &f_syms,
        &f_vals,
        &t_dates,
        &t_syms,
        &t_nan_mismatch,
        None,
        "2024-01-03",
        false,
    );
    assert!(res_nan.max_abs_diff.is_infinite());

    let res_empty = compare_aligned_matrices(
        &f_dates,
        &f_syms,
        &f_vals,
        &t_dates,
        &t_syms,
        &t_vals,
        Some("2025-01-01"),
        "2025-01-05",
        false,
    );
    assert!(res_empty.max_abs_diff.is_infinite());
    assert_eq!(res_empty.n_dates, 0);
}

#[test]
fn count_universe_mismatches_detects_cell_and_future_symbol_diffs() {
    let f_dates = vec!["2024-01-02".into(), "2024-01-03".into()];
    let f_codes = vec!["A".into(), "B".into(), "C".into()];
    let f_vals = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0];

    let t_dates = vec!["2024-01-02".into(), "2024-01-03".into()];
    let t_codes = vec!["A".into(), "B".into()];
    let t_vals = vec![1.0, 0.0, 1.0, 1.0];

    assert_eq!(
        count_universe_mismatches(
            &f_dates,
            &f_codes,
            &f_vals,
            &t_dates,
            &t_codes,
            &t_vals,
            "2024-01-02",
            "2024-01-02",
        ),
        0
    );
    assert_eq!(
        count_universe_mismatches(
            &f_dates,
            &f_codes,
            &f_vals,
            &t_dates,
            &t_codes,
            &t_vals,
            "2024-01-02",
            "2024-01-03",
        ),
        1
    );
}

#[test]
fn truncation_audit_report_summary_batch_and_html() {
    let rows = vec![
        TruncationAuditRow {
            trunc_date: "2024-03-01".into(),
            n_dates: 20,
            n_symbols: 13,
            universe_mismatch_cells: 0,
            signal_max_abs_diff: 0.0,
            weight_max_abs_diff: Some(0.0),
            max_abs_diff: 0.0,
            passed: true,
            elapsed_ms: 12.34,
        },
        TruncationAuditRow {
            trunc_date: "2024-04-01".into(),
            n_dates: 40,
            n_symbols: 15,
            universe_mismatch_cells: 0,
            signal_max_abs_diff: 0.0,
            weight_max_abs_diff: None,
            max_abs_diff: 0.0,
            passed: true,
            elapsed_ms: 15.66,
        },
    ];
    let report = TruncationAuditReport::from_rows(
        "deadbeef01234567",
        &["2024-03-01".into(), "2024-04-01".into()],
        0.0,
        rows,
        28.0,
    );
    assert!(report.passed);
    assert_eq!(report.max_abs_diff, 0.0);
    assert_eq!(report.universe_mismatch_cells, 0);
    assert_eq!(report.fingerprint.len(), 16);
    assert_eq!(report.elapsed_ms, 28.0);

    let batch = report.summary_record_batch().unwrap();
    assert_eq!(batch.num_rows(), 2);
    assert_eq!(batch.num_columns(), 9);

    let html = report.render_html();
    assert!(html.contains("PASSED"));
    assert!(html.contains("2024-03-01"));
    assert!(html.contains("—"));
    assert!(report.repr_string().contains("passed=True"));
}
