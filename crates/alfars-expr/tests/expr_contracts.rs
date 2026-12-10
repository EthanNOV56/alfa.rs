use std::sync::Arc;

use alfars_contracts::domain_ids::expr::FactorId;
use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::{DataVersion, InstrumentId, SchemaVersion, SourceId, StorageHandle};
use alfars_core::time::{
    CalendarDay, CalendarFacts, CalendarKind, CalendarVersion, Date, Frequency, Timestamp,
    TradingDate,
};
use alfars_data::{
    AssetClass, BoundCalendar, CaliberDecl, DatasetDescriptor, DatasetRegistry, DisclosureDecl,
    FieldName, Panel, PanelCore, PanelInputLineage, PanelPriceBasis, PanelVersion, PitRule,
};
use alfars_expr::{
    EvalEngine, ExprInput, OperatorRegistry, PreparedEvalRequest, parse_checked_program,
};

/// Build a canonical multi-field daily `Panel` from `(field_name, rows_x_instr)` matrices.
fn make_panel(mut fields: Vec<(&str, Vec<Vec<f64>>)>) -> Panel {
    assert!(!fields.is_empty());
    fields.sort_by_key(|(name, _)| *name);
    let row_count = fields[0].1.len();
    assert!(row_count > 0);
    let instrument_count = fields[0].1[0].len();
    assert!(instrument_count > 0);
    assert!(fields.iter().all(|(_, rows)| {
        rows.len() == row_count && rows.iter().all(|r| r.len() == instrument_count)
    }));

    let dates = (1..=row_count)
        .map(|day| TradingDate::from_days(day as u64))
        .collect::<Vec<_>>();
    let instruments = (1..=instrument_count)
        .map(|id| InstrumentId::new(id as u64))
        .collect::<Vec<_>>();
    let field_names = fields
        .iter()
        .map(|(name, _)| FieldName::new(*name))
        .collect::<Vec<_>>();

    let mut values = Vec::with_capacity(fields.len() * row_count * instrument_count);
    for (_, rows) in &fields {
        for row in rows {
            values.extend_from_slice(row);
        }
    }
    let missing = values
        .iter()
        .map(|v| v.is_nan().then_some(MissingReason::Missing))
        .collect::<Vec<_>>();

    let core = PanelCore::try_new(fields.len(), dates, instruments.clone(), values, missing)
        .expect("canonical PanelCore");

    let mut registry = DatasetRegistry::new();
    let mut lineages = Vec::with_capacity(instrument_count);
    for (offset, instrument) in instruments.iter().enumerate() {
        let descriptor = DatasetDescriptor {
            name: format!("expr-contracts-fixture-{}", offset + 1),
            market: "CN".to_string(),
            asset_class: AssetClass::Equity,
            contract: alfars_data::testkit::tick_contract(),
            caliber: CaliberDecl {
                entries: Vec::new(),
            },
            disclosure: DisclosureDecl {
                ready_by: "18:00".to_string(),
                pit_rule: PitRule::EarliestKnowable,
            },
            frequency: Frequency::D1,
            source: SourceId(1),
            storage: StorageHandle::new(1),
        };
        let dataset = registry.register(descriptor).expect("register dataset");
        lineages.push(PanelInputLineage::new(
            *instrument,
            field_names.clone(),
            DataVersion {
                dataset,
                schema: SchemaVersion { major: 1, minor: 0 },
                fingerprint: format!("expr-contracts-ver-{}", offset + 1),
                created_at: Timestamp::from_micros(1),
                supersedes: None,
            },
        ));
    }

    let civil_date = Date::from_civil(2024, 6, 12).expect("valid fixture date");
    let session = |hour, minute| {
        Timestamp::from_civil_utc(2024, 6, 12, hour, minute, 0, 0).expect("valid CN session")
    };
    let calendar = BoundCalendar::try_new(
        "expr-contracts-calendar".to_string(),
        Arc::new(CalendarFacts {
            kind: CalendarKind::Trading,
            version: CalendarVersion::Official,
            market: "CN".to_string(),
            days: vec![CalendarDay {
                date: civil_date,
                sessions: vec![
                    (session(1, 30), session(3, 30)),
                    (session(5, 0), session(7, 0)),
                ],
                tags: Vec::new(),
            }],
            published_at: Timestamp::from_micros(1),
        }),
    )
    .expect("valid calendar");

    let version = PanelVersion::try_new(
        &registry,
        field_names,
        lineages,
        Timestamp::from_micros(2),
        calendar.lineage().clone(),
        None,
        PanelPriceBasis::Raw,
        &core,
    )
    .expect("valid PanelVersion");
    Panel::try_new(core, Vec::new(), version).expect("valid Panel")
}

fn eval_program(src: &str, panel: &Panel, id: u64) -> Vec<f64> {
    let reg = OperatorRegistry::platform();
    let checked = parse_checked_program(src, &reg)
        .unwrap_or_else(|e| panic!("failed to parse `{src}`: {e:?}"));
    let req = PreparedEvalRequest::new(
        FactorId::new(id),
        checked,
        vec![ExprInput::panel(panel.clone())],
        "CN".into(),
        None,
        None,
        &reg,
    )
    .unwrap_or_else(|e| panic!("failed to prepare `{src}`: {e:?}"));
    let engine = EvalEngine::new(&reg);
    engine
        .evaluate_batch(&req)
        .unwrap_or_else(|e| panic!("failed to evaluate `{src}`: {e:?}"))
        .values()
        .to_vec()
}

#[test]
fn af004_safe_log_exp_and_nan_predicates() {
    let panel = make_panel(vec![("v", vec![vec![0.0, -1.0, 1000.0, 1.0, f64::NAN]])]);

    let log_vals = eval_program("log(1d:v)", &panel, 4001);
    assert!(log_vals[0].is_nan());
    assert!(log_vals[1].is_nan());
    assert!((log_vals[3] - 0.0).abs() < 1e-15);

    let log10_vals = eval_program("log10(1d:v)", &panel, 4002);
    assert!(log10_vals[0].is_nan());
    assert!(log10_vals[1].is_nan());

    let exp_vals = eval_program("exp(1d:v)", &panel, 4003);
    assert!(
        exp_vals[2].is_nan(),
        "exp(1000.0) must clamp overflow to NaN"
    );
    assert!((exp_vals[0] - 1.0).abs() < 1e-15);

    let isnan_vals = eval_program("isnan(1d:v)", &panel, 4004);
    assert_eq!(isnan_vals[3], 0.0);
    assert_eq!(isnan_vals[4], 1.0);

    let isfinite_vals = eval_program("isfinite(1d:v)", &panel, 4005);
    assert_eq!(isfinite_vals[3], 1.0);
    assert_eq!(isfinite_vals[4], 0.0);

    let reg = OperatorRegistry::platform();
    for expr in [
        "if(isnan(cb_close), nan, 1)",
        "if(isfinite(cb_close), 1, NaN)",
        "ts_regbeta(cb_ret, stock_ret, 5)",
        "ts_regbeta(cb_ret, stock_ret, 5, 4)",
        "norm_cdf(cb_ret)",
        "norm_pdf(cb_ret)",
        "ts_skew(cb_ret, 5)",
        "ts_skew(cb_ret, 5, 4)",
        "ts_kurt(cb_ret, 5)",
        "ema(cb_close, 5)",
        "ema(cb_close, 5, 3)",
        "ffill(cb_close)",
        "ffill(cb_close, 3)",
        "cs_regresi(conv_prem, [conv_val, power(conv_val, 2)])",
        "cs_regresi(conv_prem, [conv_val, power(conv_val, 2)], 10)",
        "ts_mean(cb_close, 5, 4)",
        "ts_std(cb_close, 5, 4)",
        "ts_corr(cb_ret, stock_ret, 5, 4)",
        "ts_quantile(cb_close, 5, 0.5, 4)",
        "sma(cb_close, 5, 2, 3)",
    ] {
        parse_checked_program(expr, &reg).unwrap_or_else(|e| panic!("failed {expr}: {e:?}"));
    }
}

#[test]
fn af005_kernel_numeric_sanity() {
    // 1. ts_regbeta exact slope y = 2 * x + 1 with NaN gap
    let reg_panel = make_panel(vec![
        (
            "x",
            vec![vec![1.0], vec![2.0], vec![f64::NAN], vec![4.0], vec![5.0]],
        ),
        (
            "y",
            vec![vec![3.0], vec![5.0], vec![99.0], vec![9.0], vec![11.0]],
        ),
    ]);
    let b = eval_program("ts_regbeta(1d:y, 1d:x, 5, 3)", &reg_panel, 5001);
    assert!(b[0].is_nan() && b[1].is_nan() && b[2].is_nan());
    assert!((b[3] - 2.0).abs() < 1e-12);
    assert!((b[4] - 2.0).abs() < 1e-12);

    // 2. ffill with and without limit
    let ffill_panel = make_panel(vec![(
        "s",
        vec![
            vec![f64::NAN],
            vec![10.0],
            vec![f64::NAN],
            vec![f64::NAN],
            vec![20.0],
            vec![f64::NAN],
        ],
    )]);
    let u = eval_program("ffill(1d:s)", &ffill_panel, 5002);
    assert!(u[0].is_nan());
    assert_eq!(u[1..6], [10.0, 10.0, 10.0, 20.0, 20.0]);
    let lim = eval_program("ffill(1d:s, 1)", &ffill_panel, 5003);
    assert!(lim[0].is_nan());
    assert_eq!(lim[1], 10.0);
    assert_eq!(lim[2], 10.0);
    assert!(lim[3].is_nan());
    assert_eq!(lim[4], 20.0);
    assert_eq!(lim[5], 20.0);

    // 3. ema min_samples
    let ema_panel = make_panel(vec![(
        "s",
        vec![vec![1.0], vec![f64::NAN], vec![2.0], vec![3.0]],
    )]);
    let e = eval_program("ema(1d:s, 3, 2)", &ema_panel, 5004);
    assert!(e[0].is_nan() && e[1].is_nan());
    assert!((e[2] - 1.5).abs() < 1e-12);
    assert!((e[3] - 2.25).abs() < 1e-12);

    // 4. ts_skew / ts_kurt finite & zero for symmetric linear series
    let mom_panel = make_panel(vec![(
        "s",
        vec![vec![1.0], vec![2.0], vec![3.0], vec![4.0], vec![10.0]],
    )]);
    let sk = eval_program("ts_skew(1d:s, 5, 3)", &mom_panel, 5005);
    assert!(sk[0].is_nan() && sk[1].is_nan());
    assert!(sk[2].abs() < 1e-12);
    assert!(sk[4] > 1.0);

    let ku = eval_program("ts_kurt(1d:s, 5, 4)", &mom_panel, 5006);
    assert!(ku[0].is_nan() && ku[1].is_nan() && ku[2].is_nan());
    assert!(ku[3].is_finite() && ku[4].is_finite());

    // 5. cs_regresi with NaN instrument (exact quadratic y = 1 + x^2)
    let cs_panel = make_panel(vec![
        ("y", vec![vec![1.0, 2.0, 5.0, 10.0, 17.0, f64::NAN]]),
        ("x1", vec![vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]]),
        ("x2", vec![vec![0.0, 1.0, 4.0, 9.0, 16.0, 25.0]]),
    ]);
    let res = eval_program("cs_regresi(1d:y, [1d:x1, 1d:x2])", &cs_panel, 5007);
    for r in &res[..5] {
        assert!(r.abs() < 1e-11, "exact quadratic fit residual={r}");
    }
    assert!(res[5].is_nan());
}

#[test]
fn stage2b_collapsed_kernels_multiblock_and_edge_cases_via_public_dsl() {
    // Multi-block width (N = 70 > BLOCK = 64) exercising unified TS + CS row-major kernels.
    let rows = 12;
    let cols = 70;
    let mut x = vec![vec![0.0; cols]; rows];
    let mut y = vec![vec![0.0; cols]; rows];
    for r in 0..rows {
        for c in 0..cols {
            if r == 3 && c % 11 == 0 {
                x[r][c] = f64::NAN;
                y[r][c] = f64::NAN;
            } else if r == 5 && c < 2 {
                x[r][c] = if c == 0 { -0.0 } else { 0.0 };
                y[r][c] = (c as f64) + 1.0;
            } else {
                x[r][c] = 100.0 + ((r * 7 + c * 3) % 29) as f64 * 0.5;
                y[r][c] = 50.0 + ((r * 5 + c * 11) % 23) as f64 * 0.25;
            }
        }
    }
    let panel = make_panel(vec![("x", x), ("y", y)]);

    // Exercise every collapsed TS & CS kernel family end-to-end through public EvalEngine.
    for (idx, expr) in [
        "ts_mean(1d:x, 5)",
        "ts_sum(1d:x, 5)",
        "ts_std(1d:x, 5)",
        "ts_cov(1d:x, 1d:y, 5)",
        "ts_correlation(1d:x, 1d:y, 5)",
        "ts_delay(1d:x, 2)",
        "ts_delta(1d:x, 2)",
        "ts_count(1d:x, 5)",
        "returns(1d:x)",
        "ts_decay_linear(1d:x, 5)",
        "ts_slope(1d:x, 5)",
        "ts_rsquare(1d:x, 5)",
        "ts_resi(1d:x, 5)",
        "ts_min(1d:x, 5)",
        "ts_max(1d:x, 5)",
        "ts_argmax(1d:x, 5)",
        "ts_argmin(1d:x, 5)",
        "ts_quantile(1d:x, 5, 0.5)",
        "ts_skew(1d:x, 5)",
        "ts_kurt(1d:x, 6)",
        "cs_rank(1d:x)",
        "cs_rank_pct(1d:x)",
        "cs_rank_min_percentile(1d:x)",
        "cs_count(1d:x)",
        "cs_rank_desc(1d:x)",
        "cs_rank_band(1d:x, 2, 10)",
        "cs_top_k(1d:x, 5)",
    ]
    .iter()
    .enumerate()
    {
        let vals = eval_program(expr, &panel, 6000 + idx as u64);
        assert_eq!(vals.len(), rows * cols, "shape mismatch for {expr}");
        assert!(
            vals.iter().all(|v| !v.is_infinite()),
            "hygiene violation (+-Inf) for {expr}"
        );
        // Last row has valid observations across all 70 instruments.
        let last_row = &vals[(rows - 1) * cols..];
        assert!(
            last_row.iter().any(|v| v.is_finite()),
            "expected finite outputs on final row for {expr}"
        );
    }

    // Verify -0.0 / +0.0 tie in cs_rank_desc at row 5 (cols 0 and 1 must get identical rank).
    let rk_desc = eval_program("cs_rank_desc(1d:x)", &panel, 6100);
    assert_eq!(
        rk_desc[5 * cols].to_bits(),
        rk_desc[5 * cols + 1].to_bits(),
        "-0.0 and +0.0 must tie in cs_rank_desc"
    );
}
