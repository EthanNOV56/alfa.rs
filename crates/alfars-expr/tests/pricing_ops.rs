use std::sync::Arc;

use alfars_contracts::domain_ids::expr::FactorId;
use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::{DataVersion, InstrumentId, SchemaVersion, SourceId, StorageHandle};
use alfars_core::time::{CalendarDay, CalendarFacts, CalendarKind, CalendarVersion};
use alfars_core::time::{Date, Frequency, Timestamp, TradingDate};
use alfars_data::{
    AssetClass, BoundCalendar, CaliberDecl, DatasetDescriptor, DatasetRegistry, DisclosureDecl,
    FieldName, Panel, PanelCore, PanelInputLineage, PanelPriceBasis, PanelVersion, PitRule,
};
use alfars_expr::eval::ScalarPartition;
use alfars_expr::{
    EvalEngine, ExprInput, FactorError, OperatorRegistry, PreparedEvalRequest,
    parse_checked_expression,
};
use alfars_finmath::bs_call_price_and_vega;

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
            name: format!("af050-051-fixture-{}", offset + 1),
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
                fingerprint: format!("af050-051-ver-{}", offset + 1),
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
        "af050-051-calendar".to_string(),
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

#[test]
fn registry_order_preserves_legacy_prefix_and_appends_pricing_ops() {
    let reg = OperatorRegistry::platform();
    let listed = reg.list();
    assert!(listed.len() >= 85);
    // Legacy golden prefix [..83] must never shift.
    assert_eq!(listed[81].0, "normal_cdf");
    assert_eq!(listed[82].0, "fma");
    let interp_idx = listed
        .iter()
        .position(|id| id.0 == "interp_curve")
        .expect("interp_curve registered");
    assert_eq!(listed[interp_idx + 1].0, "bs_implied_vol");
    assert_eq!(listed[interp_idx + 2].0, "bond_ytm");
}

#[test]
fn parsing_and_arity_checking_for_bs_implied_vol_and_bond_ytm() {
    let reg = OperatorRegistry::platform();

    // Valid arities: bs_implied_vol takes 5..=7 scalar args.
    for expr in [
        "bs_implied_vol(opt_px, spot, strike, rf, tau)",
        "bs_implied_vol(opt_px, spot, strike, 0.025, tau, 0.01)",
        "bs_implied_vol(opt_px, spot, strike, 0.025, tau, 0.01, 3.0)",
    ] {
        parse_checked_expression(expr, &reg).unwrap_or_else(|e| panic!("failed {expr}: {e:?}"));
    }

    // Invalid arities for bs_implied_vol (<5 or >7).
    for bad in [
        "bs_implied_vol(opt_px, spot, strike, rf)",
        "bs_implied_vol(opt_px, spot, strike, rf, tau, 0.01, 3.0, 9.0)",
    ] {
        let err = parse_checked_expression(bad, &reg).unwrap_err();
        assert!(
            matches!(err, FactorError::ContractViolation { .. }),
            "expected ContractViolation for {bad}, got {err:?}"
        );
    }

    // Valid arities: bond_ytm takes 3..=6 scalar args (AF-051 + AF-070 redemption_inclusive).
    for expr in [
        "bond_ytm(price, remain_years, redemption)",
        "bond_ytm(price, remain_years, redemption, avg_coupon)",
        "bond_ytm(price, remain_years, redemption, 1.5, 0)",
        "bond_ytm(price, remain_years, redemption, avg_coupon, 1)",
        "bond_ytm(price, remain_years, redemption, avg_coupon, 0, 1)",
    ] {
        parse_checked_expression(expr, &reg).unwrap_or_else(|e| panic!("failed {expr}: {e:?}"));
    }

    // Invalid arities for bond_ytm (<3 or >6).
    for bad in [
        "bond_ytm(price, remain_years)",
        "bond_ytm(price, remain_years, redemption, 1.0, 0, 1, 99.0)",
    ] {
        let err = parse_checked_expression(bad, &reg).unwrap_err();
        assert!(
            matches!(err, FactorError::ContractViolation { .. }),
            "expected ContractViolation for {bad}, got {err:?}"
        );
    }
}

#[test]
fn bs_implied_vol_roundtrip_bounds_and_nan_hygiene() {
    let reg = OperatorRegistry::platform();
    let engine = EvalEngine::new(&reg);

    // 6 valid cases across ITM/ATM/OTM/short/long/high-vol + 6 invalid/arbitrage cases.
    let valid_specs: [(f64, f64, f64, f64, f64); 6] = [
        (100.0, 100.0, 0.025, 3.0, 0.25), // ATM
        (100.0, 115.0, 0.025, 3.0, 0.35), // OTM
        (125.0, 100.0, 0.030, 0.5, 0.18), // ITM
        (80.0, 110.0, 0.020, 5.0, 0.65),  // deep OTM, long tau
        (100.0, 100.0, 0.000, 0.05, 0.04),
        (100.0, 100.0, 0.020, 2.0, 1.85), // high vol
    ];

    let mut opt_px_r0 = Vec::new();
    let mut spot_r0 = Vec::new();
    let mut strike_r0 = Vec::new();
    let mut rf_r0 = Vec::new();
    let mut tau_r0 = Vec::new();
    for &(s, k, r, t, vol) in &valid_specs {
        let (px, _) = bs_call_price_and_vega(s, k, r, t, vol);
        opt_px_r0.push(px);
        spot_r0.push(s);
        strike_r0.push(k);
        rf_r0.push(r);
        tau_r0.push(t);
    }

    // Row 1: invalid / out-of-bounds / NaN inputs -> all must emit NaN (zero ±Inf).
    let (px_high, _) = bs_call_price_and_vega(100.0, 100.0, 0.02, 1.0, 0.80);
    let opt_px_r1 = vec![
        10.0,     // spot <= 0
        10.0,     // tau <= 0
        15.0,     // below intrinsic (120 - 100 = 20)
        100.0,    // >= spot
        f64::NAN, // NaN input
        px_high,  // valid under default [1e-4, 5.0], out-of-bounds under [0.10, 0.50]
    ];
    let spot_r1 = vec![0.0, 100.0, 120.0, 100.0, 100.0, 100.0];
    let strike_r1 = vec![100.0, 100.0, 100.0, 100.0, 100.0, 100.0];
    let rf_r1 = vec![0.02, 0.02, 0.0, 0.02, 0.02, 0.02];
    let tau_r1 = vec![1.0, 0.0, 1.0, 1.0, 1.0, 1.0];

    let panel = make_panel(vec![
        ("opt_px", vec![opt_px_r0, opt_px_r1]),
        ("spot", vec![spot_r0, spot_r1]),
        ("strike", vec![strike_r0, strike_r1]),
        ("rf", vec![rf_r0, rf_r1]),
        ("tau", vec![tau_r0, tau_r1]),
    ]);

    // 5-arg default bounds [1e-4, 5.0].
    let expr_default = parse_checked_expression(
        "bs_implied_vol(1d:opt_px, 1d:spot, 1d:strike, 1d:rf, 1d:tau)",
        &reg,
    )
    .unwrap();
    let req = PreparedEvalRequest::new(
        FactorId::new(50_001),
        expr_default,
        vec![ExprInput::panel(panel.clone())],
        "CN".into(),
        None,
        None,
        &reg,
    )
    .unwrap();
    let out = engine.evaluate_batch(&req).unwrap();
    let vals = out.values();
    assert!(
        vals.iter().all(|v| !v.is_infinite()),
        "zero +-Inf guarantee"
    );

    for (j, &(_, _, _, _, true_vol)) in valid_specs.iter().enumerate() {
        assert!(
            (vals[j] - true_vol).abs() < 1e-8,
            "col {j}: solved={} true={true_vol}",
            vals[j]
        );
    }
    for j in 0..5 {
        assert!(
            vals[6 + j].is_nan(),
            "row 1 col {j} must be NaN, got {}",
            vals[6 + j]
        );
    }
    assert!((vals[11] - 0.80).abs() < 1e-8);

    // 7-arg explicit [min_vol=0.10, max_vol=0.50]: col 0..=2 stay valid, col 3/4/5 & row1 col5 -> NaN.
    let expr_bounded = parse_checked_expression(
        "bs_implied_vol(1d:opt_px, 1d:spot, 1d:strike, 1d:rf, 1d:tau, 0.10, 0.50)",
        &reg,
    )
    .unwrap();
    let req_b = PreparedEvalRequest::new(
        FactorId::new(50_002),
        expr_bounded,
        vec![ExprInput::panel(panel.clone())],
        "CN".into(),
        None,
        None,
        &reg,
    )
    .unwrap();
    let out_b = engine.evaluate_batch(&req_b).unwrap();
    let vals_b = out_b.values();
    assert!(vals_b.iter().all(|v| !v.is_infinite()));
    for j in 0..3 {
        assert!((vals_b[j] - valid_specs[j].4).abs() < 1e-8);
    }
    // true_vol 0.65, 0.04, 1.85, and row 1 col 5 (0.80) are outside [0.10, 0.50].
    assert!(vals_b[3].is_nan());
    assert!(vals_b[4].is_nan());
    assert!(vals_b[5].is_nan());
    assert!(vals_b[11].is_nan());

    // 6-arg explicit min_vol = 0.20, default max_vol = 5.0.
    let expr_min_only = parse_checked_expression(
        "bs_implied_vol(1d:opt_px, 1d:spot, 1d:strike, 1d:rf, 1d:tau, 0.20)",
        &reg,
    )
    .unwrap();
    let req_m = PreparedEvalRequest::new(
        FactorId::new(50_003),
        expr_min_only,
        vec![ExprInput::panel(panel)],
        "CN".into(),
        None,
        None,
        &reg,
    )
    .unwrap();
    let out_m = engine.evaluate_batch(&req_m).unwrap();
    let vals_m = out_m.values();
    assert!(vals_m.iter().all(|v| !v.is_infinite()));
    // true_vol 0.25, 0.35, 0.65, 1.85 and row1 col5 (0.80) stay accurate; 0.18 & 0.04 -> NaN.
    for j in [0, 1, 3, 5] {
        assert!((vals_m[j] - valid_specs[j].4).abs() < 1e-8);
    }
    assert!(vals_m[2].is_nan()); // 0.18 < 0.20
    assert!(vals_m[4].is_nan()); // 0.04 < 0.20
    assert!((vals_m[11] - 0.80).abs() < 1e-8);
}

#[test]
fn bond_ytm_annual_continuous_fractional_and_nan_hygiene() {
    let reg = OperatorRegistry::platform();
    let engine = EvalEngine::new(&reg);

    let dirty_px_frac = 100.0 * 1.05_f64.powf(0.5);
    // 6 columns:
    // 0: par bond at 5% coupon
    // 1: par bond at default 1% coupon (for 3-arg test)
    // 2: zero-coupon bond (P=95, T=3, R=110)
    // 3: fractional maturity T=2.5 dirty price at 5% annual YTM
    // 4: high-premium CB (negative YTM)
    // 5: invalid price <= 0
    let price_r0 = vec![100.0, 100.0, 95.0, dirty_px_frac, 140.0, 0.0];
    let remain_r0 = vec![3.0, 3.0, 3.0, 2.5, 3.0, 3.0];
    let redemp_r0 = vec![100.0, 100.0, 110.0, 100.0, 110.0, 110.0];
    let coupon_r0 = vec![5.0, 1.0, 0.0, 5.0, 1.0, 1.0];

    // Row 1: invalid edge cases (remain_years <= 0, redemption <= 0, avg_coupon < 0, NaN)
    let price_r1 = vec![100.0, 100.0, 100.0, f64::NAN, 100.0, 100.0];
    let remain_r1 = vec![0.0, 3.0, 3.0, 3.0, -1.0, 3.0];
    let redemp_r1 = vec![100.0, 0.0, 100.0, 100.0, 100.0, f64::NAN];
    let coupon_r1 = vec![1.0, 1.0, -0.5, 1.0, 1.0, 1.0];

    let panel = make_panel(vec![
        ("price", vec![price_r0, price_r1]),
        ("remain_years", vec![remain_r0, remain_r1]),
        ("redemption", vec![redemp_r0, redemp_r1]),
        ("avg_coupon", vec![coupon_r0, coupon_r1]),
    ]);

    // 3-arg default: avg_coupon = 1.0, continuous = false.
    let expr_3 =
        parse_checked_expression("bond_ytm(1d:price, 1d:remain_years, 1d:redemption)", &reg)
            .unwrap();
    let out_3 = engine
        .evaluate_batch(
            &PreparedEvalRequest::new(
                FactorId::new(51_001),
                expr_3,
                vec![ExprInput::panel(panel.clone())],
                "CN".into(),
                None,
                None,
                &reg,
            )
            .unwrap(),
        )
        .unwrap();
    assert!(out_3.values().iter().all(|v| !v.is_infinite()));
    // Col 0 & 1 have price=100, redemption=100, default avg_coupon=1.0 -> exact 0.01 annual YTM!
    assert!((out_3.values()[0] - 0.01).abs() < 1e-10);
    assert!((out_3.values()[1] - 0.01).abs() < 1e-10);
    assert!(out_3.values()[5].is_nan());

    // 4-arg standard annual compounding with explicit avg_coupon column.
    let expr_4 = parse_checked_expression(
        "bond_ytm(1d:price, 1d:remain_years, 1d:redemption, 1d:avg_coupon)",
        &reg,
    )
    .unwrap();
    let out_4 = engine
        .evaluate_batch(
            &PreparedEvalRequest::new(
                FactorId::new(51_002),
                expr_4,
                vec![ExprInput::panel(panel.clone())],
                "CN".into(),
                None,
                None,
                &reg,
            )
            .unwrap(),
        )
        .unwrap();
    let v4 = out_4.values();
    assert!(v4.iter().all(|v| !v.is_infinite()));
    assert!((v4[0] - 0.05).abs() < 1e-10, "par bond 5% got {}", v4[0]);
    assert!((v4[1] - 0.01).abs() < 1e-10, "par bond 1% got {}", v4[1]);
    let expected_zc_ann = (110.0_f64 / 95.0).powf(1.0 / 3.0) - 1.0;
    assert!((v4[2] - expected_zc_ann).abs() < 1e-12);
    assert!(
        (v4[3] - 0.05).abs() < 1e-10,
        "fractional maturity dirty-price got {}",
        v4[3]
    );
    assert!(
        v4[4].is_finite() && v4[4] < 0.0,
        "negative YTM got {}",
        v4[4]
    );
    assert!(v4[5].is_nan());
    for j in 0..6 {
        assert!(
            v4[6 + j].is_nan(),
            "row 1 col {j} must be NaN, got {}",
            v4[6 + j]
        );
    }

    // 5-arg continuous mode (continuous = 1).
    let expr_5 = parse_checked_expression(
        "bond_ytm(1d:price, 1d:remain_years, 1d:redemption, 1d:avg_coupon, 1)",
        &reg,
    )
    .unwrap();
    let out_5 = engine
        .evaluate_batch(
            &PreparedEvalRequest::new(
                FactorId::new(51_003),
                expr_5,
                vec![ExprInput::panel(panel.clone())],
                "CN".into(),
                None,
                None,
                &reg,
            )
            .unwrap(),
        )
        .unwrap();
    let v5 = out_5.values();
    assert!(v5.iter().all(|v| !v.is_infinite()));
    let expected_zc_cont = (110.0_f64 / 95.0).ln() / 3.0;
    assert!((v5[2] - expected_zc_cont).abs() < 1e-12);
    // Exact continuous <-> discrete annual relation: y_ann == exp(y_cont) - 1.
    for j in 0..5 {
        assert!(
            (v5[j].exp_m1() - v4[j]).abs() < 1e-10,
            "col {j}: exp_m1({}) != {}",
            v5[j],
            v4[j]
        );
    }

    // 5-arg explicit continuous = 0 matches 4-arg bit-for-bit.
    let expr_5_zero = parse_checked_expression(
        "bond_ytm(1d:price, 1d:remain_years, 1d:redemption, 1d:avg_coupon, 0)",
        &reg,
    )
    .unwrap();
    let out_5_zero = engine
        .evaluate_batch(
            &PreparedEvalRequest::new(
                FactorId::new(51_004),
                expr_5_zero,
                vec![ExprInput::panel(panel)],
                "CN".into(),
                None,
                None,
                &reg,
            )
            .unwrap(),
        )
        .unwrap();
    assert_eq!(
        v4.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        out_5_zero
            .values()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
}

#[test]
fn partitioned_evaluation_matches_batch_bit_exact() {
    let reg = OperatorRegistry::platform();
    let engine = EvalEngine::new(&reg);

    // 160 rows x 4 instruments forces multiple date blocks in ScalarPartition (default block = 128).
    let n_rows = 160usize;
    let n_instr = 4usize;
    let mut opt_px = Vec::with_capacity(n_rows);
    let mut spot = Vec::with_capacity(n_rows);
    let mut strike = Vec::with_capacity(n_rows);
    let mut rf = Vec::with_capacity(n_rows);
    let mut tau = Vec::with_capacity(n_rows);
    let mut cb_px = Vec::with_capacity(n_rows);
    let mut redemp = Vec::with_capacity(n_rows);
    let mut coupon = Vec::with_capacity(n_rows);

    for r in 0..n_rows {
        let mut r_opt = Vec::with_capacity(n_instr);
        let mut r_spot = Vec::with_capacity(n_instr);
        let mut r_strike = Vec::with_capacity(n_instr);
        let mut r_rf = Vec::with_capacity(n_instr);
        let mut r_tau = Vec::with_capacity(n_instr);
        let mut r_cb = Vec::with_capacity(n_instr);
        let mut r_red = Vec::with_capacity(n_instr);
        let mut r_cpn = Vec::with_capacity(n_instr);

        for c in 0..n_instr {
            let s = 90.0 + (r % 25) as f64 + (c as f64) * 5.0;
            let k = 100.0 + (c as f64) * 4.0;
            let r_rate = 0.02 + 0.002 * (c as f64);
            let t = 0.5 + 0.02 * ((r + c * 7) as f64);
            let vol = 0.15 + 0.05 * (c as f64) + 0.001 * ((r % 30) as f64);
            let (px, _) = bs_call_price_and_vega(s, k, r_rate, t, vol);

            if (r + c) % 19 == 0 {
                r_opt.push(f64::NAN);
                r_cb.push(0.0);
            } else {
                r_opt.push(px);
                r_cb.push(95.0 + ((r * 3 + c * 11) % 35) as f64);
            }
            r_spot.push(s);
            r_strike.push(k);
            r_rf.push(r_rate);
            r_tau.push(t);
            r_red.push(108.0 + (c as f64) * 2.0);
            r_cpn.push(0.5 * (c as f64));
        }

        opt_px.push(r_opt);
        spot.push(r_spot);
        strike.push(r_strike);
        rf.push(r_rf);
        tau.push(r_tau);
        cb_px.push(r_cb);
        redemp.push(r_red);
        coupon.push(r_cpn);
    }

    let panel = make_panel(vec![
        ("opt_px", opt_px),
        ("spot", spot),
        ("strike", strike),
        ("rf", rf),
        ("tau", tau),
        ("cb_px", cb_px),
        ("redemp", redemp),
        ("coupon", coupon),
    ]);

    for (fid, expr_src) in [
        (
            52_001,
            "bs_implied_vol(1d:opt_px, 1d:spot, 1d:strike, 1d:rf, 1d:tau)",
        ),
        (
            52_002,
            "bond_ytm(1d:cb_px, 1d:tau, 1d:redemp, 1d:coupon, 0)",
        ),
    ] {
        let checked = parse_checked_expression(expr_src, &reg).unwrap();
        let partition = ScalarPartition::new(&checked, &reg, 1, false)
            .expect("pricing operator supports scalar partition");
        let req = PreparedEvalRequest::new(
            FactorId::new(fid),
            checked,
            vec![ExprInput::panel(panel.clone())],
            "CN".into(),
            None,
            None,
            &reg,
        )
        .unwrap();
        let whole = engine.evaluate_batch(&req).unwrap();
        let sliced = engine.evaluate_partitioned(&req, &partition).unwrap();
        assert_eq!(
            whole
                .values()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            sliced
                .values()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "partition parity failed for {expr_src}"
        );
        assert_eq!(whole.missing(), sliced.missing());
    }
}

#[test]
fn large_parallel_pricing_paths_match_scalar_oracle_via_public_dsl() {
    // 80 x 64 = 5,120 cells >= PAR_THRESHOLD (4,096); exercises the public DSL
    // parallel dispatch for both `bs_implied_vol` and `bond_ytm`.
    // (Strided `.t()` view parity is covered inside `kernels::pricing::tests`.)
    let rows = 80;
    let cols = 64;
    let mut opt_px = vec![vec![0.0; cols]; rows];
    let mut spot = vec![vec![0.0; cols]; rows];
    let mut strike = vec![vec![0.0; cols]; rows];
    let mut rf = vec![vec![0.0; cols]; rows];
    let mut tau = vec![vec![0.0; cols]; rows];
    let mut true_vols = vec![vec![0.0; cols]; rows];

    let mut bond_px = vec![vec![0.0; cols]; rows];
    let mut redemp = vec![vec![0.0; cols]; rows];
    let mut coupon = vec![vec![0.0; cols]; rows];
    let mut cont_flag = vec![vec![0.0; cols]; rows];

    for r in 0..rows {
        for c in 0..cols {
            let s = 100.0 + (c as f64) * 0.5;
            let k = 105.0;
            let r_rate = 0.025;
            let t = 1.0 + (r as f64) * 0.05;
            let vol = 0.15 + ((r + c) % 40) as f64 * 0.01;
            let (px, _) = bs_call_price_and_vega(s, k, r_rate, t, vol);
            opt_px[r][c] = px;
            spot[r][c] = s;
            strike[r][c] = k;
            rf[r][c] = r_rate;
            tau[r][c] = t;
            true_vols[r][c] = vol;

            bond_px[r][c] = 100.0;
            redemp[r][c] = 100.0;
            coupon[r][c] = 3.0 + (c % 5) as f64;
            cont_flag[r][c] = if r == 0 && c == 0 { f64::NAN } else { 0.0 };
        }
    }

    let panel = make_panel(vec![
        ("opt_px", opt_px),
        ("spot", spot),
        ("strike", strike),
        ("rf", rf),
        ("tau", tau),
        ("bond_px", bond_px),
        ("redemp", redemp),
        ("coupon", coupon.clone()),
        ("cont_flag", cont_flag),
    ]);
    let reg = OperatorRegistry::platform();
    let engine = EvalEngine::new(&reg);

    // Parallel contiguous path for bs_implied_vol through public DSL
    let iv_expr = parse_checked_expression(
        "bs_implied_vol(1d:opt_px, 1d:spot, 1d:strike, 1d:rf, 1d:tau)",
        &reg,
    )
    .unwrap();
    let iv_req = PreparedEvalRequest::new(
        FactorId::new(50_090),
        iv_expr,
        vec![ExprInput::panel(panel.clone())],
        "CN".into(),
        None,
        None,
        &reg,
    )
    .unwrap();
    let iv_out = engine.evaluate_batch(&iv_req).unwrap();
    let iv_vals = iv_out.values();
    for r in 0..rows {
        for c in 0..cols {
            let got = iv_vals[r * cols + c];
            assert!((got - true_vols[r][c]).abs() < 1e-8);
        }
    }

    // Parallel contiguous path for bond_ytm (including NaN continuous flag hygiene at (0, 0))
    let ytm_expr = parse_checked_expression(
        "bond_ytm(1d:bond_px, 1d:tau, 1d:redemp, 1d:coupon, 1d:cont_flag)",
        &reg,
    )
    .unwrap();
    let ytm_req = PreparedEvalRequest::new(
        FactorId::new(50_091),
        ytm_expr,
        vec![ExprInput::panel(panel)],
        "CN".into(),
        None,
        None,
        &reg,
    )
    .unwrap();
    let ytm_out = engine.evaluate_batch(&ytm_req).unwrap();
    let ytm_vals = ytm_out.values();
    assert!(ytm_vals[0].is_nan(), "NaN continuous flag must yield NaN");
    for r in 0..rows {
        for c in 0..cols {
            if r == 0 && c == 0 {
                continue;
            }
            let got = ytm_vals[r * cols + c];
            // Note: tau is integer when r % 20 == 0, where par bond YTM == coupon / 100 exactly.
            if r % 20 == 0 {
                let expected = coupon[r][c] / 100.0;
                assert!(
                    (got - expected).abs() < 1e-10,
                    "r={r} c={c} got={got} expected={expected}",
                );
            } else {
                assert!(got.is_finite());
            }
        }
    }
}
