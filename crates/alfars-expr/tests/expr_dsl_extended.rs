use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Instant;

use alfars_contracts::domain_ids::expr::FactorId;
use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::{DataVersion, InstrumentId, SchemaVersion, SourceId, StorageHandle};
use alfars_core::time::{CalendarDay, CalendarFacts, CalendarKind, CalendarVersion};
use alfars_core::time::{Date, Frequency, Timestamp, TradingDate};
use alfars_data::{
    AssetClass, BoundCalendar, CaliberDecl, DatasetDescriptor, DatasetRegistry, DisclosureDecl,
    FieldName, Panel, PanelCore, PanelInputLineage, PanelPriceBasis, PanelVersion, PitRule,
};
use alfars_expr::eval::{Participation, ScalarPartition};
use alfars_expr::{
    EvalEngine, ExprInput, FactorError, OperatorRegistry, PreparedEvalRequest,
    parse_checked_expression, parse_checked_program,
};
use alfars_finmath::norm_cdf;

fn civil_td(year: i32, month: u8, day: u8) -> TradingDate {
    let d = Date::from_civil(year, month, day).expect("valid civil date");
    TradingDate::from_days(d.days() as u64)
}

fn make_panel_with_dates(dates: Vec<TradingDate>, mut fields: Vec<(&str, Vec<Vec<f64>>)>) -> Panel {
    assert!(!fields.is_empty());
    fields.sort_by_key(|(name, _)| *name);
    let row_count = dates.len();
    assert!(row_count > 0);
    let instrument_count = fields[0].1[0].len();
    assert!(instrument_count > 0);
    assert!(fields.iter().all(|(_, rows)| {
        rows.len() == row_count && rows.iter().all(|r| r.len() == instrument_count)
    }));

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
            name: format!("af070-077a-fixture-{}", offset + 1),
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
                fingerprint: format!("af070-077a-ver-{}", offset + 1),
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
        "af070-077a-calendar".to_string(),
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

fn make_panel(fields: Vec<(&str, Vec<Vec<f64>>)>) -> Panel {
    let row_count = fields[0].1.len();
    let dates = (0..row_count)
        .map(|day| TradingDate::from_days(19_723 + day as u64))
        .collect::<Vec<_>>();
    make_panel_with_dates(dates, fields)
}

fn eval_expr(src: &str, panel: &Panel, participation: Option<Participation>) -> Vec<f64> {
    let reg = OperatorRegistry::platform();
    let checked = parse_checked_program(src, &reg).expect("parse program");
    let engine = EvalEngine::new(&reg);
    let req = PreparedEvalRequest::new(
        FactorId::new(97_001),
        checked,
        vec![ExprInput::panel(panel.clone())],
        "CN".to_string(),
        None,
        participation,
        &reg,
    )
    .expect("prepare request");
    engine
        .evaluate_batch(&req)
        .expect("eval batch")
        .values()
        .to_vec()
}

fn assert_close(actual: f64, expected: f64, tol: f64, ctx: &str) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= tol,
        "{ctx}: actual={actual:?}, expected={expected:?}, tol={tol}"
    );
}

fn assert_bit_exact_slice(left: &[f64], right: &[f64], ctx: &str) {
    assert_eq!(left.len(), right.len(), "{ctx}: length mismatch");
    for (idx, (&a, &b)) in left.iter().zip(right.iter()).enumerate() {
        if a.is_nan() && b.is_nan() {
            continue;
        }
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{ctx}: mismatch at index {idx}: left={a:?}, right={b:?}"
        );
    }
}

#[test]
fn registry_preserves_legacy_prefix_and_appends_p2_operators() {
    let reg = OperatorRegistry::platform();
    let listed = reg.list();
    assert_eq!(listed[81].0, "normal_cdf");
    assert_eq!(listed[82].0, "fma");
    let p1_last = listed
        .iter()
        .position(|id| id.0 == "cs_topk_corr_csad")
        .expect("cs_topk_corr_csad present");
    let appended: Vec<&str> = listed[(p1_last + 1)..]
        .iter()
        .map(|id| id.0.as_str())
        .collect();
    let expected_p2 = [
        "cashflow_irr",
        "tf_binomial_cb",
        "bs_call",
        "bs_put",
        "bs_delta",
        "bs_gamma",
        "bs_vega",
        "bs_theta",
        "black76_iv",
        "bachelier_iv",
        "merton_dd",
        "t_cdf",
        "norm_inv",
        "ts_arma_resi",
        "ts_hill",
        "ts_gpd_gamma",
        "ts_es",
        "ts_mdd",
        "ts_mdd_dur",
        "crowd_contrast",
        "volume_clock_vpin",
        "ekop_pin_mle",
        "resample_calendar",
    ];
    assert!(appended.len() >= expected_p2.len());
    assert_eq!(&appended[..expected_p2.len()], &expected_p2);
}

#[test]
fn af070_bond_ytm_inclusive_and_variadic_cashflow_irr() {
    let reg = OperatorRegistry::platform();
    // Invalid arities for cashflow_irr (even or < 3) must be rejected.
    for bad in [
        "cashflow_irr(1d:p)",
        "cashflow_irr(1d:p, 100.0)",
        "cashflow_irr(1d:p, 1.35, 1.0, 103.0)",
    ] {
        let err = parse_checked_expression(bad, &reg).unwrap_err();
        assert!(
            matches!(err, FactorError::ContractViolation { .. }),
            "expected ContractViolation for {bad}, got {err:?}"
        );
    }

    // 2 instruments:
    // col 0: AF-070 Case 1 (2y coupon-inclusive put price 103.0, cpn=1.35, P=96.0 -> 0.042872)
    // col 1: invalid price (0.0) -> NaN
    let panel = make_panel(vec![
        ("price", vec![vec![96.0, 0.0]]),
        ("remain_years", vec![vec![2.0, 2.0]]),
        ("redemption", vec![vec![103.0, 103.0]]),
        ("avg_coupon", vec![vec![1.35, 1.35]]),
        ("cf1", vec![vec![1.35, 100.0]]),
        ("t1", vec![vec![1.0, 1.0]]),
        ("cf2", vec![vec![103.0, 5.0]]),
        ("t2", vec![vec![2.0, f64::NAN]]), // half-finite on col 1 -> NaN
        ("cf_pad", vec![vec![f64::NAN, f64::NAN]]),
        ("t_pad", vec![vec![f64::NAN, f64::NAN]]),
    ]);

    // 5-arg legacy (redemption_inclusive = false): double-counts final coupon (+67.66 bps higher)
    let y_excl = eval_expr(
        "bond_ytm(1d:price, 1d:remain_years, 1d:redemption, 1d:avg_coupon, 0)",
        &panel,
        None,
    );
    // 6-arg coupon-inclusive (redemption_inclusive = 1)
    let y_incl = eval_expr(
        "bond_ytm(1d:price, 1d:remain_years, 1d:redemption, 1d:avg_coupon, 0, 1)",
        &panel,
        None,
    );
    // 6-arg explicit false matches 5-arg bit-for-bit
    let y_excl_explicit = eval_expr(
        "bond_ytm(1d:price, 1d:remain_years, 1d:redemption, 1d:avg_coupon, 0, 0)",
        &panel,
        None,
    );
    assert_bit_exact_slice(&y_excl, &y_excl_explicit, "bond_ytm 5-arg vs 6-arg=0");
    assert_close(y_incl[0], 0.042872, 1e-5, "AF-070 bond_ytm inclusive");
    assert_close(
        (y_excl[0] - y_incl[0]) * 1e4,
        67.66,
        0.15,
        "AF-070 +67.66 bps double-count fix",
    );
    assert!(y_incl[1].is_nan());

    // cashflow_irr with trailing NaN-padded pair matches bond_ytm inclusive identically
    let irr_put = eval_expr(
        "cashflow_irr(1d:price, 1d:cf1, 1d:t1, 1d:cf2, 1d:t2, 1d:cf_pad, 1d:t_pad)",
        &panel,
        None,
    );
    assert_close(irr_put[0], y_incl[0], 1e-11, "cashflow_irr vs bond_ytm");
    assert!(irr_put[1].is_nan());

    // AF-070 Case 2: 6y stepped CB [0.3, 0.5, 1.0, 1.5, 2.0, 110.0] at P=98 -> 0.027955
    let panel_cb = make_panel(vec![("p", vec![vec![98.0, 1e12]])]);
    let irr_step6 = eval_expr(
        "cashflow_irr(1d:p, 0.3, 1.0, 0.5, 2.0, 1.0, 3.0, 1.5, 4.0, 2.0, 5.0, 110.0, 6.0)",
        &panel_cb,
        None,
    );
    assert_close(irr_step6[0], 0.027955, 1e-5, "AF-070 6y stepped CB IRR");
    // Unbracketed extreme price 1e12 > PV(-0.95) -> NaN
    assert!(irr_step6[1].is_nan());

    // Non-monotonic cashflow times -> NaN
    let irr_non_mono = eval_expr("cashflow_irr(1d:p, 2.0, 2.0, 102.0, 1.0)", &panel_cb, None);
    assert!(irr_non_mono[0].is_nan());
}

#[test]
fn af071_tf_binomial_bs_greeks_black76_bachelier_and_merton() {
    let panel = make_panel(vec![
        ("spot", vec![vec![12.0, 12.0]]),
        ("k", vec![vec![10.0, 10.0]]),
        ("tau", vec![vec![3.0, 0.0]]),
        ("vol", vec![vec![0.35, 0.35]]),
        ("rf", vec![vec![0.025, 0.025]]),
        ("cs", vec![vec![0.02, 0.02]]),
        ("opt_px", vec![vec![2.5, 1.5]]),
        ("fwd", vec![vec![12.0, -2.0]]),
        ("k_fwd", vec![vec![10.0, -3.0]]),
        ("eq", vec![vec![100.0, 0.0]]),
        ("debt", vec![vec![60.0, 60.0]]),
    ]);

    // TF binomial CB full 16-arg AF-071 oracle: 125.998000
    let tf_full = eval_expr(
        "tf_binomial_cb(1d:spot, 1d:k, 100.0, 110.0, 3.0, 1d:rf, 1d:vol, 1d:cs, 50, 130.0, 0.0, 103.0, 1.0, 103.0, 0.015, 1)",
        &panel,
        None,
    );
    assert_close(tf_full[0], 125.998000, 1e-4, "AF-071 tf_binomial_cb oracle");

    // 8-arg default (n_steps=50, call/put disabled) vs explicit NaN/0 disabled call/put
    let tf_min = eval_expr(
        "tf_binomial_cb(1d:spot, 1d:k, 100.0, 110.0, 3.0, 1d:rf, 1d:vol, 1d:cs)",
        &panel,
        None,
    );
    let tf_disabled = eval_expr(
        "tf_binomial_cb(1d:spot, 1d:k, 100.0, 110.0, 3.0, 1d:rf, 1d:vol, 1d:cs, 50, 0.0, 0.0, NaN, 0.0, 0.0, 0.0, 0)",
        &panel,
        None,
    );
    assert_bit_exact_slice(&tf_min, &tf_disabled, "tf_binomial_cb disabled call/put");
    assert!(tf_min[0] > 120.0);

    // Analytical BS call, put, delta, gamma, vega, theta
    let bs_c = eval_expr(
        "bs_call(1d:spot, 1d:k, 1d:tau, 1d:vol, 1d:rf)",
        &panel,
        None,
    );
    let bs_p = eval_expr(
        "bs_put(1d:spot, 1d:k, 1d:tau, 1d:vol, 1d:rf, 0.0)",
        &panel,
        None,
    );
    let delta = eval_expr(
        "bs_delta(1d:spot, 1d:k, 1d:tau, 1d:vol, 1d:rf)",
        &panel,
        None,
    );
    let gamma = eval_expr(
        "bs_gamma(1d:spot, 1d:k, 1d:tau, 1d:vol, 1d:rf)",
        &panel,
        None,
    );
    let vega = eval_expr(
        "bs_vega(1d:spot, 1d:k, 1d:tau, 1d:vol, 1d:rf)",
        &panel,
        None,
    );
    let theta = eval_expr(
        "bs_theta(1d:spot, 1d:k, 1d:tau, 1d:vol, 1d:rf)",
        &panel,
        None,
    );

    assert_close(bs_c[0], 4.111977, 1e-5, "AF-071 bs_call");
    assert_close(delta[0], 0.766564, 1e-5, "AF-071 bs_delta");
    // Put-call parity: C - P == S - K * exp(-rf * T)
    assert_close(
        bs_c[0] - bs_p[0],
        12.0 - 10.0 * (-0.025 * 3.0_f64).exp(),
        1e-12,
        "BS put-call parity",
    );
    assert!(gamma[0] > 0.0 && vega[0] > 0.0 && theta[0] < 0.0);
    // At expiry tau == 0: call returns intrinsic max(S - K, 0), Greeks return NaN
    assert_close(bs_c[1], 2.0, 1e-12, "bs_call at expiry");
    assert!(delta[1].is_nan() && gamma[1].is_nan() && vega[1].is_nan() && theta[1].is_nan());

    // Black-76 IV (call on positive forward; negative forward on col 1 -> NaN)
    let b76 = eval_expr(
        "black76_iv(1d:opt_px, 1d:fwd, 1d:k_fwd, 1.0, 1d:rf, 1, 1e-4, 5.0)",
        &panel,
        None,
    );
    assert!(b76[0].is_finite() && b76[0] > 0.1 && b76[0] < 1.0);
    assert!(b76[1].is_nan());

    // Bachelier IV (supports both positive and negative forward/strike!)
    let bach = eval_expr(
        "bachelier_iv(1d:opt_px, 1d:fwd, 1d:k_fwd, 1.0, 1d:rf, 1)",
        &panel,
        None,
    );
    assert!(bach[0].is_finite() && bach[0] > 0.0);
    assert!(
        bach[1].is_finite() && bach[1] > 0.0,
        "bachelier_iv must support negative forward/strike, got {:?}",
        bach[1]
    );

    // Merton DD (default horizon=1.0; invalid equity=0 -> NaN)
    let dd = eval_expr("merton_dd(1d:eq, 1d:debt, 1d:vol, 1d:rf)", &panel, None);
    let dd_2y = eval_expr(
        "merton_dd(1d:eq, 1d:debt, 1d:vol, 1d:rf, 2.0)",
        &panel,
        None,
    );
    assert!(dd[0].is_finite() && dd[0] > 3.0 && dd[0] < 6.0);
    assert!(dd_2y[0].is_finite() && dd_2y[0] < dd[0]);
    assert!(dd[1].is_nan());
}

#[test]
fn af072_distributions_arma_evt_es_and_mdd() {
    let reg = OperatorRegistry::platform();
    // Invalid parameter domain checks
    for bad in [
        "ts_arma_resi(1d:x, 20, 0, 0)",
        "ts_hill(1d:x, 20, 0.0)",
        "ts_hill(1d:x, 20, 1.0)",
        "ts_gpd_gamma(1d:x, 20, 1.2)",
        "ts_es(1d:x, 20, 0.0)",
        "ts_es(1d:x, 20, 1.0)",
    ] {
        assert!(
            matches!(
                parse_checked_expression(bad, &reg),
                Err(FactorError::ContractViolation { .. })
            ),
            "expected ContractViolation for {bad}"
        );
    }

    // 1. t_cdf & norm_inv
    let dist_panel = make_panel(vec![
        ("x", vec![vec![-1.0, 0.0, 1.0, 3.0]]),
        ("df", vec![vec![1.0, 2.0, 2.0, 0.0]]),
        ("p", vec![vec![0.05, 0.5, 0.95, 1.0]]),
    ]);
    let tc = eval_expr("t_cdf(1d:x, 1d:df)", &dist_panel, None);
    assert_close(tc[0], 0.25, 1e-12, "t_cdf(-1, 1) Cauchy");
    assert_close(tc[1], 0.5, 1e-12, "t_cdf(0, 2)");
    assert_close(
        tc[2],
        0.5 + 1.0 / (2.0 * 3.0_f64.sqrt()),
        1e-12,
        "t_cdf(1, 2)",
    );
    assert!(tc[3].is_nan());

    let ni = eval_expr("norm_inv(1d:p)", &dist_panel, None);
    assert_close(norm_cdf(ni[0]), 0.05, 1e-13, "norm_inv(0.05)");
    assert_close(ni[1], 0.0, 1e-13, "norm_inv(0.5)");
    assert_close(norm_cdf(ni[2]), 0.95, 1e-13, "norm_inv(0.95)");
    assert!(ni[3].is_nan());

    // 2. ts_arma_resi: deterministic AR(1), ARMA(1, 1), and constant 1e5 + 0.1 -> NaN
    let n = 80usize;
    let mut eps = Vec::with_capacity(n);
    let mut state: u64 = 0x5EED_CAFE_1234_5678;
    for _ in 0..n {
        // Deterministic LCG -> Box-Muller-free bounded pseudo-innovation in [-1, 1]
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u1 = ((state >> 11) as f64) / ((1u64 << 53) as f64);
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u2 = ((state >> 11) as f64) / ((1u64 << 53) as f64);
        eps.push((u1 + u2 - 1.0) * 0.5);
    }

    let mut ar1 = vec![0.0_f64; n];
    let mut arma11 = vec![0.0_f64; n];
    ar1[0] = eps[0];
    arma11[0] = eps[0];
    for t in 1..n {
        ar1[t] = 0.02 + 0.65 * ar1[t - 1] + eps[t];
        arma11[t] = 0.01 + 0.55 * arma11[t - 1] + eps[t] + 0.35 * eps[t - 1];
    }

    let rows_arma: Vec<Vec<f64>> = (0..n).map(|t| vec![ar1[t], arma11[t], 1e5 + 0.1]).collect();
    let arma_panel = make_panel(vec![("x", rows_arma)]);

    let res_ar1 = eval_expr("ts_arma_resi(1d:x, 30, 1, 0)", &arma_panel, None);
    let res_arma11 = eval_expr("ts_arma_resi(1d:x, 50, 1, 1)", &arma_panel, None);

    // Warmup bars must be NaN; post-warmup AR(1) and ARMA(1,1) must be finite and close to true eps_t
    assert!(res_ar1[0].is_nan());
    assert!(res_ar1[28 * 3].is_nan());
    let last_ar = res_ar1[(n - 1) * 3];
    assert!(
        last_ar.is_finite() && (last_ar - eps[n - 1]).abs() < 0.25,
        "AR(1) residual {last_ar} vs true eps {}",
        eps[n - 1]
    );
    let last_arma = res_arma11[(n - 1) * 3 + 1];
    assert!(
        last_arma.is_finite() && (last_arma - eps[n - 1]).abs() < 0.35,
        "ARMA(1,1) residual {last_arma} vs true eps {}",
        eps[n - 1]
    );
    // Constant series 1e5 + 0.1 MUST emit NaN for both AR(p) and ARMA(p,q)!
    for t in 0..n {
        assert!(
            res_ar1[t * 3 + 2].is_nan(),
            "AR(1) constant series must be NaN at t={t}"
        );
        assert!(
            res_arma11[t * 3 + 2].is_nan(),
            "ARMA(1,1) constant series must be NaN at t={t}"
        );
    }

    // 3. ts_hill, ts_gpd_gamma, ts_es, ts_mdd, ts_mdd_dur
    // Exact synthetic window of length 10:
    // col 0: heavy-tailed positive values [1, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 12.0, 30.0]
    // col 1: contains a non-positive value (-1.0) -> ts_mdd NaN, ts_hill NaN when u <= 0
    // col 2: drawdown test path [100, 90, 80, 95, 100, 85, 82, 81, 105, 105]
    let c0 = [1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 12.0, 30.0];
    let c1 = [-1.0, -0.5, 0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
    let c2 = [
        100.0, 90.0, 80.0, 95.0, 100.0, 85.0, 82.0, 81.0, 105.0, 105.0,
    ];
    let tail_rows: Vec<Vec<f64>> = (0..10).map(|t| vec![c0[t], c1[t], c2[t]]).collect();
    let tail_panel = make_panel(vec![("x", tail_rows)]);

    let hill = eval_expr("ts_hill(1d:x, 10, 0.3)", &tail_panel, None);
    // At t=9, nw=10, tail_frac=0.3 -> k=3, top-3 = [30, 12, 6], u = x_(3) = 4.0
    let expected_hill =
        ((30.0_f64 / 4.0).ln() + (12.0_f64 / 4.0).ln() + (6.0_f64 / 4.0).ln()) / 3.0;
    assert_close(hill[9 * 3], expected_hill, 1e-12, "ts_hill exact oracle");

    let gpd = eval_expr("ts_gpd_gamma(1d:x, 10, 0.4)", &tail_panel, None);
    // At t=9, nw=10, tail_frac=0.4 -> k=4, u = x_(4) = 3.0, exceedances = [27, 9, 3, 1]
    // mean = 10.0, sample_var = ((17)^2 + (-1)^2 + (-7)^2 + (-9)^2) / 3 = 420 / 3 = 140.0
    // xi = 0.5 * (1 - 100 / 140) = 1/7 ≈ 0.142857142857
    assert_close(gpd[9 * 3], 1.0 / 7.0, 1e-12, "ts_gpd_gamma exact oracle");

    let es = eval_expr("ts_es(1d:x, 10, 0.2)", &tail_panel, None);
    // k = floor(0.2 * 10) = 2 smallest in c0: [1.0, 1.2] -> mean 1.1
    assert_close(es[9 * 3], 1.1, 1e-12, "ts_es exact oracle");

    let mdd = eval_expr("ts_mdd(1d:x, 10)", &tail_panel, None);
    assert_close(mdd[9 * 3], 0.0, 1e-12, "ts_mdd monotone increasing == 0");
    assert!(mdd[9 * 3 + 1].is_nan(), "ts_mdd with <= 0 must be NaN");
    // c2 peaks at 100, troughs at 80 => 1 - 80/100 = 0.20
    assert_close(mdd[9 * 3 + 2], 0.20, 1e-12, "ts_mdd c2 == 0.20");

    let mdd_dur = eval_expr("ts_mdd_dur(1d:x, 10)", &tail_panel, None);
    assert_close(mdd_dur[9 * 3], 0.0, 1e-12, "ts_mdd_dur monotone == 0");
    // c2 underwater runs: [90, 80, 95] (len 3), recovers at 100, then [85, 82, 81] (len 3), recovers at 105
    assert_close(mdd_dur[9 * 3 + 2], 3.0, 1e-12, "ts_mdd_dur c2 == 3.0");
}

#[test]
fn af073a_crowd_contrast_volume_clock_vpin_and_ekop_pin() {
    // 1. crowd_contrast (with and without n_buckets + Participation universe mask)
    // 6 instruments on 1 date; instrument 6 is outside active universe!
    let cc_panel = make_panel(vec![
        ("val", vec![vec![10.0, 20.0, 30.0, 40.0, 50.0, 9999.0]]),
        ("grp", vec![vec![1.0, 1.0, 2.0, 2.0, 2.0, 1.0]]),
        ("score", vec![vec![1.0, 2.0, 3.0, 4.0, 5.0, 100.0]]),
    ]);
    let mut row_members = BTreeSet::new();
    for id in 1..=5 {
        row_members.insert(InstrumentId::new(id));
    }
    let part = Participation {
        members: vec![row_members],
        min_count: 1,
        fingerprint: "af073a-mask".to_string(),
    };

    // Without n_buckets: exact match to group_demean inside active universe
    let cc_exact = eval_expr(
        "crowd_contrast(1d:val, 1d:grp)",
        &cc_panel,
        Some(part.clone()),
    );
    // grp 1 active: [10, 20] -> mean 15 -> [-5, +5]
    // grp 2 active: [30, 40, 50] -> mean 40 -> [-10, 0, +10]
    // inst 6 non-member -> NaN (and 9999 did NOT pollute grp 1!)
    assert_close(cc_exact[0], -5.0, 1e-12, "crowd_contrast grp1[0]");
    assert_close(cc_exact[1], 5.0, 1e-12, "crowd_contrast grp1[1]");
    assert_close(cc_exact[2], -10.0, 1e-12, "crowd_contrast grp2[0]");
    assert_close(cc_exact[3], 0.0, 1e-12, "crowd_contrast grp2[1]");
    assert_close(cc_exact[4], 10.0, 1e-12, "crowd_contrast grp2[2]");
    assert!(cc_exact[5].is_nan(), "non-member must be masked NaN");

    // With n_buckets = 2: must match group_demean(1d:val, cs_qbucket(1d:score, 2)) bit-for-bit!
    let cc_disc = eval_expr(
        "crowd_contrast(1d:val, 1d:score, 2)",
        &cc_panel,
        Some(part.clone()),
    );
    let ref_disc = eval_expr(
        "group_demean(1d:val, cs_qbucket(1d:score, 2))",
        &cc_panel,
        Some(part),
    );
    assert_bit_exact_slice(
        &cc_disc,
        &ref_disc,
        "crowd_contrast vs group_demean(cs_qbucket)",
    );

    // 2. volume_clock_vpin: 1e9 volume spike completes in O(1) and emits valid [0, 1] VPIN
    let n_bars = 40usize;
    let mut px_rows = Vec::with_capacity(n_bars);
    let mut vol_rows = Vec::with_capacity(n_bars);
    for t in 0..n_bars {
        let p = 100.0 + (t as f64) * 0.5 + if t % 3 == 0 { -0.2 } else { 0.3 };
        let v = if t == 25 { 1.0e9 } else { 100.0 };
        px_rows.push(vec![p]);
        vol_rows.push(vec![v]);
    }
    let vpin_panel = make_panel(vec![("close", px_rows), ("volume", vol_rows)]);
    let t0 = Instant::now();
    let vpin = eval_expr(
        "volume_clock_vpin(1d:close, 1d:volume, 10, 10, 5)",
        &vpin_panel,
        None,
    );
    let elapsed = t0.elapsed();
    assert!(
        elapsed.as_millis() < 500,
        "1e9 volume spike must complete in O(1) bounded time, took {:?}",
        elapsed
    );
    for (t, &val) in vpin.iter().enumerate() {
        if val.is_finite() {
            assert!((0.0..=1.0).contains(&val), "vpin[{t}]={val} outside [0, 1]");
        }
    }
    assert!(vpin[25].is_finite(), "vpin at 1e9 spike bar must be finite");
    assert!(vpin[n_bars - 1].is_finite());

    // 3. ekop_pin_mle: informed order flow vs balanced flow + scale invariance
    let n_pin = 35usize;
    let mut b_rows = Vec::with_capacity(n_pin);
    let mut s_rows = Vec::with_capacity(n_pin);
    for t in 0..n_pin {
        // col 0: strong informed arrival (~50% news days with +120 informed trades)
        let (b0, s0) = match t % 4 {
            0 => (170.0, 50.0),
            1 => (50.0, 170.0),
            _ => (50.0, 50.0),
        };
        // col 1: exact 1e4x scaled version of col 0 (must produce nearly identical PIN!)
        let (b1, s1) = (b0 * 1e4, s0 * 1e4);
        // col 2: purely balanced uninformed flow (low PIN)
        let (b2, s2) = (50.0, 50.0);
        // col 3: all zeros (degenerate -> NaN)
        b_rows.push(vec![b0, b1, b2, 0.0]);
        s_rows.push(vec![s0, s1, s2, 0.0]);
    }
    let pin_panel = make_panel(vec![("buy", b_rows), ("sell", s_rows)]);
    let pin = eval_expr(
        "ekop_pin_mle(1d:buy, 1d:sell, 20, 20, 60, 0)",
        &pin_panel,
        None,
    );
    let pin_sym = eval_expr(
        "ekop_pin_mle(1d:buy, 1d:sell, 20, 20, 60, 1)",
        &pin_panel,
        None,
    );

    let last_base = (n_pin - 1) * 4;
    let p_inf = pin[last_base];
    let p_scaled = pin[last_base + 1];
    let p_bal = pin[last_base + 2];
    let p_zero = pin[last_base + 3];
    assert!(
        p_inf.is_finite() && p_inf > 0.2 && p_inf < 0.6,
        "p_inf={p_inf}"
    );
    assert_close(p_inf, p_scaled, 1e-4, "ekop_pin_mle scale invariance");
    assert!(
        p_bal.is_finite() && p_bal > 0.0 && p_bal < 0.05,
        "p_bal={p_bal}"
    );
    assert!(p_zero.is_nan(), "all-zero counts must return NaN");
    assert!(pin_sym[last_base].is_finite() && pin_sym[last_base] > 0.2);
}

#[test]
fn af077a_resample_calendar_oracles_and_event_agg_disposition() {
    let reg = OperatorRegistry::platform();

    // Invalid freq, agg, or negative lag_periods must fail checked construction.
    for bad in [
        r#"resample_calendar(1d:close, "1D", "last")"#,
        r#"resample_calendar(1d:close, "1M", "median")"#,
        r#"resample_calendar(1d:close, "1M", "last", -1)"#,
    ] {
        assert!(
            matches!(
                parse_checked_expression(bad, &reg),
                Err(FactorError::ContractViolation { .. })
            ),
            "expected ContractViolation for {bad}"
        );
    }

    // event_agg must remain DeclaredOnly with explicit DataSpec EventAggJoin guidance.
    let ev = parse_checked_expression("event_agg(1d:close, 1, 2, 3)", &reg)
        .expect("event_agg remains language-valid");
    assert_eq!(
        ev.require_executable(&reg),
        Err(FactorError::ContractViolation {
            detail: "operator 'event_agg' is declared-only: use DataSpec EventAggJoin for PIT event aggregations".to_string(),
        })
    );

    // Exact AF-077 monthly oracle:
    // Jan 2024: [10.0, 10.5, 10.7] -> NaN during Jan
    // Feb 2024: [11.0, 11.2]       -> 10.7 during Feb (lag=0), NaN (lag=1)
    // Mar 2024: [12.0]             -> 11.2 during Mar (lag=0), 10.7 (lag=1)
    // Apr 2024: [13.0]             -> Q1 finalized in Apr for "1Q"!
    let dates = vec![
        civil_td(2024, 1, 5),
        civil_td(2024, 1, 15),
        civil_td(2024, 1, 31),
        civil_td(2024, 2, 1),
        civil_td(2024, 2, 20),
        civil_td(2024, 3, 4),
        civil_td(2024, 4, 2),
    ];
    let vals = vec![
        vec![10.0],
        vec![10.5],
        vec![10.7],
        vec![11.0],
        vec![11.2],
        vec![12.0],
        vec![13.0],
    ];
    let panel = make_panel_with_dates(dates, vec![("close", vals)]);

    let m_last = eval_expr(r#"resample_calendar(1d:close, "1M", "last")"#, &panel, None);
    assert!(m_last[0].is_nan() && m_last[1].is_nan() && m_last[2].is_nan());
    assert_close(m_last[3], 10.7, 1e-12, "Feb row 0 emits Jan last=10.7");
    assert_close(m_last[4], 10.7, 1e-12, "Feb row 1 emits Jan last=10.7");
    assert_close(m_last[5], 11.2, 1e-12, "Mar row 0 emits Feb last=11.2");
    assert_close(m_last[6], 12.0, 1e-12, "Apr row 0 emits Mar last=12.0");

    let m_lag1 = eval_expr(
        r#"resample_calendar(1d:close, "1M", "last", 1)"#,
        &panel,
        None,
    );
    assert!(m_lag1[0..5].iter().all(|v| v.is_nan()));
    assert_close(m_lag1[5], 10.7, 1e-12, "Mar with lag=1 emits Jan last=10.7");
    assert_close(m_lag1[6], 11.2, 1e-12, "Apr with lag=1 emits Feb last=11.2");

    // Verify all 8 aggregations on Jan [10.0, 10.5, 10.7] observed in Feb (row 3)
    let jan_mean: f64 = (10.0 + 10.5 + 10.7) / 3.0;
    let jan_std =
        (((10.0 - jan_mean).powi(2) + (10.5 - jan_mean).powi(2) + (10.7 - jan_mean).powi(2)) / 2.0)
            .sqrt();
    for (agg, expected) in [
        ("last", 10.7),
        ("first", 10.0),
        ("sum", 31.2),
        ("mean", jan_mean),
        ("std", jan_std),
        ("max", 10.7),
        ("min", 10.0),
        ("prod", 10.0 * 10.5 * 10.7),
    ] {
        let expr = format!(r#"resample_calendar(1d:close, "1M", "{agg}")"#);
        let out = eval_expr(&expr, &panel, None);
        assert!(out[0].is_nan() && out[2].is_nan());
        assert_close(out[3], expected, 1e-12, &format!("1M agg={agg}"));
    }

    // Quarterly "1Q": Q1 = [10.0, 10.5, 10.7, 11.0, 11.2, 12.0], first emitted on Apr 2 (row 6)
    let q_last = eval_expr(r#"resample_calendar(1d:close, "1Q", "last")"#, &panel, None);
    assert!(q_last[0..6].iter().all(|v| v.is_nan()));
    assert_close(q_last[6], 12.0, 1e-12, "1Q last in Q2 == Q1 last 12.0");

    // Weekly "1W": 2024-01-05 (W01) -> 2024-01-15 (W03) emits W01=10.0; 2024-01-31 (W05) emits W03=10.5
    let w_last = eval_expr(r#"resample_calendar(1d:close, "1W", "last")"#, &panel, None);
    assert!(w_last[0].is_nan());
    assert_close(w_last[1], 10.0, 1e-12, "1W W03 emits W01 last=10.0");
    assert_close(w_last[2], 10.5, 1e-12, "1W W05 emits W03 last=10.5");
}

#[test]
fn bit_exact_prefix_truncation_invariance_and_scalar_partition_parity() {
    // 150 rows (> ScalarPartition default date_block=128) genuinely exercises
    // multi-block partitioned slicing with lookback overlap.
    let n = 150usize;
    let n_instr = 3usize;
    let dates: Vec<TradingDate> = (0..n)
        .map(|d| TradingDate::from_days(19_723 + d as u64))
        .collect();

    let mut close_rows = Vec::with_capacity(n);
    let mut vol_rows = Vec::with_capacity(n);
    let mut buy_rows = Vec::with_capacity(n);
    let mut sell_rows = Vec::with_capacity(n);
    let mut grp_rows = Vec::with_capacity(n);

    let mut state: u64 = 0x1234_5678_9ABC_DEF0;
    let mut next_u = || -> f64 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64) / ((1u64 << 53) as f64)
    };

    let mut prev = [10.0_f64, 20.0, 50.0];
    for t in 0..n {
        let mut cr = Vec::with_capacity(n_instr);
        let mut vr = Vec::with_capacity(n_instr);
        let mut br = Vec::with_capacity(n_instr);
        let mut sr = Vec::with_capacity(n_instr);
        let mut gr = Vec::with_capacity(n_instr);
        for (i, prev_px) in prev.iter_mut().enumerate().take(n_instr) {
            let shock = (next_u() - 0.48) * 1.2;
            *prev_px = (*prev_px * (1.0 + 0.02 * shock)).max(1.0);
            cr.push(*prev_px);
            vr.push(if t == 30 && i == 1 {
                1.0e9
            } else {
                50.0 + 200.0 * next_u()
            });
            br.push(30.0 + 120.0 * next_u());
            sr.push(30.0 + 120.0 * next_u());
            gr.push((i % 2 + 1) as f64);
        }
        close_rows.push(cr);
        vol_rows.push(vr);
        buy_rows.push(br);
        sell_rows.push(sr);
        grp_rows.push(gr);
    }

    let full_panel = make_panel_with_dates(
        dates.clone(),
        vec![
            ("close", close_rows.clone()),
            ("volume", vol_rows.clone()),
            ("buy", buy_rows.clone()),
            ("sell", sell_rows.clone()),
            ("grp", grp_rows.clone()),
        ],
    );
    let cutoff = 42usize;
    let trunc_panel = make_panel_with_dates(
        dates[..cutoff].to_vec(),
        vec![
            ("close", close_rows[..cutoff].to_vec()),
            ("volume", vol_rows[..cutoff].to_vec()),
            ("buy", buy_rows[..cutoff].to_vec()),
            ("sell", sell_rows[..cutoff].to_vec()),
            ("grp", grp_rows[..cutoff].to_vec()),
        ],
    );

    let expressions = [
        "bond_ytm(1d:close, 2.0, 103.0, 1.35, 0, 1)",
        "cashflow_irr(1d:close, 1.35, 1.0, 103.0, 2.0)",
        "tf_binomial_cb(1d:close, 10.0, 100.0, 110.0, 3.0, 0.025, 0.35, 0.02)",
        "bs_call(1d:close, 10.0, 1.0, 0.3, 0.02)",
        "bs_put(1d:close, 10.0, 1.0, 0.3, 0.02)",
        "bs_delta(1d:close, 10.0, 1.0, 0.3, 0.02)",
        "bs_gamma(1d:close, 10.0, 1.0, 0.3, 0.02)",
        "bs_vega(1d:close, 10.0, 1.0, 0.3, 0.02)",
        "bs_theta(1d:close, 10.0, 1.0, 0.3, 0.02)",
        "black76_iv(2.5, 1d:close, 10.0, 1.0, 0.02, 1)",
        "bachelier_iv(2.5, 1d:close, 10.0, 1.0, 0.02, 1)",
        "merton_dd(1d:close, 5.0, 0.35, 0.02)",
        "t_cdf(returns(1d:close), 5.0)",
        "norm_inv(0.25)",
        "ts_arma_resi(1d:close, 15, 1, 0)",
        "ts_arma_resi(1d:close, 30, 1, 1)",
        "ts_hill(1d:close, 15, 0.3)",
        "ts_gpd_gamma(1d:close, 15, 0.4)",
        "ts_es(returns(1d:close), 15, 0.2)",
        "ts_mdd(1d:close, 15)",
        "ts_mdd_dur(1d:close, 15)",
        "crowd_contrast(1d:close, 1d:grp)",
        "crowd_contrast(1d:close, 1d:volume, 2)",
        "volume_clock_vpin(1d:close, 1d:volume, 8, 8, 4)",
        "ekop_pin_mle(1d:buy, 1d:sell, 12, 12, 40, 0)",
        r#"resample_calendar(1d:close, "1M", "last")"#,
        r#"resample_calendar(1d:close, "1W", "mean", 1)"#,
    ];

    let reg = OperatorRegistry::platform();
    let engine = EvalEngine::new(&reg);

    for src in expressions {
        // 1. Bit-exact prefix truncation invariance (tol = 0.0)
        let full_vals = eval_expr(src, &full_panel, None);
        let trunc_vals = eval_expr(src, &trunc_panel, None);
        assert_bit_exact_slice(
            &full_vals[..(cutoff * n_instr)],
            &trunc_vals,
            &format!("prefix truncation invariance for {src}"),
        );

        // 2. ScalarPartition parity
        let checked = parse_checked_program(src, &reg).expect("parse program");
        let partition = ScalarPartition::new(&checked, &reg, 1, false)
            .unwrap_or_else(|e| panic!("ScalarPartition::new failed for {src}: {e:?}"));
        let req = PreparedEvalRequest::new(
            FactorId::new(97_002),
            checked,
            vec![ExprInput::panel(full_panel.clone())],
            "CN".to_string(),
            None,
            None,
            &reg,
        )
        .expect("prepare request");
        let part_vals = engine
            .evaluate_partitioned(&req, &partition)
            .unwrap_or_else(|e| panic!("evaluate_partitioned failed for {src}: {e:?}"))
            .values()
            .to_vec();
        assert_bit_exact_slice(
            &full_vals,
            &part_vals,
            &format!("ScalarPartition parity for {src}"),
        );
    }
}
