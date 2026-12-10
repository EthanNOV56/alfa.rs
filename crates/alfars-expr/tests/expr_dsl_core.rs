use std::collections::BTreeSet;
use std::sync::Arc;

use alfars_contracts::domain_ids::expr::FactorId;
use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::{DataVersion, InstrumentId, SchemaVersion, SourceId, StorageHandle};
use alfars_core::time::{CalendarDay, CalendarFacts, CalendarKind, CalendarVersion};
use alfars_core::time::{Date, Frequency, Timestamp, TradingDate};
use alfars_data::storage::sources::stable_category_hash_i64;
use alfars_data::{
    AssetClass, BoundCalendar, CaliberDecl, DatasetDescriptor, DatasetRegistry, DisclosureDecl,
    FieldName, Panel, PanelCore, PanelInputLineage, PanelPriceBasis, PanelVersion, PitRule,
};
use alfars_expr::eval::{Participation, ScalarPartition};
use alfars_expr::{
    EvalEngine, ExprInput, FactorError, OperatorRegistry, PreparedEvalRequest,
    parse_checked_expression, parse_checked_program,
};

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
            name: format!("af065-069-fixture-{}", offset + 1),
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
                fingerprint: format!("af065-069-ver-{}", offset + 1),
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
        "af065-069-calendar".to_string(),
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
    let dates = (1..=row_count)
        .map(|day| TradingDate::from_days(19_000 + day as u64))
        .collect::<Vec<_>>();
    make_panel_with_dates(dates, fields)
}

fn eval_expr(
    src: &str,
    panel: &Panel,
    participation: Option<Participation>,
    calendar_days: Option<Arc<[i32]>>,
) -> Vec<f64> {
    let reg = OperatorRegistry::platform();
    let checked = parse_checked_program(src, &reg).expect("parse program");
    let engine = EvalEngine::new(&reg);
    let req = PreparedEvalRequest::new(
        FactorId::new(90_001),
        checked,
        vec![ExprInput::panel(panel.clone())],
        "CN".to_string(),
        None,
        participation,
        &reg,
    )
    .expect("prepare request")
    .with_calendar_days(calendar_days);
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

#[test]
fn af065_group_aggregations_cs_std_and_cs_wmean_with_universe_mask() {
    let g1 = stable_category_hash_i64("G1") as f64;
    let g2 = stable_category_hash_i64("G2") as f64;
    let g3 = stable_category_hash_i64("G3") as f64;

    // Row 0: AF-065 exact fixture (A1=10, A2=20, A3=100 masked out, B1=50)
    // Row 1: edge cases — null grp, all-NaN group G3, ties in G1
    let panel = make_panel(vec![
        (
            "close",
            vec![
                vec![10.0, 20.0, 100.0, 50.0, 999.0, f64::NAN],
                vec![5.0, 5.0, 10.0, f64::NAN, 77.0, 88.0],
            ],
        ),
        (
            "vol",
            vec![
                vec![100.0, 300.0, 500.0, 200.0, 100.0, 100.0],
                vec![0.0, -10.0, f64::NAN, 10.0, 10.0, 10.0],
            ],
        ),
        (
            "ind",
            vec![
                vec![g1, g1, g1, g2, f64::NAN, g3],
                vec![g1, g1, g1, g3, f64::NAN, f64::NAN],
            ],
        ),
    ]);

    // Participation: row 0 excludes col 2 (A3=100) and col 4/5 are active (col 4 has NaN ind, col 5 has G3 with NaN close)
    let mut m0 = BTreeSet::new();
    for id in [1u64, 2, 4, 5, 6] {
        m0.insert(InstrumentId::new(id));
    }
    let mut m1 = BTreeSet::new();
    for id in [1u64, 2, 3, 4, 5, 6] {
        m1.insert(InstrumentId::new(id));
    }
    let part = Some(Participation {
        members: vec![m0, m1],
        min_count: 0,
        fingerprint: "af065-u-sub".to_string(),
    });

    // group_mean
    let gmean = eval_expr("group_mean(close, ind)", &panel, part.clone(), None);
    assert_close(gmean[0], 15.0, 1e-12, "gmean[0]");
    assert_close(gmean[1], 15.0, 1e-12, "gmean[1]");
    assert!(gmean[2].is_nan(), "masked out-of-universe must be NaN");
    assert_close(gmean[3], 50.0, 1e-12, "gmean[3]");
    assert!(gmean[4].is_nan(), "null grp must be NaN");
    assert!(gmean[5].is_nan(), "all-NaN group must be NaN");
    // Row 1: two null-grp rows (cols 4, 5) MUST NOT be grouped into a synthetic null bucket!
    assert!(gmean[6 + 4].is_nan() && gmean[6 + 5].is_nan());

    // group_sum: MUST return NaN (never 0.0) when group has zero finite active observations
    let gsum = eval_expr("group_sum(close, ind)", &panel, part.clone(), None);
    assert_close(gsum[0], 30.0, 1e-12, "gsum[0]");
    assert_close(gsum[3], 50.0, 1e-12, "gsum[3]");
    assert!(gsum[2].is_nan());
    assert!(gsum[5].is_nan(), "empty group_sum must be NaN, never 0.0");
    assert!(gsum[6 + 3].is_nan(), "all-NaN G3 group_sum must be NaN");

    // group_std (ddof=1 default and ddof=0)
    let gstd1 = eval_expr("group_std(close, ind)", &panel, part.clone(), None);
    assert_close(gstd1[0], 50.0_f64.sqrt(), 1e-12, "gstd1[0]");
    assert!(gstd1[3].is_nan(), "singleton group_std ddof=1 must be NaN");
    let gstd0 = eval_expr("group_std(close, ind, 0)", &panel, part.clone(), None);
    assert_close(gstd0[0], 5.0, 1e-12, "gstd0[0]");
    assert_close(gstd0[3], 0.0, 1e-12, "singleton group_std ddof=0 is 0.0");

    // group_count: 0.0 for active non-null grp with 0 finite x, NaN for masked/null-grp
    let gcnt = eval_expr("group_count(close, ind)", &panel, part.clone(), None);
    assert_close(gcnt[0], 2.0, 1e-12, "gcnt[0]");
    assert!(gcnt[2].is_nan(), "masked row must be NaN");
    assert_close(gcnt[3], 1.0, 1e-12, "gcnt[3]");
    assert!(gcnt[4].is_nan(), "null grp must be NaN");
    assert_close(gcnt[5], 0.0, 1e-12, "active non-null grp with 0 finite x");

    // group_rank & group_rank_desc (including ties on row 1: [5, 5, 10])
    let grk = eval_expr("group_rank(close, ind)", &panel, part.clone(), None);
    let grkd = eval_expr("group_rank_desc(close, ind)", &panel, part.clone(), None);
    assert_close(grk[0], 1.0, 1e-12, "grk[0]");
    assert_close(grk[1], 2.0, 1e-12, "grk[1]");
    assert!(grk[2].is_nan());
    assert_close(grkd[0], 2.0, 1e-12, "grkd[0]");
    assert_close(grkd[1], 1.0, 1e-12, "grkd[1]");
    assert_close(grk[6], 1.5, 1e-12, "tie avg rank asc");
    assert_close(grk[7], 1.5, 1e-12, "tie avg rank asc");
    assert_close(grk[8], 3.0, 1e-12, "max rank asc");
    assert_close(grkd[6], 2.5, 1e-12, "tie avg rank desc");
    assert_close(grkd[8], 1.0, 1e-12, "max rank desc");

    // group_demean & group_neutralize
    let gdem = eval_expr("group_demean(close, ind)", &panel, part.clone(), None);
    let gneu = eval_expr("group_neutralize(close, ind)", &panel, part.clone(), None);
    assert_close(gdem[0], -5.0, 1e-12, "gdem[0]");
    assert_close(gdem[1], 5.0, 1e-12, "gdem[1]");
    assert_close(gdem[3], 0.0, 1e-12, "gdem[3]");
    assert!(gdem[2].is_nan() && gdem[4].is_nan() && gdem[5].is_nan());
    assert_eq!(gdem[0].to_bits(), gneu[0].to_bits());
    assert_eq!(gdem[1].to_bits(), gneu[1].to_bits());

    // group_pct backward-compat ([0, 1], singleton 0.5)
    let gpct = eval_expr("group_pct(close, ind)", &panel, part.clone(), None);
    assert_close(gpct[0], 0.0, 1e-12, "gpct[0]");
    assert_close(gpct[1], 1.0, 1e-12, "gpct[1]");
    assert!(gpct[2].is_nan());
    assert_close(gpct[3], 0.5, 1e-12, "gpct singleton 0.5");

    // cs_std & cs_wmean on pure AF-065 4-asset panel
    let p4 = make_panel(vec![
        ("close", vec![vec![10.0, 20.0, 100.0, 50.0]]),
        ("vol", vec![vec![100.0, 300.0, 500.0, 200.0]]),
        ("bad_w", vec![vec![0.0, -5.0, 100.0, f64::NAN]]),
    ]);
    let mut u4 = BTreeSet::new();
    for id in [1u64, 2, 4] {
        u4.insert(InstrumentId::new(id));
    }
    let part4 = Some(Participation {
        members: vec![u4],
        min_count: 0,
        fingerprint: "af065-4".to_string(),
    });
    let cstd = eval_expr("cs_std(close)", &p4, part4.clone(), None);
    // std([10, 20, 50], ddof=1): mean=80/3, m2 = (50/3)^2 + (20/3)^2 + (70/3)^2 = 7800/9, var = 3900/9 = 1300/3
    let expected_cstd = (1300.0_f64 / 3.0).sqrt();
    assert_close(cstd[0], expected_cstd, 1e-12, "cs_std[0]");
    assert!(cstd[2].is_nan(), "masked cs_std must be NaN");

    let cwmean = eval_expr("cs_wmean(close, vol)", &p4, part4.clone(), None);
    let expected_wm = (10.0 * 100.0 + 20.0 * 300.0 + 50.0 * 200.0) / 600.0;
    assert_close(cwmean[0], expected_wm, 1e-12, "cs_wmean[0]");
    assert!(cwmean[2].is_nan());

    // All non-positive / NaN weights in universe -> NaN
    let cwmean_bad = eval_expr("cs_wmean(close, bad_w)", &p4, part4, None);
    assert!(cwmean_bad.iter().all(|v| v.is_nan()));
}

#[test]
fn af066_ts_core_ops_min_samples_parity_and_nan_comparisons() {
    let dates = [
        Date::from_civil(2022, 1, 4).unwrap(),
        Date::from_civil(2022, 1, 5).unwrap(),
        Date::from_civil(2022, 1, 6).unwrap(),
        Date::from_civil(2022, 1, 7).unwrap(),
        Date::from_civil(2022, 1, 10).unwrap(),
        Date::from_civil(2022, 1, 11).unwrap(),
    ];
    let td: Vec<TradingDate> = dates
        .iter()
        .map(|d| TradingDate::from_days(d.days() as u64))
        .collect();
    let d_start = vec![
        vec![dates[0].days() as f64],
        vec![dates[0].days() as f64],
        vec![f64::NAN],
        vec![dates[3].days() as f64],
        vec![dates[4].days() as f64],
        vec![dates[5].days() as f64],
    ];
    let d_end = vec![
        vec![dates[0].days() as f64],
        vec![dates[4].days() as f64],
        vec![dates[2].days() as f64],
        vec![dates[4].days() as f64],
        vec![dates[0].days() as f64],
        vec![dates[5].days() as f64],
    ];
    let panel = make_panel_with_dates(
        td,
        vec![
            (
                "close",
                vec![
                    vec![10.0],
                    vec![11.0],
                    vec![12.0],
                    vec![13.0],
                    vec![14.0],
                    vec![15.0],
                ],
            ),
            (
                "close_nan",
                vec![
                    vec![10.0],
                    vec![11.0],
                    vec![f64::NAN],
                    vec![13.0],
                    vec![14.0],
                    vec![15.0],
                ],
            ),
            (
                "cond",
                vec![
                    vec![1.0],
                    vec![1.0],
                    vec![0.0],
                    vec![1.0],
                    vec![1.0],
                    vec![1.0],
                ],
            ),
            (
                "vol",
                vec![
                    vec![100.0],
                    vec![120.0],
                    vec![110.0],
                    vec![150.0],
                    vec![140.0],
                    vec![180.0],
                ],
            ),
            ("c_big", vec![vec![100_000.1]; 6]),
            ("d_start", d_start),
            ("d_end", d_end),
        ],
    );

    // 1. ts_mad partial-window min_samples fix + backward-compatible 2-arity
    let mad_min = eval_expr("ts_mad(close_nan, 4, 2)", &panel, None, None);
    assert!(mad_min[0].is_nan());
    assert_close(mad_min[1], 0.5, 1e-12, "ts_mad partial[1]");
    assert_close(mad_min[5], 2.0 / 3.0, 1e-12, "ts_mad AF-066 oracle[5]");
    let mad_legacy = eval_expr("ts_mad(close_nan, 4)", &panel, None, None);
    assert!(mad_legacy.iter().all(|v| v.is_nan()));

    // 2. ts_var, ts_zscore (including scale-relative floor on large constant), ts_rankcorr
    let tvar = eval_expr("ts_var(close, 3)", &panel, None, None);
    assert!(tvar[0].is_nan());
    assert_close(tvar[1], 0.5, 1e-12, "ts_var[1]");
    assert_close(tvar[2], 1.0, 1e-12, "ts_var[2]");

    let tz = eval_expr("ts_zscore(close, 3)", &panel, None, None);
    assert_close(tz[2], 1.0, 1e-12, "ts_zscore[2]");
    let tz_const = eval_expr("ts_zscore(c_big, 4)", &panel, None, None);
    assert!(
        tz_const.iter().all(|v| v.is_nan()),
        "large constant ts_zscore must be NaN"
    );

    let rc = eval_expr("ts_rankcorr(close, vol, 4, 3)", &panel, None, None);
    assert!(rc[0].is_nan() && rc[1].is_nan());
    assert!(rc[5] >= -1.0 && rc[5] <= 1.0 && rc[5].is_finite());
    let rc_const = eval_expr("ts_rankcorr(close, c_big, 4, 3)", &panel, None, None);
    assert!(rc_const.iter().all(|v| v.is_nan()));

    // 3. ts_streak
    let stk = eval_expr("ts_streak(cond)", &panel, None, None);
    assert_eq!(stk, vec![1.0, 2.0, 0.0, 1.0, 2.0, 3.0]);

    // 4. ts_cond_{mean,sum,std,count,max,min}
    let cmean = eval_expr("ts_cond_mean(close, cond, 3)", &panel, None, None);
    assert_close(cmean[2], 10.5, 1e-12, "cond_mean[2]");
    assert_close(cmean[5], 14.0, 1e-12, "cond_mean[5]");
    let ccnt = eval_expr("ts_cond_count(close, cond, 3)", &panel, None, None);
    assert_eq!(ccnt[2], 2.0);
    assert_eq!(ccnt[5], 3.0);
    let csum = eval_expr("ts_cond_sum(close, cond, 3)", &panel, None, None);
    assert_close(csum[5], 42.0, 1e-12, "cond_sum[5]");
    let cstd = eval_expr("ts_cond_std(close, cond, 3)", &panel, None, None);
    assert_close(cstd[5], 1.0, 1e-12, "cond_std[5]");
    let cmax = eval_expr("ts_cond_max(close, cond, 3)", &panel, None, None);
    let cmin = eval_expr("ts_cond_min(close, cond, 3)", &panel, None, None);
    assert_close(cmax[5], 15.0, 1e-12, "cond_max[5]");
    assert_close(cmin[5], 13.0, 1e-12, "cond_min[5]");

    // 5. ts_topk_mean (largest=1 default and largest=0)
    let topk = eval_expr("ts_topk_mean(close, 3, 2)", &panel, None, None);
    assert_close(topk[5], 14.5, 1e-12, "ts_topk_mean AF-066 oracle");
    let botk = eval_expr("ts_topk_mean(close, 3, 2, 0)", &panel, None, None);
    assert_close(botk[5], 13.5, 1e-12, "ts_topk_mean bottom-2");
    assert!(matches!(
        parse_checked_expression("ts_topk_mean(close, 3, 4)", &OperatorRegistry::platform()),
        Err(FactorError::ContractViolation { .. })
    ));

    // 6. cumulative & expanding ops
    let cprod = eval_expr("cumprod(close_nan)", &panel, None, None);
    assert_close(cprod[0], 10.0, 1e-12, "cumprod[0]");
    assert_close(cprod[1], 110.0, 1e-12, "cumprod[1]");
    assert!(cprod[2].is_nan());
    assert_close(cprod[3], 1430.0, 1e-12, "cumprod[3]");
    let cmax_r = eval_expr("cummax(close_nan)", &panel, None, None);
    assert_close(cmax_r[3], 13.0, 1e-12, "cummax[3]");
    let cmin_r = eval_expr("cummin(close_nan)", &panel, None, None);
    assert_close(cmin_r[3], 10.0, 1e-12, "cummin[3]");
    let emean = eval_expr("ts_expanding_mean(close_nan, 2)", &panel, None, None);
    assert!(emean[0].is_nan());
    assert_close(emean[1], 10.5, 1e-12, "expanding_mean[1]");
    assert_close(emean[2], 10.5, 1e-12, "expanding_mean interior NaN[2]");
    let estd = eval_expr("ts_expanding_std(close_nan, 2)", &panel, None, None);
    assert!(estd[0].is_nan());
    assert_close(estd[1], 0.5_f64.sqrt(), 1e-12, "expanding_std[1]");

    // 7. ts_slope, ts_regresi, ts_rsquare (2-arity & bivariate 3/4-arity), returns(x, k)
    let slp = eval_expr("ts_slope(close_nan, 4, 2)", &panel, None, None);
    assert_close(slp[5], 1.0, 1e-12, "ts_slope with min_samples");
    let reg = eval_expr("ts_regresi(close, vol, 4, 2)", &panel, None, None);
    assert!(reg[0].is_nan() && reg[1].is_finite());
    let reg_c = eval_expr("ts_regresi(close, c_big, 4, 2)", &panel, None, None);
    assert!(reg_c.iter().all(|v| v.is_nan()));
    let r2_uni = eval_expr("ts_rsquare(close, 4)", &panel, None, None);
    assert_close(r2_uni[5], 1.0, 1e-12, "ts_rsquare 2-arity compat");
    let r2_bi = eval_expr("ts_rsquare(close, vol, 4, 3)", &panel, None, None);
    assert!(r2_bi[5] >= 0.0 && r2_bi[5] <= 1.0 && r2_bi[5].is_finite());
    let r2_const = eval_expr("ts_rsquare(c_big, vol, 4, 3)", &panel, None, None);
    assert!(r2_const.iter().all(|v| v.is_nan()));
    let ret2 = eval_expr("returns(close, 2)", &panel, None, None);
    assert!(ret2[0].is_nan() && ret2[1].is_nan());
    assert_close(ret2[2], 12.0 / 10.0 - 1.0, 1e-12, "returns(close, 2)[2]");

    // 8. clip / clamp & signed_power
    let cl = eval_expr("clip(close_nan, 11.0, 14.0)", &panel, None, None);
    assert_close(cl[0], 11.0, 1e-12, "clip low");
    assert!(cl[2].is_nan(), "clip preserves NaN");
    assert_close(cl[5], 14.0, 1e-12, "clip high");
    let cl_bad = eval_expr("clamp(close, 14.0, 11.0)", &panel, None, None);
    assert!(cl_bad.iter().all(|v| v.is_nan()), "lo > hi -> NaN");

    let sp = eval_expr("signed_power(close - 12.0, 0.5)", &panel, None, None);
    assert_close(sp[0], -(2.0_f64.sqrt()), 1e-12, "signed_power negative");
    assert_close(sp[2], 0.0, 1e-12, "signed_power 0^0.5 == 0");
    assert_close(sp[5], 3.0_f64.sqrt(), 1e-12, "signed_power positive");
    let sp0 = eval_expr("signed_power(close - 12.0, 0.0)", &panel, None, None);
    assert!(sp0[2].is_nan(), "0^0 must be NaN");

    // 9. cal_trading_days_between (default panel dates + injected calendar)
    let cal_def = eval_expr(
        "cal_trading_days_between(d_start, d_end)",
        &panel,
        None,
        None,
    );
    assert_close(cal_def[0], 0.0, 1e-12, "same date -> 0");
    assert_close(cal_def[1], 4.0, 1e-12, "Jan 4 to Jan 10 = 4 sessions");
    assert!(cal_def[2].is_nan(), "NaN start -> NaN");
    assert_close(cal_def[3], 1.0, 1e-12, "Fri Jan 7 to Mon Jan 10 = 1");
    assert_close(cal_def[4], -4.0, 1e-12, "antisymmetry");
    let injected: Arc<[i32]> = Arc::from(vec![
        dates[0].days() as i32,
        dates[2].days() as i32,
        dates[4].days() as i32,
    ]);
    let cal_inj = eval_expr(
        "cal_trading_days_between(d_start, d_end)",
        &panel,
        None,
        Some(injected),
    );
    assert_close(cal_inj[1], 2.0, 1e-12, "injected calendar count");

    // 10. Frozen v2 `ne` preserved + `ne_safe` + 3-valued comparisons
    let ne_v2 = eval_expr("ne(close_nan, 10.0)", &panel, None, None);
    assert_eq!(ne_v2[2], 1.0, "frozen v2 ne(NaN, 10.0) == 1.0 preserved");
    let ne_s = eval_expr("ne_safe(close_nan, 10.0)", &panel, None, None);
    assert_eq!(ne_s[0], 0.0);
    assert_eq!(ne_s[1], 1.0);
    assert_eq!(ne_s[2], 0.0, "ne_safe(NaN, 10.0) == 0.0");
    for op in ["eq3", "ne3", "gt3", "ge3", "lt3", "le3"] {
        let res = eval_expr(&format!("{op}(close_nan, 10.0)"), &panel, None, None);
        assert!(res[2].is_nan(), "{op}(NaN, 10.0) must be NaN");
        assert!(res[0] == 0.0 || res[0] == 1.0);
    }
}

#[test]
fn af067_dynamic_alpha_ema_and_ewm_moments_wls() {
    let panel = make_panel(vec![
        (
            "close",
            vec![
                vec![10.0],
                vec![11.0],
                vec![12.0],
                vec![13.0],
                vec![14.0],
                vec![15.0],
            ],
        ),
        (
            "alpha_col",
            vec![
                vec![0.1],
                vec![0.2],
                vec![1.3],
                vec![0.15],
                vec![0.25],
                vec![0.1],
            ],
        ),
        (
            "x",
            vec![
                vec![1.0],
                vec![2.0],
                vec![3.0],
                vec![4.0],
                vec![5.0],
                vec![6.0],
            ],
        ),
        (
            "y_lin",
            vec![
                vec![4.0],
                vec![6.5],
                vec![9.0],
                vec![11.5],
                vec![14.0],
                vec![16.5],
            ],
        ),
        ("c_big", vec![vec![100_000.1]; 6]),
    ]);

    // Legacy ts_ema_var 100% backward compatible
    let legacy = eval_expr("ts_ema_var(close, 0.2)", &panel, None, None);
    let expected_legacy = [10.0, 10.2, 10.56, 11.048, 11.6384, 12.31072];
    for (i, &exp) in expected_legacy.iter().enumerate() {
        assert_close(legacy[i], exp, 1e-12, "ts_ema_var legacy");
    }

    // ts_ema_dynamic with clamp=1 (default): alpha=1.3 clamps to 1.0 -> state resets to 12.0
    let dyn_c = eval_expr("ts_ema_dynamic(close, alpha_col)", &panel, None, None);
    assert_close(dyn_c[0], 10.0, 1e-12, "dyn[0]");
    assert_close(dyn_c[1], 10.2, 1e-12, "dyn[1]");
    assert_close(dyn_c[2], 12.0, 1e-12, "dyn[2] clamped 1.3->1.0");
    assert_close(dyn_c[3], 0.15 * 13.0 + 0.85 * 12.0, 1e-12, "dyn[3]");

    // ts_ema_dynamic with clamp=0: alpha=1.3 skipped -> NaN at idx 2, state carries 10.2 to idx 3
    let dyn_nc = eval_expr("ts_ema_dynamic(close, alpha_col, 0, 1)", &panel, None, None);
    assert!(dyn_nc[2].is_nan(), "clamp=0 must skip alpha=1.3");
    assert_close(dyn_nc[3], 0.15 * 13.0 + 0.85 * 10.2, 1e-12, "dyn_nc[3]");

    // ts_ewm_var / ts_ewm_std / ts_ewm_cov exact pandas adjust=False parity
    let ev = eval_expr("ts_ewm_var(close, 3.0, 2, 0)", &panel, None, None);
    let es = eval_expr("ts_ewm_std(close, 3.0, 2, 0)", &panel, None, None);
    assert!(ev[0].is_nan() && es[0].is_nan());
    // At t=1 (two points 10, 11): unbiased EWM variance equals exact sample variance 0.5!
    assert_close(ev[1], 0.5, 1e-12, "ewm_var[1] == 0.5");
    assert_close(es[1], 0.5_f64.sqrt(), 1e-12, "ewm_std[1]");
    assert!(ev[1..].iter().all(|&v| v.is_finite() && v >= 0.0));

    let ecov = eval_expr("ts_ewm_cov(y_lin, x, 3.0, 2, 0)", &panel, None, None);
    let evx = eval_expr("ts_ewm_var(x, 3.0, 2, 0)", &panel, None, None);
    for t in 1..6 {
        assert_close(ecov[t] / evx[t], 2.5, 1e-12, "ewm_cov / ewm_var == 2.5");
    }

    // ts_ewm_beta / ts_ewm_alpha / ts_ewm_resid on exact y = 1.5 + 2.5 * x
    let ebeta = eval_expr("ts_ewm_beta(y_lin, x, 3.0, 3)", &panel, None, None);
    let ealpha = eval_expr("ts_ewm_alpha(y_lin, x, 3.0, 3)", &panel, None, None);
    let eresid = eval_expr("ts_ewm_resid(y_lin, x, 3.0, 3)", &panel, None, None);
    assert!(ebeta[0].is_nan() && ebeta[1].is_nan());
    for t in 2..6 {
        assert_close(ebeta[t], 2.5, 1e-12, "ewm_beta");
        assert_close(ealpha[t], 1.5, 1e-12, "ewm_alpha");
        assert_close(eresid[t], 0.0, 1e-12, "ewm_resid");
    }
    let ebeta_const = eval_expr("ts_ewm_beta(y_lin, c_big, 3.0, 3)", &panel, None, None);
    assert!(ebeta_const.iter().all(|v| v.is_nan()));
}

#[test]
fn af068_rolling_multi_ols_wls_and_rescaled_poly_ols() {
    let n = 30usize;
    let mut y = Vec::with_capacity(n);
    let mut x1 = Vec::with_capacity(n);
    let mut x2 = Vec::with_capacity(n);
    let mut x1_dup = Vec::with_capacity(n);
    let mut y_poly = Vec::with_capacity(n);
    let mut y_const = Vec::with_capacity(n);
    let mut wgt = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f64;
        let v1 = (t * 0.3).sin();
        let v2 = (t * 0.7).cos();
        x1.push(vec![v1]);
        x2.push(vec![v2]);
        x1_dup.push(vec![2.0 * v1]);
        y.push(vec![1.5 + 2.0 * v1 - 0.5 * v2]);
        y_poly.push(vec![3.0 + 0.4 * t + 0.02 * t * t]);
        y_const.push(vec![100_000.1]);
        wgt.push(vec![1.0 + (i % 4) as f64]);
    }
    let panel = make_panel(vec![
        ("y", y),
        ("x1", x1),
        ("x2", x2),
        ("x1_dup", x1_dup),
        ("y_poly", y_poly),
        ("y_const", y_const),
        ("wgt", wgt),
    ]);

    // Bracketed & unbracketed multi-OLS betas, resid, rsquare
    let b0 = eval_expr("ts_multi_ols_beta(y, [x1, x2], 10, 0)", &panel, None, None);
    let b1 = eval_expr("ts_multi_ols_beta(y, [x1, x2], 10, 1)", &panel, None, None);
    let b2 = eval_expr("ts_multi_ols_beta(y, [x1, x2], 10, 2)", &panel, None, None);
    let b1_unb = eval_expr("ts_multi_ols_beta(y, x1, x2, 10, 1)", &panel, None, None);
    let b1_def = eval_expr("ts_multi_ols_beta(y, x1, x2, 10)", &panel, None, None);
    assert_close(b0[n - 1], 1.5, 1e-10, "ols beta0");
    assert_close(b1[n - 1], 2.0, 1e-10, "ols beta1");
    assert_close(b2[n - 1], -0.5, 1e-10, "ols beta2");
    assert_eq!(b1[n - 1].to_bits(), b1_unb[n - 1].to_bits());
    assert_eq!(b1[n - 1].to_bits(), b1_def[n - 1].to_bits());

    let res = eval_expr("ts_multi_ols_resid(y, [x1, x2], 10)", &panel, None, None);
    let r2 = eval_expr("ts_multi_ols_rsquare(y, x1, x2, 10)", &panel, None, None);
    assert_close(res[n - 1], 0.0, 1e-10, "ols resid");
    assert_close(r2[n - 1], 1.0, 1e-10, "ols rsquare");

    // Collinear regressors -> strict full-rank guard emits NaN
    let b_col = eval_expr(
        "ts_multi_ols_beta(y, [x1, x1_dup], 10, 1)",
        &panel,
        None,
        None,
    );
    assert!(
        b_col.iter().all(|v| v.is_nan()),
        "collinear OLS must emit NaN"
    );

    // WLS exact linear fit
    let wb1 = eval_expr(
        "ts_multi_wls_beta(y, [x1, x2], wgt, 10, 1)",
        &panel,
        None,
        None,
    );
    let wres = eval_expr(
        "ts_multi_wls_resid(y, [x1, x2], wgt, 10)",
        &panel,
        None,
        None,
    );
    let wr2 = eval_expr(
        "ts_multi_wls_rsquare(y, [x1, x2], wgt, 10)",
        &panel,
        None,
        None,
    );
    assert_close(wb1[n - 1], 2.0, 1e-10, "wls beta1");
    assert_close(wres[n - 1], 0.0, 1e-10, "wls resid");
    assert_close(wr2[n - 1], 1.0, 1e-10, "wls rsquare");

    // Rolling polynomial OLS (AF-068 oracle + constant R^2 guard)
    let pc2 = eval_expr("ts_poly_coef(y_poly, 20, 2, 2)", &panel, None, None);
    let pr2 = eval_expr("ts_poly_rsquare(y_poly, 20, 2)", &panel, None, None);
    let pres = eval_expr("ts_poly_resid(y_poly, 20, 2)", &panel, None, None);
    let pfit = eval_expr("ts_poly_ols(y_poly, 20, 2)", &panel, None, None);
    assert_close(pc2[n - 1], 0.02, 1e-10, "poly coef2");
    assert_close(pr2[n - 1], 1.0, 1e-10, "poly rsquare");
    assert_close(pres[n - 1], 0.0, 1e-10, "poly resid");
    let expected_last = 3.0 + 0.4 * 29.0 + 0.02 * 29.0 * 29.0;
    assert_close(pfit[n - 1], expected_last, 1e-10, "poly fitted");

    let pr2_const = eval_expr("ts_poly_rsquare(y_const, 20, 2)", &panel, None, None);
    assert!(
        pr2_const[n - 1].is_nan(),
        "constant large-magnitude series must yield NaN R^2"
    );

    // Numerical conditioning stress test: degree=3 on w=250
    let big_n = 260usize;
    let y_cubic: Vec<Vec<f64>> = (0..big_n)
        .map(|i| {
            let t = i as f64;
            vec![1.25 - 0.3 * t + 0.005 * t * t - 1e-5 * t * t * t]
        })
        .collect();
    let big_panel = make_panel(vec![("y_cubic", y_cubic)]);
    let c3 = eval_expr("ts_poly_coef(y_cubic, 250, 3, 3)", &big_panel, None, None);
    assert_close(
        c3[big_n - 1],
        -1e-5,
        1e-10,
        "rescaled degree=3 on w=250 precision",
    );
}

#[test]
fn af069_cs_regbetas_ind_cap_neu_qbucket_peer_and_corr_graph() {
    let g1 = stable_category_hash_i64("G1") as f64;
    let g2 = stable_category_hash_i64("G2") as f64;
    let g3 = stable_category_hash_i64("G3") as f64;

    // 1. AF-069 inline industry+size neutralization exact oracle (singleton G3 residual == 0.0)
    let p_ind = make_panel(vec![
        ("y", vec![vec![10.0, 20.0, 40.0, 50.0, 70.0, 90.0]]),
        ("cap", vec![vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]]),
        ("const_x", vec![vec![5.0; 6]]),
        ("ind", vec![vec![g1, g1, g1, g2, g2, g3]]),
    ]);
    let neu = eval_expr("cs_ind_cap_neu(y, cap, ind, 0, 3)", &p_ind, None, None);
    let expected_neu = [8.0 / 3.0, -10.0 / 3.0, 2.0 / 3.0, -2.0, 2.0, 0.0];
    for (i, &exp) in expected_neu.iter().enumerate() {
        assert_close(neu[i], exp, 1e-10, &format!("cs_ind_cap_neu[{i}]"));
    }
    let neu_const = eval_expr("cs_ind_cap_neu(y, const_x, ind, 0, 3)", &p_ind, None, None);
    assert!(
        neu_const.iter().all(|v| v.is_nan()),
        "constant size regressor must yield NaN"
    );

    // 2. cs_regbetas + cs_qbucket + cs_peer_wmean + corr-graph on 15x6 panel
    let n_dates = 15usize;
    let n_assets = 6usize;
    let mut y_rows = Vec::with_capacity(n_dates);
    let mut x1_rows = Vec::with_capacity(n_dates);
    let mut x2_rows = Vec::with_capacity(n_dates);
    let mut cap_rows = Vec::with_capacity(n_dates);
    let mut ind_rows = Vec::with_capacity(n_dates);
    let mut w_rows = Vec::with_capacity(n_dates);
    let mut ret_rows = Vec::with_capacity(n_dates);
    let ga = stable_category_hash_i64("A") as f64;
    let gb = stable_category_hash_i64("B") as f64;

    for d in 0..n_dates {
        let mut yr = Vec::with_capacity(n_assets);
        let mut x1r = Vec::with_capacity(n_assets);
        let mut x2r = Vec::with_capacity(n_assets);
        let mut capr = Vec::with_capacity(n_assets);
        let mut indr = Vec::with_capacity(n_assets);
        let mut wr = Vec::with_capacity(n_assets);
        let mut retr = Vec::with_capacity(n_assets);
        for j in 0..n_assets {
            let v1 = (j + 1) as f64;
            let v2 = ((j % 3) + 1) as f64;
            yr.push(2.0 + 3.0 * v1 - 1.0 * v2);
            x1r.push(v1);
            x2r.push(v2);
            capr.push(v1.exp());
            indr.push(if j < 3 { ga } else { gb });
            wr.push(10.0 * v1);
            // Deterministic varied returns with distinct correlations
            let angle = (d as f64) * 0.4 + (j as f64) * 0.65;
            retr.push(0.02 * angle.sin() + 0.01 * ((d * (j + 2)) as f64 * 0.3).cos());
        }
        y_rows.push(yr);
        x1_rows.push(x1r);
        x2_rows.push(x2r);
        cap_rows.push(capr);
        ind_rows.push(indr);
        w_rows.push(wr);
        ret_rows.push(retr);
    }
    let panel = make_panel(vec![
        ("y", y_rows),
        ("x1", x1_rows),
        ("x2", x2_rows),
        ("cap", cap_rows),
        ("ind", ind_rows),
        ("w", w_rows),
        ("ret", ret_rows.clone()),
    ]);

    // cs_regbetas (bracketed & unbracketed)
    let rb0 = eval_expr("cs_regbetas(y, [x1, x2], 0, 4)", &panel, None, None);
    let rb1 = eval_expr("cs_regbetas(y, [x1, x2], 1, 4)", &panel, None, None);
    let rb2 = eval_expr("cs_regbetas(y, x1, x2, 2, 4)", &panel, None, None);
    assert_close(rb0[0], 2.0, 1e-10, "cs_regbetas beta0");
    assert_close(rb1[0], 3.0, 1e-10, "cs_regbetas beta1");
    assert_close(rb2[0], -1.0, 1e-10, "cs_regbetas beta2");

    // cs_ind_cap_neu with log_cap=1
    let neu_log = eval_expr("cs_ind_cap_neu(y, cap, ind, 1, 4)", &panel, None, None);
    assert!(neu_log.iter().all(|v| v.is_finite()));

    // cs_qbucket
    let qb = eval_expr("cs_qbucket(x1, 3)", &panel, None, None);
    assert_eq!(&qb[0..6], &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0]);

    // cs_peer_wmean exact AF-069 oracle: A1 -> (20*2 + 30*3) / 50 = 2.6
    let pm = eval_expr("cs_peer_wmean(x1, ind, w, 1)", &panel, None, None);
    assert_close(pm[0], 2.6, 1e-12, "cs_peer_wmean A1 leave-one-out == 2.6");
    let pm_inc = eval_expr("cs_peer_wmean(x1, ind, w, 0)", &panel, None, None);
    assert_close(
        pm_inc[0],
        (10.0 + 40.0 + 90.0) / 60.0,
        1e-12,
        "cs_peer_wmean include_self",
    );
    let pm_unit = eval_expr("cs_peer_wmean(x1, ind)", &panel, None, None);
    assert_close(pm_unit[0], 2.5, 1e-12, "cs_peer_wmean 2-arg unit weight");

    // cs_mean_abs_tscorr, cs_topk_corr_mean, cs_topk_corr_csad vs independent oracle
    let mc = eval_expr("cs_mean_abs_tscorr(ret, 10, 6)", &panel, None, None);
    let tk_mean = eval_expr("cs_topk_corr_mean(ret, 10, 2, 6)", &panel, None, None);
    let tk_csad = eval_expr("cs_topk_corr_csad(ret, 10, 2, 6)", &panel, None, None);

    // Dates 0..5 have < 6 observations -> NaN; dates 5..15 are finite
    assert!(mc[0..5 * n_assets].iter().all(|v| v.is_nan()));
    assert!(mc[5 * n_assets..].iter().all(|v| v.is_finite()));
    assert!(tk_mean[5 * n_assets..].iter().all(|v| v.is_finite()));
    assert!(
        tk_csad[5 * n_assets..]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0)
    );

    // Verify last date t = 14 asset 0 against brute-force correlation oracle
    let t = 14usize;
    let start = t + 1 - 10;
    let pearson = |a: usize, b: usize| -> f64 {
        let sa: Vec<f64> = (start..=t).map(|r| ret_rows[r][a]).collect();
        let sb: Vec<f64> = (start..=t).map(|r| ret_rows[r][b]).collect();
        let ma = sa.iter().sum::<f64>() / 10.0;
        let mb = sb.iter().sum::<f64>() / 10.0;
        let mut sxx = 0.0;
        let mut syy = 0.0;
        let mut sxy = 0.0;
        for i in 0..10 {
            sxx += (sa[i] - ma).powi(2);
            syy += (sb[i] - mb).powi(2);
            sxy += (sa[i] - ma) * (sb[i] - mb);
        }
        (sxy / (sxx * syy).sqrt()).clamp(-1.0, 1.0)
    };
    let mut peers: Vec<(f64, usize)> = (1..n_assets).map(|j| (pearson(0, j), j)).collect();
    let expected_mc = peers.iter().map(|(r, _)| r.abs()).sum::<f64>() / (peers.len() as f64);
    assert_close(
        mc[t * n_assets],
        expected_mc,
        1e-12,
        "cs_mean_abs_tscorr oracle",
    );
    peers.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let top2 = [peers[0].1, peers[1].1];
    let expected_tkm = (ret_rows[t][top2[0]] + ret_rows[t][top2[1]]) / 2.0;
    assert_close(
        tk_mean[t * n_assets],
        expected_tkm,
        1e-12,
        "cs_topk_corr_mean oracle",
    );
    let g_rets = [ret_rows[t][0], ret_rows[t][top2[0]], ret_rows[t][top2[1]]];
    let g_mean = g_rets.iter().sum::<f64>() / 3.0;
    let expected_csad = g_rets.iter().map(|r| (r - g_mean).abs()).sum::<f64>() / 3.0;
    assert_close(
        tk_csad[t * n_assets],
        expected_csad,
        1e-12,
        "cs_topk_corr_csad oracle",
    );
}

#[test]
fn prefix_truncation_invariance_bit_exact_and_partition_parity() {
    let n_full = 20usize;
    let n_cut = 12usize;
    let n_assets = 4usize;

    let build = |len: usize| -> Panel {
        let mut close = Vec::with_capacity(len);
        let mut x1 = Vec::with_capacity(len);
        let mut x2 = Vec::with_capacity(len);
        let mut wgt = Vec::with_capacity(len);
        let mut alpha = Vec::with_capacity(len);
        let mut cond = Vec::with_capacity(len);
        for t in 0..len {
            let tf = t as f64;
            let mut cr = Vec::new();
            let mut x1r = Vec::new();
            let mut x2r = Vec::new();
            let mut wr = Vec::new();
            let mut ar = Vec::new();
            let mut cdr = Vec::new();
            for j in 0..n_assets {
                let jf = (j + 1) as f64;
                let nan_hole = t == 4 && j == 1;
                cr.push(if nan_hole {
                    f64::NAN
                } else {
                    10.0 + jf * 2.0 + 0.5 * tf + (tf * 0.4 + jf).sin()
                });
                x1r.push((tf * 0.3 + jf).sin());
                x2r.push((tf * 0.7 + jf * 0.5).cos());
                wr.push(1.0 + ((t + j) % 3) as f64);
                ar.push(0.15 + 0.05 * ((t + j) % 5) as f64);
                cdr.push(if (t + j) % 3 == 0 { 0.0 } else { 1.0 });
            }
            close.push(cr);
            x1.push(x1r);
            x2.push(x2r);
            wgt.push(wr);
            alpha.push(ar);
            cond.push(cdr);
        }
        make_panel(vec![
            ("close", close),
            ("x1", x1),
            ("x2", x2),
            ("wgt", wgt),
            ("alpha", alpha),
            ("cond", cond),
        ])
    };

    let full_panel = build(n_full);
    let cut_panel = build(n_cut);

    let exprs = [
        "ts_mad(close, 5, 2)",
        "ts_slope(close, 5, 2)",
        "ts_regresi(close, x1, 5, 2)",
        "ts_rsquare(close, x1, 5, 3)",
        "returns(close, 2)",
        "ts_var(close, 5, 2)",
        "ts_zscore(close, 5, 2)",
        "ts_rankcorr(close, x1, 5, 3)",
        "ts_streak(cond)",
        "ts_cond_mean(close, cond, 5)",
        "ts_cond_sum(close, cond, 5)",
        "ts_cond_std(close, cond, 5)",
        "ts_cond_count(close, cond, 5)",
        "ts_cond_max(close, cond, 5)",
        "ts_cond_min(close, cond, 5)",
        "ts_topk_mean(close, 5, 2, 1, 3)",
        "ts_cumprod(wgt)",
        "ts_cummax(close)",
        "ts_cummin(close)",
        "ts_expanding_mean(close, 2)",
        "ts_expanding_std(close, 2)",
        "ts_ema_dynamic(close, alpha, 1, 2)",
        "ts_ewm_var(close, 4.0, 2, 0)",
        "ts_ewm_std(close, 4.0, 2, 0)",
        "ts_ewm_cov(close, x1, 4.0, 2, 0)",
        "ts_ewm_beta(close, x1, 4.0, 3)",
        "ts_ewm_alpha(close, x1, 4.0, 3)",
        "ts_ewm_resid(close, x1, 4.0, 3)",
        "ts_multi_ols_beta(close, [x1, x2], 6, 1)",
        "ts_multi_ols_resid(close, [x1, x2], 6)",
        "ts_multi_ols_rsquare(close, [x1, x2], 6)",
        "ts_multi_wls_beta(close, [x1, x2], wgt, 6, 1)",
        "ts_multi_wls_resid(close, [x1, x2], wgt, 6)",
        "ts_multi_wls_rsquare(close, [x1, x2], wgt, 6)",
        "ts_poly_coef(close, 6, 2, 2)",
        "ts_poly_resid(close, 6, 2)",
        "ts_poly_rsquare(close, 6, 2)",
        "ts_poly_ols(close, 6, 2)",
        "cs_mean_abs_tscorr(close, 6, 3)",
        "cs_topk_corr_mean(close, 6, 2, 3)",
        "cs_topk_corr_csad(close, 6, 2, 3)",
    ];

    let reg = OperatorRegistry::platform();
    let engine = EvalEngine::new(&reg);
    for expr_src in exprs {
        let full_vals = eval_expr(expr_src, &full_panel, None, None);
        let cut_vals = eval_expr(expr_src, &cut_panel, None, None);
        let prefix_len = n_cut * n_assets;
        for idx in 0..prefix_len {
            let a = full_vals[idx];
            let b = cut_vals[idx];
            if a.is_nan() && b.is_nan() {
                continue;
            }
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "prefix truncation drift for `{expr_src}` at cell {idx}: full={a:?} vs cut={b:?}"
            );
        }

        // Also verify ScalarPartition bit-exact parity against batch evaluation.
        let checked = parse_checked_expression(expr_src, &reg).expect("checked");
        let partition = ScalarPartition::new(&checked, &reg, 1, false).expect("ScalarPartition");
        let req = PreparedEvalRequest::new(
            FactorId::new(90_099),
            checked,
            vec![ExprInput::panel(full_panel.clone())],
            "CN".to_string(),
            None,
            None,
            &reg,
        )
        .expect("req");
        let part_vals = engine
            .evaluate_partitioned(&req, &partition)
            .expect("evaluate_partitioned")
            .values()
            .to_vec();
        for idx in 0..full_vals.len() {
            let a = full_vals[idx];
            let b = part_vals[idx];
            if a.is_nan() && b.is_nan() {
                continue;
            }
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "partition mismatch for `{expr_src}` at cell {idx}: batch={a:?} vs part={b:?}"
            );
        }
    }
}

#[test]
fn af082_cal_trading_days_between_yyyymmdd_and_truncation_invariance() {
    let cal_civil = [
        (2022, 1, 4),
        (2022, 1, 5),
        (2022, 1, 6),
        (2022, 1, 7),
        (2022, 1, 10),
        (2022, 1, 11),
        (2022, 1, 12),
        (2022, 1, 13),
    ];
    let cal_dates: Vec<TradingDate> = cal_civil
        .iter()
        .map(|&(y, m, d)| {
            let day = Date::from_civil(y, m, d).expect("valid civil date");
            TradingDate::from_days(u64::from(day.days()))
        })
        .collect();
    let full_cal: Arc<[i32]> = Arc::from(
        cal_dates
            .iter()
            .map(|d| d.days() as i32)
            .collect::<Vec<_>>(),
    );

    let panel_dates = cal_dates[..6].to_vec();
    let epoch_end = cal_dates[7].days() as f64;
    let ymd_starts: Vec<Vec<f64>> = vec![
        vec![20220104.0],
        vec![20220105.0],
        vec![20220106.0],
        vec![20220107.0],
        vec![20220110.0],
        vec![20220111.0],
    ];
    let ymd_ends: Vec<Vec<f64>> = vec![vec![20220113.0]; 6];
    let epoch_starts: Vec<Vec<f64>> = panel_dates.iter().map(|d| vec![d.days() as f64]).collect();
    let epoch_ends: Vec<Vec<f64>> = vec![vec![epoch_end]; 6];
    let bad_dates: Vec<Vec<f64>> = vec![
        vec![20220230.0],   // invalid civil day
        vec![20221301.0],   // invalid civil month
        vec![99_999_999.0], // out of YYYYMMDD and epoch ranges
        vec![50_000_000.0], // out of range
        vec![20220104.5],   // fractional non-integer
        vec![1e9],          // huge out-of-range numeric value
    ];

    let panel = make_panel_with_dates(
        panel_dates.clone(),
        vec![
            ("ymd_s", ymd_starts.clone()),
            ("ymd_e", ymd_ends.clone()),
            ("ep_s", epoch_starts),
            ("ep_e", epoch_ends),
            ("bad_d", bad_dates),
        ],
    );

    let expected = [7.0, 6.0, 5.0, 4.0, 3.0, 2.0];

    let res_epoch = eval_expr(
        "cal_trading_days_between(ep_s, ep_e)",
        &panel,
        None,
        Some(full_cal.clone()),
    );
    let res_ymd = eval_expr(
        "cal_trading_days_between(ymd_s, ymd_e)",
        &panel,
        None,
        Some(full_cal.clone()),
    );
    let res_mixed = eval_expr(
        "cal_trading_days_between(ymd_s, ep_e)",
        &panel,
        None,
        Some(full_cal.clone()),
    );
    let res_rev = eval_expr(
        "cal_trading_days_between(ymd_e, ymd_s)",
        &panel,
        None,
        Some(full_cal.clone()),
    );
    assert_eq!(res_epoch, expected);
    assert_eq!(res_ymd, expected);
    assert_eq!(res_mixed, expected);
    assert_eq!(res_rev, [-7.0, -6.0, -5.0, -4.0, -3.0, -2.0]);

    // Invalid YYYYMMDD, non-integer, and out-of-range inputs must return NaN (never clamp to 0.0).
    let res_bad_both = eval_expr(
        "cal_trading_days_between(bad_d, bad_d)",
        &panel,
        None,
        Some(full_cal.clone()),
    );
    let res_bad_start = eval_expr(
        "cal_trading_days_between(bad_d, ymd_e)",
        &panel,
        None,
        Some(full_cal.clone()),
    );
    let res_bad_end = eval_expr(
        "cal_trading_days_between(ymd_s, bad_d)",
        &panel,
        None,
        Some(full_cal.clone()),
    );
    let res_bad_inf = eval_expr(
        "cal_trading_days_between(exp(1000.0), ymd_e)",
        &panel,
        None,
        Some(full_cal.clone()),
    );
    for (label, vals) in [
        ("bad_both", &res_bad_both),
        ("bad_start", &res_bad_start),
        ("bad_end", &res_bad_end),
        ("bad_inf", &res_bad_inf),
    ] {
        for (row, &v) in vals.iter().enumerate() {
            assert!(v.is_nan(), "{label} row {row} must be NaN, got {v:?}");
        }
    }

    // tol = 0.0 prefix truncation invariance + ScalarPartition parity on YYYYMMDD inputs.
    let cut_len = 4usize;
    let cut_panel = make_panel_with_dates(
        panel_dates[..cut_len].to_vec(),
        vec![
            ("ymd_s", ymd_starts[..cut_len].to_vec()),
            ("ymd_e", ymd_ends[..cut_len].to_vec()),
        ],
    );
    let cut_ymd = eval_expr(
        "cal_trading_days_between(ymd_s, ymd_e)",
        &cut_panel,
        None,
        Some(full_cal.clone()),
    );
    for idx in 0..cut_len {
        assert_eq!(
            res_ymd[idx].to_bits(),
            cut_ymd[idx].to_bits(),
            "YYYYMMDD truncation drift at row {idx}: full={} vs cut={}",
            res_ymd[idx],
            cut_ymd[idx]
        );
    }

    let reg = OperatorRegistry::platform();
    let checked =
        parse_checked_expression("cal_trading_days_between(ymd_s, ymd_e)", &reg).expect("checked");
    let partition = ScalarPartition::new(&checked, &reg, 1, false).expect("ScalarPartition");
    let req = PreparedEvalRequest::new(
        FactorId::new(90_082),
        checked,
        vec![ExprInput::panel(panel)],
        "CN".to_string(),
        None,
        None,
        &reg,
    )
    .expect("req")
    .with_calendar_days(Some(full_cal));
    let part_vals = EvalEngine::new(&reg)
        .evaluate_partitioned(&req, &partition)
        .expect("evaluate_partitioned")
        .values()
        .to_vec();
    for idx in 0..res_ymd.len() {
        assert_eq!(
            res_ymd[idx].to_bits(),
            part_vals[idx].to_bits(),
            "YYYYMMDD partition mismatch at row {idx}"
        );
    }
}
