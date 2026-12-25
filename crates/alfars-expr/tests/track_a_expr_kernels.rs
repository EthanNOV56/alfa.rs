//! Integration tests for Wave 1 Track A `alfars-expr` capabilities:
//! - Variadic `cs_orth(y, group_key, x1, x2, ...)` and bracketed `cs_orth(y, group_key, [x1, x2])`
//!   reusing `FwlRowBasis` with exact FWL orthogonality, collinearity tolerance, and 0-ULP
//!   batch vs partitioned evaluation parity
//! - Multi-level LOB OFI (`compute_multilevel_ofi_session`, `compute_multilevel_ofi_from_view`,
//!   `compute_mlofi_normalized`, `LobOfiOutput::resample`) and `compute_trade_imbalance_session`

use std::sync::Arc;

use alfars_contracts::domain_ids::expr::FactorId;
use alfars_contracts::market::missing::MissingReason;
use alfars_contracts::{IntradayBarAxis, L2BarTensorView, SessionSegment};
use alfars_core::ids::{DataVersion, InstrumentId, SchemaVersion, SourceId, StorageHandle};
use alfars_core::time::{
    CalendarDay, CalendarFacts, CalendarKind, CalendarVersion, Date, Frequency, Timestamp,
    TradingDate,
};
use alfars_data::{
    AssetClass, BoundCalendar, CaliberDecl, DatasetDescriptor, DatasetRegistry, DisclosureDecl,
    FieldName, Panel, PanelCore, PanelInputLineage, PanelPriceBasis, PanelVersion, PitRule,
};
use alfars_expr::eval::ScalarPartition;
use alfars_expr::{
    EvalEngine, ExprInput, LobOfiConfig, OperatorRegistry, PreparedEvalRequest, TradeSide,
    compute_mlofi_normalized, compute_multilevel_ofi_from_view, compute_multilevel_ofi_session,
    compute_trade_imbalance_session, parse_checked_expression,
};

fn make_panel(mut fields: Vec<(&str, Vec<Vec<f64>>)>) -> Panel {
    fields.sort_by_key(|(name, _)| *name);
    let row_count = fields[0].1.len();
    let instrument_count = fields[0].1[0].len();
    let dates: Vec<TradingDate> = (1..=row_count)
        .map(|day| TradingDate::from_days(19_000 + day as u64))
        .collect();
    let instruments: Vec<InstrumentId> = (1..=instrument_count)
        .map(|id| InstrumentId::new(id as u64))
        .collect();
    let field_names: Vec<FieldName> = fields.iter().map(|(n, _)| FieldName::new(*n)).collect();

    let mut values = Vec::with_capacity(fields.len() * row_count * instrument_count);
    for (_, rows) in &fields {
        for row in rows {
            values.extend_from_slice(row);
        }
    }
    let missing: Vec<Option<MissingReason>> = values
        .iter()
        .map(|v| v.is_nan().then_some(MissingReason::Missing))
        .collect();

    let core = PanelCore::try_new(fields.len(), dates, instruments.clone(), values, missing)
        .expect("canonical PanelCore");

    let mut registry = DatasetRegistry::new();
    let mut lineages = Vec::with_capacity(instrument_count);
    for (offset, instrument) in instruments.iter().enumerate() {
        let descriptor = DatasetDescriptor {
            name: format!("track-a-fixture-{}", offset + 1),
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
                fingerprint: format!("track-a-ver-{}", offset + 1),
                created_at: Timestamp::from_micros(1),
                supersedes: None,
            },
        ));
    }

    let civil_date = Date::from_civil(2024, 6, 12).expect("valid fixture date");
    let session = |hour, minute| {
        Timestamp::from_civil_utc(2024, 6, 12, hour, minute, 0, 0).expect("valid session")
    };
    let calendar = BoundCalendar::try_new(
        "track-a-calendar".to_string(),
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

fn eval_batch_and_partitioned(src: &str, panel: &Panel) -> Vec<f64> {
    let registry = OperatorRegistry::platform();
    let engine = EvalEngine::new(&registry);
    let checked = parse_checked_expression(src, &registry).expect("parse checked expr");
    let partition = ScalarPartition::new(&checked, &registry, 1, false)
        .expect("cs_orth must support ScalarPartition");
    let request = PreparedEvalRequest::new(
        FactorId::new(15_001),
        checked,
        vec![ExprInput::panel(panel.clone())],
        "CN".to_string(),
        None,
        None,
        &registry,
    )
    .expect("prepared request");
    let whole = engine.evaluate_batch(&request).expect("evaluate_batch");
    let sliced = engine
        .evaluate_partitioned(&request, &partition)
        .expect("evaluate_partitioned");
    let w_bits: Vec<u64> = whole.values().iter().map(|v| v.to_bits()).collect();
    let s_bits: Vec<u64> = sliced.values().iter().map(|v| v.to_bits()).collect();
    assert_eq!(w_bits, s_bits, "partition parity mismatch for {src}");
    whole.values().to_vec()
}

#[test]
fn cs_orth_variadic_and_bracketed_fwl_orthogonality_and_collinearity() {
    // 2 dates x 10 assets across 3 groups (g=1, 2, 3), with a NaN asset on date 1.
    let n_assets = 10usize;
    let grp_row = vec![1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0];
    let x1_row = vec![0.2, 1.5, -0.7, 2.1, 0.5, -1.2, 0.9, 1.8, -0.3, 0.4];
    let x2_row = vec![1.1, -0.4, 0.8, 0.3, -1.5, 0.6, 2.0, -0.9, 1.4, -0.2];
    let x_collin_row: Vec<f64> = x1_row.iter().map(|&v| 2.5 * v - 3.0).collect();
    let noise_row = [0.1, -0.3, 0.25, -0.05, 0.4, -0.2, -0.2, 0.15, -0.35, 0.2];

    let mut y_rows = Vec::new();
    for t in 0..2usize {
        let mut row = Vec::with_capacity(n_assets);
        for i in 0..n_assets {
            let g_eff = match grp_row[i] as i32 {
                1 => 4.0,
                2 => -2.0,
                _ => 7.0,
            };
            let y_val = if t == 1 && i == 9 {
                f64::NAN
            } else {
                g_eff + 1.5 * x1_row[i] - 0.8 * x2_row[i] + noise_row[i] * (t as f64 + 1.0)
            };
            row.push(y_val);
        }
        y_rows.push(row);
    }

    let panel = make_panel(vec![
        ("y", y_rows),
        ("grp", vec![grp_row.clone(), grp_row.clone()]),
        ("x1", vec![x1_row.clone(), x1_row.clone()]),
        ("x2", vec![x2_row.clone(), x2_row.clone()]),
        ("x_collin", vec![x_collin_row.clone(), x_collin_row]),
    ]);

    let out_var = eval_batch_and_partitioned("cs_orth(1d:y, 1d:grp, 1d:x1, 1d:x2)", &panel);
    let out_brk = eval_batch_and_partitioned("cs_orth(1d:y, 1d:grp, [1d:x1, 1d:x2])", &panel);
    let out_collin =
        eval_batch_and_partitioned("cs_orth(1d:y, 1d:grp, 1d:x1, 1d:x_collin)", &panel);
    let out_single = eval_batch_and_partitioned("cs_orth(1d:y, 1d:grp, 1d:x1)", &panel);
    let out_grp = eval_batch_and_partitioned("cs_orth(1d:y, 1d:grp)", &panel);

    // Variadic and bracketed syntax are bitwise identical.
    for (a, b) in out_var.iter().zip(out_brk.iter()) {
        if a.is_nan() {
            assert!(b.is_nan());
        } else {
            assert!((a - b).abs() < 1e-15);
        }
    }

    // Exact FWL orthogonality on row 0: within-group sum == 0 AND covariate inner products == 0.
    let r0 = &out_var[0..n_assets];
    for g in [1.0_f64, 2.0, 3.0] {
        let g_sum: f64 = (0..n_assets)
            .filter(|&i| grp_row[i] == g)
            .map(|i| r0[i])
            .sum();
        assert!(g_sum.abs() < 1e-12, "group {g} residual sum = {g_sum}");
    }
    let dot_x1: f64 = (0..n_assets).map(|i| r0[i] * x1_row[i]).sum();
    let dot_x2: f64 = (0..n_assets).map(|i| r0[i] * x2_row[i]).sum();
    assert!(dot_x1.abs() < 1e-12, "dot_x1 = {dot_x1}");
    assert!(dot_x2.abs() < 1e-12, "dot_x2 = {dot_x2}");

    // Row 1 asset 9 had NaN y -> stays NaN; surviving assets remain orthogonal.
    let r1 = &out_var[n_assets..2 * n_assets];
    assert!(r1[9].is_nan());
    let dot_x1_r1: f64 = (0..9).map(|i| r1[i] * x1_row[i]).sum();
    let dot_x2_r1: f64 = (0..9).map(|i| r1[i] * x2_row[i]).sum();
    assert!(dot_x1_r1.abs() < 1e-12);
    assert!(dot_x2_r1.abs() < 1e-12);

    // Collinear covariate matches single covariate within < 1e-12.
    for i in 0..n_assets {
        assert!((out_collin[i] - out_single[i]).abs() < 1e-12);
    }

    // Group-only cs_orth(y, grp) produces zero-mean residuals within every group.
    for g in [1.0_f64, 2.0, 3.0] {
        let g_sum: f64 = (0..n_assets)
            .filter(|&i| grp_row[i] == g)
            .map(|i| out_grp[i])
            .sum();
        assert!(g_sum.abs() < 1e-12);
    }
}

#[test]
fn lob_ofi_from_l2_view_resample_and_trade_imbalance_end_to_end() {
    let s0 = SessionSegment::new(0, 34_200_000, 34_212_000).unwrap(); // 4 x 3s bars
    let s1 = SessionSegment::new(1, 46_800_000, 46_806_000).unwrap(); // 2 x 3s bars
    let axis = IntradayBarAxis::from_segments(3_000, vec![s0, s1]).unwrap();
    let n_bars = axis.n_bars(); // 6
    let n_levels = 3usize;

    let mut bid_p = vec![0.0; n_bars * n_levels];
    let mut bid_v = vec![0.0; n_bars * n_levels];
    let mut ask_p = vec![0.0; n_bars * n_levels];
    let mut ask_v = vec![0.0; n_bars * n_levels];
    let mut mid = vec![0.0; n_bars];
    let mut last = vec![0.0; n_bars];
    let tvol = vec![100.0; n_bars];

    for b in 0..n_bars {
        let base = if b < 4 {
            10.0 + b as f64 * 0.05
        } else {
            11.0 + (b - 4) as f64 * 0.05
        };
        mid[b] = base;
        last[b] = base;
        for lv in 0..n_levels {
            let off = b * n_levels + lv;
            bid_p[off] = base - 0.01 * (lv + 1) as f64;
            bid_v[off] = 100.0 + (b * 10 + lv * 5) as f64;
            // Deplete deep ask level 2 on bar 2 to exercise (+inf, 0.0) sentinel via L2BarTensorView.
            if b == 2 && lv == 2 {
                ask_p[off] = 0.0;
                ask_v[off] = 0.0;
            } else {
                ask_p[off] = base + 0.01 * (lv + 1) as f64;
                ask_v[off] = 120.0 + (lv * 10) as f64;
            }
        }
    }

    let view = L2BarTensorView {
        axis: &axis,
        n_levels,
        bid_prices: &bid_p,
        bid_vols: &bid_v,
        ask_prices: &ask_p,
        ask_vols: &ask_v,
        mid: &mid,
        last: &last,
        trade_vol: &tvol,
        buy_vol: None,
        sell_vol: None,
    };
    let out = compute_multilevel_ofi_from_view(&view, 1e-6).unwrap();
    let cfg = LobOfiConfig::try_new(axis.bar_interval_ms, axis.segments.clone(), n_levels).unwrap();
    let direct =
        compute_multilevel_ofi_session(&axis.bar_ts_ms, &bid_p, &bid_v, &ask_p, &ask_v, &cfg)
            .unwrap();
    assert_eq!(out, direct);

    // Session 1 bar 0 (bar idx 4) has zero OFI and zero dp jump from session 0!
    assert!((out.ofi[4 * n_levels]).abs() < 1e-12);
    assert!((out.dp[4]).abs() < 1e-12);

    // Downsample by 2 -> 2 bars in seg 0 + 1 bar in seg 1 = 3 bars; OFI sums across buckets
    let resampled = out.resample(2).unwrap();
    assert_eq!(resampled.axis.n_bars(), 3);
    assert_eq!(resampled.axis.session_ranges(), vec![(0, 0, 2), (1, 2, 3)]);
    for lv in 0..n_levels {
        assert!((resampled.ofi[lv] - (out.ofi[lv] + out.ofi[n_levels + lv])).abs() < 1e-12);
    }

    let mlofi = compute_mlofi_normalized(&out.ofi, &out.avg_depth, n_bars, n_levels, 2, 1e-6, None)
        .unwrap();
    assert_eq!(mlofi.len(), n_bars * 2);
    assert!(mlofi.iter().all(|v| v.is_finite()));

    let ti = compute_trade_imbalance_session(
        &[34_200_100, 34_200_200, 46_800_100],
        &[10.0, 0.0, 11.0],
        &[50.0, 500.0, 80.0],
        &[TradeSide::Buy, TradeSide::Sell, TradeSide::Sell],
        3_000,
        &axis.segments,
    )
    .unwrap();
    assert_eq!(ti.n_valid_trades, 2);
    assert_eq!(ti.n_dropped_trades, 1);
    assert!((ti.ti[0] - 50.0).abs() < 1e-12);
    assert!((ti.ti[4] - (-80.0)).abs() < 1e-12);
}
