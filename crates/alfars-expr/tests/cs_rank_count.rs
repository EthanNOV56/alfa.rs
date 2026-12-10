use std::collections::BTreeSet;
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
use alfars_expr::eval::{Participation, ScalarPartition};
use alfars_expr::fast_rolling::{
    panel_cs_count, panel_cs_rank_band, panel_cs_rank_desc, panel_cs_top_k,
};
use alfars_expr::kernels::{cs_count, cs_rank_band, cs_rank_desc, cs_top_k};
use alfars_expr::{
    EvalEngine, ExprInput, OperatorRegistry, PreparedEvalRequest, parse_checked_expression,
};
use ndarray::Array2;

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
            name: format!("af145-fixture-{}", offset + 1),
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
                fingerprint: format!("af145-ver-{}", offset + 1),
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
        "af145-calendar".to_string(),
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

fn eval_batch_and_partitioned(
    src: &str,
    panel: &Panel,
    participation: Option<Participation>,
) -> Vec<f64> {
    let registry = OperatorRegistry::platform();
    let engine = EvalEngine::new(&registry);
    let checked = parse_checked_expression(src, &registry).expect("parse checked expr");
    let partition = ScalarPartition::new(&checked, &registry, 1, false)
        .expect("AF-145 operator must support ScalarPartition");
    let request = PreparedEvalRequest::new(
        FactorId::new(14_501),
        checked,
        vec![ExprInput::panel(panel.clone())],
        "CN".to_string(),
        None,
        participation,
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

fn assert_eq_nan(actual: &[f64], expected: &[f64], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} length mismatch");
    for (idx, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        if e.is_nan() {
            assert!(a.is_nan(), "{label}[{idx}] expected NaN, got {a}");
        } else {
            assert_eq!(a.to_bits(), e.to_bits(), "{label}[{idx}]: {a} != {e}");
        }
    }
}

#[test]
fn af145_cs_count_rank_desc_band_top_k_complete_contract() {
    // 3 dates x 5 symbols (row-major):
    // Row 0: [100.0, 100.0, 90.0, NaN, 80.0] -> count=4, desc=[1, 1, 3, NaN, 4]
    // Row 1: [-0.0,   0.0,  NaN,  NaN, 50.0] -> count=3, desc=[2, 2, NaN, NaN, 1]
    // Row 2: [NaN,    NaN,  NaN,  NaN, NaN]  -> all NaN
    let rows = vec![
        vec![100.0, 100.0, 90.0, f64::NAN, 80.0],
        vec![-0.0, 0.0, f64::NAN, f64::NAN, 50.0],
        vec![f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN],
    ];
    let panel = make_panel(vec![("x", rows.clone())]);

    let cnt = eval_batch_and_partitioned("cs_count(1d:x)", &panel, None);
    assert_eq_nan(
        &cnt,
        &[
            4.0,
            4.0,
            4.0,
            f64::NAN,
            4.0,
            3.0,
            3.0,
            f64::NAN,
            f64::NAN,
            3.0,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
        ],
        "cs_count",
    );

    let rk = eval_batch_and_partitioned("cs_rank_desc(1d:x)", &panel, None);
    assert_eq_nan(
        &rk,
        &[
            1.0,
            1.0,
            3.0,
            f64::NAN,
            4.0,
            2.0,
            2.0,
            f64::NAN,
            f64::NAN,
            1.0,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
        ],
        "cs_rank_desc",
    );

    let band = eval_batch_and_partitioned("cs_rank_band(1d:x, 2, 3)", &panel, None);
    assert_eq_nan(
        &band,
        &[
            0.0,
            0.0,
            1.0,
            f64::NAN,
            0.0,
            1.0,
            1.0,
            f64::NAN,
            f64::NAN,
            0.0,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
        ],
        "cs_rank_band(2,3)",
    );

    let topk = eval_batch_and_partitioned("cs_top_k(1d:x, 2)", &panel, None);
    let band12 = eval_batch_and_partitioned("cs_rank_band(1d:x, 1, 2)", &panel, None);
    assert_eq_nan(
        &topk,
        &[
            1.0,
            1.0,
            0.0,
            f64::NAN,
            0.0,
            1.0,
            1.0,
            f64::NAN,
            f64::NAN,
            1.0,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
        ],
        "cs_top_k(2)",
    );
    assert_eq_nan(&topk, &band12, "cs_top_k == cs_rank_band(1, k)");

    // Symbol-order invariance across column permutation
    let perm = [4usize, 2, 0, 3, 1];
    let perm_rows: Vec<Vec<f64>> = rows
        .iter()
        .map(|r| perm.iter().map(|&idx| r[idx]).collect())
        .collect();
    let perm_panel = make_panel(vec![("x", perm_rows)]);
    for (src, orig) in [
        ("cs_count(1d:x)", &cnt),
        ("cs_rank_desc(1d:x)", &rk),
        ("cs_rank_band(1d:x, 2, 3)", &band),
        ("cs_top_k(1d:x, 2)", &topk),
    ] {
        let p_vals = eval_batch_and_partitioned(src, &perm_panel, None);
        for r in 0..3 {
            for (new_i, &old_i) in perm.iter().enumerate() {
                let a = p_vals[r * 5 + new_i];
                let e = orig[r * 5 + old_i];
                if e.is_nan() {
                    assert!(a.is_nan(), "{src} perm NaN mismatch at ({r},{new_i})");
                } else {
                    assert_eq!(
                        a.to_bits(),
                        e.to_bits(),
                        "{src} perm mismatch at ({r},{new_i})"
                    );
                }
            }
        }
    }

    // Cascading participation mask (parent universe masking)
    let part = Participation {
        members: vec![
            [2u64, 3, 4, 5]
                .into_iter()
                .map(InstrumentId::new)
                .collect::<BTreeSet<_>>(),
            [1u64, 2, 3, 4]
                .into_iter()
                .map(InstrumentId::new)
                .collect::<BTreeSet<_>>(),
            [1u64, 2, 3, 4, 5]
                .into_iter()
                .map(InstrumentId::new)
                .collect::<BTreeSet<_>>(),
        ],
        min_count: 0,
        fingerprint: "af145-cascading".to_string(),
    };
    let cnt_m = eval_batch_and_partitioned("cs_count(1d:x)", &panel, Some(part.clone()));
    assert_eq_nan(
        &cnt_m,
        &[
            f64::NAN,
            3.0,
            3.0,
            f64::NAN,
            3.0,
            2.0,
            2.0,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
        ],
        "cs_count masked",
    );
    let rk_m = eval_batch_and_partitioned("cs_rank_desc(1d:x)", &panel, Some(part.clone()));
    assert_eq_nan(
        &rk_m,
        &[
            f64::NAN,
            1.0,
            2.0,
            f64::NAN,
            3.0,
            1.0,
            1.0,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
        ],
        "cs_rank_desc masked",
    );
    let topk_m = eval_batch_and_partitioned("cs_top_k(1d:x, 2)", &panel, Some(part));
    assert_eq_nan(
        &topk_m,
        &[
            f64::NAN,
            1.0,
            1.0,
            f64::NAN,
            0.0,
            1.0,
            1.0,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
        ],
        "cs_top_k masked",
    );

    // Truncation invariance (tol = 0.0)
    let trunc_panel = make_panel(vec![("x", rows[..2].to_vec())]);
    for (src, full) in [
        ("cs_count(1d:x)", &cnt),
        ("cs_rank_desc(1d:x)", &rk),
        ("cs_rank_band(1d:x, 2, 3)", &band),
        ("cs_top_k(1d:x, 2)", &topk),
    ] {
        let t_vals = eval_batch_and_partitioned(src, &trunc_panel, None);
        assert_eq_nan(&t_vals, &full[..10], &format!("truncation {src}"));
    }

    // Fast row-major vs kernel column-major bitwise parity
    let cols: Vec<Vec<f64>> = (0..5)
        .map(|i| (0..3).map(|r| rows[r][i]).collect())
        .collect();
    let flat: Vec<f64> = rows.iter().flatten().copied().collect();
    let mat = Array2::from_shape_vec((3, 5), flat).unwrap();
    let check_parity = |fast: Array2<f64>, kern: Vec<Vec<f64>>, label: &str| {
        for r in 0..3 {
            for i in 0..5 {
                let a = fast[[r, i]];
                let b = kern[i][r];
                if a.is_nan() && b.is_nan() {
                    continue;
                }
                assert_eq!(a.to_bits(), b.to_bits(), "{label} parity at ({r},{i})");
            }
        }
    };
    check_parity(
        panel_cs_count(mat.view()).unwrap(),
        cs_count(&cols),
        "cs_count",
    );
    check_parity(
        panel_cs_rank_desc(mat.view()).unwrap(),
        cs_rank_desc(&cols),
        "cs_rank_desc",
    );
    check_parity(
        panel_cs_rank_band(mat.view(), 2, 3).unwrap(),
        cs_rank_band(&cols, 2, 3),
        "cs_rank_band",
    );
    check_parity(
        panel_cs_top_k(mat.view(), 2).unwrap(),
        cs_top_k(&cols, 2),
        "cs_top_k",
    );

    // Parameter validation rejects invalid lo/hi/k cleanly
    let registry = OperatorRegistry::platform();
    assert!(parse_checked_expression("cs_rank_band(1d:x, 0, 5)", &registry).is_err());
    assert!(parse_checked_expression("cs_rank_band(1d:x, 5, 2)", &registry).is_err());
    assert!(parse_checked_expression("cs_top_k(1d:x, 0)", &registry).is_err());
}
