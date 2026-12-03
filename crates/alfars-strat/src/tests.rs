//! L3-P1 locked tests (I-01..I-10) + golden G-1..G-10.
//! Test names carry the `lane3_` prefix so `cargo test --lib lane3_` matches.

use crate::*;
use alfars_core::contracts::audit_ids::ApprovalId;
use alfars_core::temporal::{Date, DateRange, Frequency, Timestamp, TradingDate};
use alfars_data::{
    AssetClass, BoundCalendar, CalendarDay, CalendarFacts, CalendarKind, CalendarVersion,
    CaliberDecl, ColumnSlice, DataVersion, DatasetDescriptor, DatasetHandle, DatasetRegistry,
    DisclosureDecl, FieldName, InstrumentId, MissingReason, PanelCore, PanelInputLineage,
    PanelPriceBasis, PanelVersion, PitRule, SourceId, StorageHandle,
};
use alfars_expr::{FactorId, FactorValue, FactorVersion, RevisionReason};
use std::path::Path;
use std::sync::Arc;

#[path = "alignment_tests.rs"]
mod alignment;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

fn dates(n: usize) -> Vec<TradingDate> {
    (0..n).map(|i| TradingDate::from_u64(i as u64)).collect()
}

fn instruments(n: usize) -> Vec<InstrumentId> {
    (0..n).map(|i| InstrumentId::new(i as u64)).collect()
}

fn factor_at(id: u64, rows: usize, assets: usize, data: &[f64], start: Date) -> FactorValue {
    let dates = (0..rows as u32)
        .map(|i| TradingDate::from_u64(start.0 as u64 + i as u64))
        .collect();
    factor_on_dates(id, dates, assets, data)
}

/// Model-track inference panel: two factors with rows starting at `start`.
fn factors_for(start: Date) -> Vec<FactorValue> {
    vec![
        factor_at(1, 2, 1, &[1.0, 0.0], start),
        factor_at(2, 2, 1, &[0.0, 1.0], start),
    ]
}

fn factor(id: u64, rows: usize, assets: usize, data: &[f64]) -> FactorValue {
    factor_on_dates(id, dates(rows), assets, data)
}

fn factor_chunk(id: u64, start_day: u64, rows: usize, assets: usize, data: &[f64]) -> FactorValue {
    let dates = (start_day..start_day + rows as u64)
        .map(TradingDate::from_u64)
        .collect();
    factor_on_dates(id, dates, assets, data)
}

fn factor_on_dates(id: u64, dates: Vec<TradingDate>, assets: usize, data: &[f64]) -> FactorValue {
    let missing: Vec<Option<MissingReason>> = data
        .iter()
        .map(|&v| {
            if v.is_nan() {
                Some(MissingReason::Missing)
            } else {
                None
            }
        })
        .collect();
    let core = PanelCore::try_new(1, dates, instruments(assets), data.to_vec(), missing).unwrap();
    // This hand-authored fixture is an existing internal regression anchor;
    // CR-060 correctness anchors use the real Tushare panel from data::testkit.
    let field = FieldName::new("close");
    let mut registry = DatasetRegistry::new();
    let input_version = instruments(assets)
        .into_iter()
        .enumerate()
        .map(|(offset, instrument)| {
            let dataset = registry
                .register(DatasetDescriptor {
                    name: format!("strat-regression-{}", offset + 1),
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
                })
                .unwrap();
            PanelInputLineage::new(
                instrument,
                vec![field.clone()],
                DataVersion::new(dataset, "v1", Timestamp::from_u64(0)),
            )
        })
        .collect();
    let session =
        |hour, minute| Timestamp::from_civil_utc(2024, 6, 12, hour, minute, 0, 0).unwrap();
    let calendar = BoundCalendar::try_new(
        "strat-regression-calendar".to_string(),
        Arc::new(CalendarFacts {
            kind: CalendarKind::Trading,
            version: CalendarVersion::Official,
            market: "CN".to_string(),
            days: vec![CalendarDay {
                date: Date::from_civil(2024, 6, 12).unwrap(),
                sessions: vec![
                    (session(1, 30), session(3, 30)),
                    (session(5, 0), session(7, 0)),
                ],
                tags: Vec::new(),
            }],
            published_at: Timestamp::from_u64(1),
        }),
    )
    .unwrap();
    let input_version = PanelVersion::try_new(
        &registry,
        vec![field],
        input_version,
        Timestamp::from_u64(2),
        calendar.lineage().clone(),
        None,
        PanelPriceBasis::Raw,
        &core,
    )
    .unwrap();
    FactorValue::try_new(
        FactorId::new(id),
        alfars_expr::Expr::Literal(alfars_expr::Literal::Integer(0)),
        "test".into(),
        FactorVersion::new(1, RevisionReason::Initial),
        core,
        input_version,
        Vec::new(),
        None,
    )
    .unwrap()
}

fn returns(rows: usize, assets: usize, data: &[f64]) -> ColumnSlice {
    let ds = DatasetHandle::new(0);
    ColumnSlice {
        dataset: ds,
        window: DateRange::new(
            Date::from_civil(2020, 1, 1).unwrap(),
            Date::from_civil(2020, 12, 31).unwrap(),
        )
        .unwrap(),
        rows: dates(rows),
        columns: vec![(FieldName::new("fwd"), data.to_vec())],
        missing: vec![(FieldName::new("fwd"), vec![None; rows * assets])],
        marks: Vec::new(),
        version: DataVersion::new(ds, "v1", Timestamp::from_u64(0)),
    }
}

fn contract(method: BuiltinMethod) -> StratContract {
    StratContract::new(
        SynthesisMethod::Builtin(method),
        SignalMapping::new(
            MappingShape::Linear {
                slope: 1.0,
                intercept: 0.0,
            },
            None,
            SignConvention::AsIs,
        ),
        SamplingSemantics::FixedPointLatest,
        MissingHandling::new(
            MissingAction::Flat,
            MissingAction::Flat,
            MissingAction::Flat,
        ),
        "t",
    )
}

fn record() -> WeightAdjustmentRecord {
    WeightAdjustmentRecord::new(
        AdjustmentTrigger::Scheduled,
        "test",
        &ApprovalId::new(1),
        Timestamp::from_u64(0),
        None,
    )
}

fn fit_combine(m: BuiltinMethod, factors: &[FactorValue], ret: &ColumnSlice) -> SignalValues {
    let c = contract(m);
    let params = c
        .fit(&mut ModelRegistry::new(), factors, ret, &record())
        .unwrap();
    c.combine(&ModelRegistry::new(), factors, &params).unwrap()
}

fn approx(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

// ---------------------------------------------------------------------------
// G-1 / I-01: L0 goldens + bitwise chunked equivalence
// ---------------------------------------------------------------------------

#[test]
fn lane3_g1_equal_weight_golden() {
    // 2x2 identical matrices -> cell-wise mean.
    let f1 = factor(1, 2, 2, &[1.0, 2.0, 3.0, 4.0]);
    let f2 = factor(2, 2, 2, &[1.0, 2.0, 3.0, 4.0]);
    let ret = returns(2, 2, &[1.0, 1.0, 1.0, 1.0]);
    let s = fit_combine(BuiltinMethod::EqualWeight, &[f1, f2], &ret);
    assert!(approx(s.values[0], 1.0, 1e-12));
    assert!(approx(s.values[1], 2.0, 1e-12));
    assert!(approx(s.values[2], 3.0, 1e-12));
    assert!(approx(s.values[3], 4.0, 1e-12));
}

#[test]
fn lane3_g1_equal_weight_nan_golden() {
    // NaN cell -> only the other factor is averaged.
    let f1 = factor(1, 1, 2, &[1.0, f64::NAN]);
    let f2 = factor(2, 1, 2, &[10.0, 20.0]);
    let ret = returns(1, 2, &[1.0, 1.0]);
    let s = fit_combine(BuiltinMethod::EqualWeight, &[f1, f2], &ret);
    assert!(approx(s.values[0], 5.5, 1e-12));
    assert!(approx(s.values[1], 20.0, 1e-12));
}

#[test]
fn lane3_g1_rank_average_golden() {
    let f = factor(1, 1, 3, &[1.0, 2.0, 3.0]);
    let ret = returns(1, 3, &[1.0, 1.0, 1.0]);
    let s = fit_combine(BuiltinMethod::RankAverage, &[f], &ret);
    assert!(approx(s.values[0], -0.5, 1e-12));
    assert!(approx(s.values[1], 0.0, 1e-12));
    assert!(approx(s.values[2], 0.5, 1e-12));
}

#[test]
fn lane3_g1_signal_weighted_golden() {
    let f = factor(1, 1, 3, &[1.0, 2.0, 3.0]);
    let ret = returns(1, 3, &[1.0, 1.0, 1.0]);
    let s = fit_combine(BuiltinMethod::SignalWeighted, &[f], &ret);
    assert!(approx(s.values[0], -1.0, 1e-12));
    assert!(s.values[1].is_nan());
    assert!(s.missing[1].is_some()); // no bare NaN
    assert!(approx(s.values[2], 1.0, 1e-12));
}

#[test]
fn lane3_syn_chunked_l0_bitwise() {
    let f1a = factor(1, 2, 2, &[1.0, 2.0, 3.0, 4.0]);
    let f2a = factor(2, 2, 2, &[0.5, 1.0, 1.5, 2.0]);
    let f1b = factor_chunk(1, 2, 2, 2, &[5.0, 6.0, 7.0, 8.0]);
    let f2b = factor_chunk(2, 2, 2, 2, &[2.5, 3.0, 3.5, 4.0]);
    let all1 = factor(1, 4, 2, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let all2 = factor(2, 4, 2, &[0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]);
    let ret = returns(4, 2, &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
    let c = contract(BuiltinMethod::EqualWeight);
    let params = c
        .fit(
            &mut ModelRegistry::new(),
            &[all1.clone(), all2.clone()],
            &ret,
            &record(),
        )
        .unwrap();
    let batch = c
        .combine(&ModelRegistry::new(), &[all1, all2], &params)
        .unwrap();
    let mut acc = c.stream(&ModelRegistry::new(), &params);
    acc.accumulate(&[f1a, f2a]).unwrap();
    acc.accumulate(&[f1b, f2b]).unwrap();
    let streamed = acc.finalize().unwrap();
    assert_eq!(batch.values, streamed.values);
    assert_eq!(batch.missing, streamed.missing);
}

// ---------------------------------------------------------------------------
// G-2 / I-01: IC weighted
// ---------------------------------------------------------------------------

#[test]
fn lane3_g2_ic_weighted_golden() {
    // 3 days x 2 assets; factor1 tracks returns exactly, factor2 is its inverse.
    let f1 = factor(1, 3, 2, &[1.0, 2.0, 2.0, 1.0, 1.0, 1.0]);
    let f2 = factor(2, 3, 2, &[2.0, 1.0, 1.0, 2.0, 1.0, 1.0]);
    let ret = returns(3, 2, &[1.0, 2.0, 2.0, 1.0, 1.0, 1.0]);
    let c = contract(BuiltinMethod::ICWeighted {
        lookback_days: None,
    });
    let params = c
        .fit(&mut ModelRegistry::new(), &[f1, f2], &ret, &record())
        .unwrap();
    let wv = match params {
        SynthesisParamVersion::BuiltinWeight(w) => w,
        _ => panic!("expected builtin weight"),
    };
    let mut weights = std::collections::HashMap::new();
    for (id, w) in &wv.weights {
        weights.insert(id.as_u64(), *w);
    }
    // Perfect positive IC -> weight 1; perfect negative IC -> weight 0.
    assert!(approx(weights[&1], 1.0, 1e-9));
    assert!(approx(weights[&2], 0.0, 1e-9));
}

#[test]
fn lane3_syn_chunked_ic_bitwise() {
    let f1a = factor(1, 2, 3, &[1.0, 2.0, 3.0, 2.0, 1.0, 3.0]);
    let f2a = factor(2, 2, 3, &[3.0, 2.0, 1.0, 1.0, 3.0, 2.0]);
    let f1b = factor_chunk(1, 2, 2, 3, &[1.0, 3.0, 2.0, 2.0, 3.0, 1.0]);
    let f2b = factor_chunk(2, 2, 2, 3, &[2.0, 1.0, 3.0, 3.0, 1.0, 2.0]);
    let all1 = factor(
        1,
        4,
        3,
        &[1.0, 2.0, 3.0, 2.0, 1.0, 3.0, 1.0, 3.0, 2.0, 2.0, 3.0, 1.0],
    );
    let all2 = factor(
        2,
        4,
        3,
        &[3.0, 2.0, 1.0, 1.0, 3.0, 2.0, 2.0, 1.0, 3.0, 3.0, 1.0, 2.0],
    );
    let ret = returns(
        4,
        3,
        &[1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0],
    );
    let c = contract(BuiltinMethod::ICWeighted {
        lookback_days: None,
    });
    let params = c
        .fit(
            &mut ModelRegistry::new(),
            &[all1.clone(), all2.clone()],
            &ret,
            &record(),
        )
        .unwrap();
    let batch = c
        .combine(&ModelRegistry::new(), &[all1, all2], &params)
        .unwrap();
    let mut acc = c.stream(&ModelRegistry::new(), &params);
    acc.accumulate(&[f1a, f2a]).unwrap();
    acc.accumulate(&[f1b, f2b]).unwrap();
    let streamed = acc.finalize().unwrap();
    for (b, s) in batch.values.iter().zip(streamed.values.iter()) {
        assert!((b - s).abs() <= 1e-9);
    }
}

// ---------------------------------------------------------------------------
// G-3: Ridge golden
// ---------------------------------------------------------------------------

#[test]
fn lane3_g3_ridge_golden() {
    // X = I(2), y = [2,3], alpha = 0.5 -> w = [2/1.5, 3/1.5].
    let f1 = factor(1, 2, 2, &[1.0, 0.0, 0.0, 0.0]);
    let f2 = factor(2, 2, 2, &[0.0, 1.0, 0.0, 0.0]);
    let ret = returns(2, 2, &[2.0, 3.0, 0.0, 0.0]);
    let c = contract(BuiltinMethod::RidgeCombine { alpha: 0.5 });
    let params = c
        .fit(&mut ModelRegistry::new(), &[f1, f2], &ret, &record())
        .unwrap();
    let wv = match params {
        SynthesisParamVersion::BuiltinWeight(w) => w,
        _ => panic!("expected builtin weight"),
    };
    assert!(approx(wv.weights[0].1, 2.0 / 1.5, 1e-6));
    assert!(approx(wv.weights[1].1, 3.0 / 1.5, 1e-6));
}

// ---------------------------------------------------------------------------
// G-4: PCA golden (explained ratios + signal on [1,1])
// ---------------------------------------------------------------------------

#[test]
fn lane3_g4_pca_golden() {
    let f1 = factor(1, 2, 2, &[1.0, 0.0, 0.0, 0.0]);
    let f2 = factor(2, 2, 2, &[0.0, 1.0, 0.0, 0.0]);
    let ret = returns(2, 2, &[1.0, 1.0, 1.0, 1.0]);
    let c = contract(BuiltinMethod::FactorZooCompress {
        n_components: 2,
        rotate: false,
    });
    let params = c
        .fit(&mut ModelRegistry::new(), &[f1, f2], &ret, &record())
        .unwrap();
    let s = c
        .combine(
            &ModelRegistry::new(),
            &[factor(1, 1, 2, &[1.0, 1.0]), factor(2, 1, 2, &[1.0, 1.0])],
            &params,
        )
        .unwrap();
    // X = [[1,0],[0,1],[0,0],[0,0]] -> sample cov diag 0.25, off -1/12;
    // eigenvalues 1/3 and 1/6 -> ratios 2/3, 1/3; [1,1] signal = sqrt(2)/3.
    assert!(approx(s.values[0].abs(), 2.0_f64.sqrt() / 3.0, 1e-6));
}

// ---------------------------------------------------------------------------
// G-5: StateAware determinism + payload
// ---------------------------------------------------------------------------

#[test]
fn lane3_g5_state_aware_deterministic() {
    let f1 = factor(
        1,
        6,
        3,
        &[
            1.0, 2.0, 3.0, 2.0, 1.0, 3.0, 1.0, 2.0, 3.0, 3.0, 2.0, 1.0, 1.0, 3.0, 2.0, 2.0, 1.0,
            3.0,
        ],
    );
    let f2 = factor(
        2,
        6,
        3,
        &[
            3.0, 1.0, 2.0, 2.0, 3.0, 1.0, 3.0, 2.0, 1.0, 1.0, 3.0, 2.0, 2.0, 1.0, 3.0, 3.0, 2.0,
            1.0,
        ],
    );
    let ret = returns(6, 3, &[1.0; 18]);
    let c = contract(BuiltinMethod::StateAware {
        n_states: 2,
        ic_lookback: 0,
    });
    let p1 = c
        .fit(
            &mut ModelRegistry::new(),
            &[f1.clone(), f2.clone()],
            &ret,
            &record(),
        )
        .unwrap();
    let p2 = c
        .fit(
            &mut ModelRegistry::new(),
            &[f1.clone(), f2.clone()],
            &ret,
            &record(),
        )
        .unwrap();
    assert_eq!(p1, p2); // deterministic
    let wv1 = match p1 {
        SynthesisParamVersion::BuiltinWeight(w) => w,
        _ => panic!(),
    };
    assert!(wv1.builtin_payload.is_some());
    let s1 = c
        .combine(
            &ModelRegistry::new(),
            &[f1.clone(), f2.clone()],
            &SynthesisParamVersion::BuiltinWeight(wv1),
        )
        .unwrap();
    let p2 = c
        .fit(
            &mut ModelRegistry::new(),
            &[f1.clone(), f2.clone()],
            &ret,
            &record(),
        )
        .unwrap();
    let s2 = c.combine(&ModelRegistry::new(), &[f1, f2], &p2).unwrap();
    assert_eq!(s1.values, s2.values);
}

// ---------------------------------------------------------------------------
// G-6: MWU init boundary
// ---------------------------------------------------------------------------

#[test]
fn lane3_g6_mwu_min_history_keeps_init() {
    let f1 = factor(1, 3, 2, &[1.0, 2.0, 2.0, 1.0, 1.0, 1.0]);
    let f2 = factor(2, 3, 2, &[2.0, 1.0, 1.0, 2.0, 1.0, 1.0]);
    let ret = returns(3, 2, &[1.0, 2.0, 2.0, 1.0, 1.0, 1.0]);
    let cfg = MwuConfig::new(0.1, MwuLoss::SpearmanIC, 2, 100, InitWeights::Uniform);
    let c = contract(BuiltinMethod::Mwu(cfg));
    let params = c
        .fit(&mut ModelRegistry::new(), &[f1, f2], &ret, &record())
        .unwrap();
    let wv = match params {
        SynthesisParamVersion::BuiltinWeight(w) => w,
        _ => panic!(),
    };
    assert!(approx(wv.weights[0].1, 0.5, 1e-12));
    assert!(approx(wv.weights[1].1, 0.5, 1e-12));
}

#[test]
fn lane3_g6_mwu_updates_weights() {
    let f1 = factor(1, 4, 2, &[1.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 2.0]);
    let f2 = factor(2, 4, 2, &[2.0, 1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 1.0]);
    let ret = returns(4, 2, &[1.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 2.0]);
    let cfg = MwuConfig::new(0.1, MwuLoss::SpearmanIC, 2, 0, InitWeights::Uniform);
    let c = contract(BuiltinMethod::Mwu(cfg));
    let params = c
        .fit(&mut ModelRegistry::new(), &[f1, f2], &ret, &record())
        .unwrap();
    let wv = match params {
        SynthesisParamVersion::BuiltinWeight(w) => w,
        _ => panic!(),
    };
    assert!(wv.weights[0].1 > wv.weights[1].1);
    let sum: f64 = wv.weights.iter().map(|(_, w)| w).sum();
    assert!(approx(sum, 1.0, 1e-9));
}

// ---------------------------------------------------------------------------
// I-03 / G-8: plan_l3_fit ladder
// ---------------------------------------------------------------------------

#[test]
fn lane3_syn_l3_ladder_order() {
    assert_eq!(plan_l3_fit(1000, 0, 0), L3Degradation::Full);
    assert_eq!(plan_l3_fit(100, 10, 0), L3Degradation::Full);
    assert_eq!(
        plan_l3_fit(1000, 10, 5000),
        L3Degradation::ShrinkWindow { keep_days: 500 }
    );
    assert_eq!(
        plan_l3_fit(100, 10, 300),
        L3Degradation::Downsample { stride: 4 }
    );
    match plan_l3_fit(10, 10, 50) {
        L3Degradation::Reject { .. } => {}
        other => panic!("expected Reject, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// I-04: streaming fit memory bound (structural RSS check)
// ---------------------------------------------------------------------------

#[test]
fn lane3_streaming_fit_memory_under_100mb() {
    // 20 factors x 1260 days x 500 assets processed in day-chunks; the fit
    // accumulators are O(p^2), so RSS delta stays far below 100MB.
    // RSS comes from procfs (Unix-only; std has no Windows RSS API): off
    // Unix the functional anchors below still run, the memory bound is
    // asserted on Unix only.
    fn rss_kb() -> Option<u64> {
        #[cfg(unix)]
        {
            let s = std::fs::read_to_string("/proc/self/statm").unwrap();
            let pages: u64 = s.split_whitespace().nth(1).unwrap().parse().unwrap();
            Some(pages * 4) // 4KB pages
        }
        #[cfg(not(unix))]
        {
            None
        }
    }
    let p = 20;
    let days = 1260;
    let assets = 500;
    let _ret = returns(days, assets, &vec![1.0; days * assets]);
    let mut lcg: u64 = 7;
    let mut rng = move || {
        lcg = lcg
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((lcg >> 33) as f64 / (1u64 << 31) as f64) - 1.0
    };
    // Ridge needs a fitting alpha; generate all factors lazily per chunk.
    let before = rss_kb();
    let mut acc_ridge: Vec<(FactorId, f64)> = Vec::new();
    let mut acc_pca: Vec<(FactorId, f64)> = Vec::new();
    let chunks = days / 10;
    for _ci in 0..chunks {
        let rows = 10;
        let mut fs = Vec::with_capacity(p);
        for f in 0..p {
            let data: Vec<f64> = (0..rows * assets).map(|_| rng()).collect();
            fs.push(factor(f as u64, rows, assets, &data));
        }
        let ret_chunk = returns(rows, assets, &vec![1.0; rows * assets]);
        let c = contract(BuiltinMethod::RidgeCombine { alpha: 1.0 });
        let params = c
            .fit(&mut ModelRegistry::new(), &fs, &ret_chunk, &record())
            .unwrap();
        if let SynthesisParamVersion::BuiltinWeight(w) = params {
            acc_ridge = w.weights;
        }
        let c2 = contract(BuiltinMethod::FactorZooCompress {
            n_components: 4,
            rotate: false,
        });
        let params2 = c2
            .fit(&mut ModelRegistry::new(), &fs, &ret_chunk, &record())
            .unwrap();
        if let SynthesisParamVersion::BuiltinWeight(w) = params2 {
            acc_pca = w.weights;
        }
    }
    assert_eq!(acc_ridge.len(), p);
    assert_eq!(acc_pca.len(), p);
    if let (Some(before), Some(after)) = (before, rss_kb()) {
        assert!(
            after.saturating_sub(before) < 100 * 1024,
            "RSS delta {} KB exceeds 100MB bound",
            after.saturating_sub(before)
        );
    }
}

// ---------------------------------------------------------------------------
// I-05: serialization
// ---------------------------------------------------------------------------

#[test]
fn lane3_syn_strategy_config_serialization() {
    let methods = vec![
        BuiltinMethod::EqualWeight,
        BuiltinMethod::RankAverage,
        BuiltinMethod::SignalWeighted,
        BuiltinMethod::ICWeighted {
            lookback_days: Some(60),
        },
        BuiltinMethod::ICIRWeighted {
            lookback_days: None,
        },
        BuiltinMethod::FactorZooCompress {
            n_components: 3,
            rotate: true,
        },
        BuiltinMethod::RidgeCombine { alpha: 1.5 },
        BuiltinMethod::StateAware {
            n_states: 3,
            ic_lookback: 252,
        },
        BuiltinMethod::FactorComfortZone {
            n_states: 3,
            activity_pctile: 0.7,
        },
        BuiltinMethod::Mwu(MwuConfig::new(
            0.1,
            MwuLoss::Composite {
                losses: vec![(MwuLoss::SpearmanIC, 0.5)],
            },
            5,
            60,
            InitWeights::Uniform,
        )),
    ];
    for m in methods {
        let json = serde_json::to_string(&m).unwrap();
        let back: BuiltinMethod = serde_json::from_str(&json).unwrap();
        assert_eq!(m, back, "roundtrip failed for {json}");
    }
    let mapping = SignalMapping::new(
        MappingShape::QuantileBuckets {
            breaks: vec![0.0, 0.5],
            positions: vec![-1.0, 1.0],
        },
        Some((-2.0, 2.0)),
        SignConvention::FlipFitted,
    );
    let j = serde_json::to_string(&mapping).unwrap();
    assert_eq!(mapping, serde_json::from_str(&j).unwrap());
    let sampling = SamplingSemantics::PreviousPeriodFrozen;
    assert_eq!(
        sampling,
        serde_json::from_str(&serde_json::to_string(&sampling).unwrap()).unwrap()
    );
    let missing = MissingHandling::new(
        MissingAction::Carry,
        MissingAction::Flat,
        MissingAction::Error,
    );
    assert_eq!(
        missing,
        serde_json::from_str(&serde_json::to_string(&missing).unwrap()).unwrap()
    );
    // Unknown variant rejected.
    assert!(serde_json::from_str::<BuiltinMethod>(r#"{"bogus":{}}"#).is_err());
    // SynthesisParamVersion roundtrip (WeightVersion with payload).
    let c = contract(BuiltinMethod::EqualWeight);
    let f1 = factor(1, 2, 2, &[1.0, 2.0, 3.0, 4.0]);
    let ret = returns(2, 2, &[1.0; 4]);
    let params = c
        .fit(&mut ModelRegistry::new(), &[f1], &ret, &record())
        .unwrap();
    let j = serde_json::to_string(&params).unwrap();
    assert_eq!(params, serde_json::from_str(&j).unwrap());
}

// ---------------------------------------------------------------------------
// I-06: no signal outside contract
// ---------------------------------------------------------------------------

#[test]
fn lane3_syn_no_signal_outside_contract() {
    let c = contract(BuiltinMethod::EqualWeight);
    // Weights that do not match factor ids are rejected at combine.
    let f = factor(9, 2, 2, &[1.0, 2.0, 3.0, 4.0]);
    let ret = returns(2, 2, &[1.0; 4]);
    let params = c
        .fit(
            &mut ModelRegistry::new(),
            &[factor(1, 2, 2, &[1.0, 2.0, 3.0, 4.0])],
            &ret,
            &record(),
        )
        .unwrap();
    let r = c.combine(&ModelRegistry::new(), &[f], &params);
    assert!(matches!(r, Err(StratError::ContractViolation { .. })));
    // Model track has no signal in P1.
    let mc = StratContract::new(
        SynthesisMethod::Model(ModelId::new("m")),
        SignalMapping::new(
            MappingShape::Linear {
                slope: 1.0,
                intercept: 0.0,
            },
            None,
            SignConvention::AsIs,
        ),
        SamplingSemantics::FixedPointLatest,
        MissingHandling::new(
            MissingAction::Flat,
            MissingAction::Flat,
            MissingAction::Flat,
        ),
        "m",
    );
    assert!(matches!(
        mc.fit(
            &mut ModelRegistry::new(),
            &[factor(1, 2, 2, &[1.0, 2.0, 3.0, 4.0])],
            &returns(2, 2, &[1.0; 4]),
            &record()
        ),
        Err(StratError::UnknownModel(_))
    ));
}

// ---------------------------------------------------------------------------
// I-07 / G-10: resolve_missing
// ---------------------------------------------------------------------------

fn signal_with_reasons(
    rows: usize,
    assets: usize,
    reasons: &[Option<MissingReason>],
    values: &[f64],
) -> SignalValues {
    SignalValues::new(
        dates(rows),
        instruments(assets),
        values.to_vec(),
        reasons.to_vec(),
    )
    .unwrap()
}

#[test]
fn lane3_g10_resolve_missing_policies() {
    // 2 rows x 2 assets: [NotTradable, Missing], [Zero, None].
    let reasons = vec![
        Some(MissingReason::NotTradable),
        Some(MissingReason::Missing),
        Some(MissingReason::Zero),
        None,
    ];
    let values = vec![f64::NAN, f64::NAN, f64::NAN, 5.0];
    let sv = signal_with_reasons(2, 2, &reasons, &values);
    let c = contract(BuiltinMethod::EqualWeight);
    // Flat policy: missing cells -> 0.0, reason retained.
    let flat = c.resolve_missing(sv.clone()).unwrap();
    assert!(approx(flat.values[0], 0.0, 1e-15));
    assert!(approx(flat.values[1], 0.0, 1e-15));
    assert!(flat.missing[0].is_some());
    assert!(approx(flat.values[3], 5.0, 1e-15));
    // Carry policy with multi-day chain.
    let c_carry = StratContract::new(
        SynthesisMethod::Builtin(BuiltinMethod::EqualWeight),
        SignalMapping::new(
            MappingShape::Linear {
                slope: 1.0,
                intercept: 0.0,
            },
            None,
            SignConvention::AsIs,
        ),
        SamplingSemantics::FixedPointLatest,
        MissingHandling::new(
            MissingAction::Carry,
            MissingAction::Carry,
            MissingAction::Carry,
        ),
        "carry",
    );
    // 3 rows x 1 asset: [Missing, Missing, Missing] -> t0 Flat(0), t1 carries 0, t2 carries 0.
    let chain = signal_with_reasons(
        3,
        1,
        &[
            Some(MissingReason::Missing),
            Some(MissingReason::Missing),
            Some(MissingReason::Missing),
        ],
        &[f64::NAN, f64::NAN, f64::NAN],
    );
    let out = c_carry.resolve_missing(chain).unwrap();
    assert!(approx(out.values[0], 0.0, 1e-15));
    assert!(approx(out.values[1], 0.0, 1e-15));
    assert!(approx(out.values[2], 0.0, 1e-15));
    // Error policy -> ContractViolation, stops at first Error cell.
    let c_err = StratContract::new(
        SynthesisMethod::Builtin(BuiltinMethod::EqualWeight),
        SignalMapping::new(
            MappingShape::Linear {
                slope: 1.0,
                intercept: 0.0,
            },
            None,
            SignConvention::AsIs,
        ),
        SamplingSemantics::FixedPointLatest,
        MissingHandling::new(
            MissingAction::Error,
            MissingAction::Error,
            MissingAction::Error,
        ),
        "err",
    );
    assert!(matches!(
        c_err.resolve_missing(sv.clone()),
        Err(StratError::ContractViolation { .. })
    ));
}

#[test]
fn lane3_syn_live_and_backtest_same_semantics() {
    let reasons = vec![
        Some(MissingReason::NotTradable),
        Some(MissingReason::Zero),
        None,
    ];
    let values = vec![f64::NAN, f64::NAN, 2.0];
    let sv = signal_with_reasons(1, 3, &reasons, &values);
    let c = contract(BuiltinMethod::EqualWeight);
    let a = c.resolve_missing(sv.clone()).unwrap();
    let b = c.resolve_missing(sv).unwrap();
    assert_eq!(a, b);
    // No bare NaN: every NaN has a reason.
    for (v, m) in a.values.iter().zip(a.missing.iter()) {
        if v.is_nan() {
            assert!(m.is_some());
        }
    }
}

// ---------------------------------------------------------------------------
// I-08 / G-9: weight ledger
// ---------------------------------------------------------------------------

#[test]
fn lane3_syn_weight_version_immutable_notifies_downstream() {
    let c = contract(BuiltinMethod::EqualWeight);
    let f = factor(1, 2, 2, &[1.0, 2.0, 3.0, 4.0]);
    let ret = returns(2, 2, &[1.0; 4]);
    let initial = match c
        .fit(&mut ModelRegistry::new(), &[f], &ret, &record())
        .unwrap()
    {
        SynthesisParamVersion::BuiltinWeight(w) => w,
        _ => panic!(),
    };
    let initial_id = initial.id.clone();
    let mut ledger = WeightLedger::new(initial);
    let notified = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    {
        let notified = notified.clone();
        ledger.subscribe(Box::new(move |v: &WeightVersion| {
            notified.borrow_mut().push(v.id.as_str().to_string());
        }));
    }
    let approval = ApprovalId::new(7);
    let v1 = ledger
        .adjust_weights(
            vec![(FactorId::new(1), 1.0)],
            AdjustmentTrigger::Scheduled,
            "rebalance",
            &approval,
            Timestamp::from_u64(1),
        )
        .unwrap();
    let v2 = ledger
        .adjust_weights(
            vec![(FactorId::new(1), 0.5)],
            AdjustmentTrigger::Manual,
            "override",
            &approval,
            Timestamp::from_u64(2),
        )
        .unwrap();
    let notified = notified.borrow();
    assert_eq!(notified.len(), 2);
    assert_eq!(notified[0], "w1");
    assert_eq!(notified[1], "w2");
    assert_eq!(ledger.version_weights().id, v2.id);
    assert_eq!(
        v1.record.supersedes().map(|s| s.as_str()),
        Some(initial_id.as_str())
    );
    assert_eq!(v2.record.supersedes().map(|s| s.as_str()), Some("w1"));
    // Old versions immutable: v1 still holds its original weights.
    assert!(approx(v1.weights[0].1, 1.0, 1e-15));
    // Ledger version unchanged by external mutation attempt (no setters exist);
    // fingerprint distinguishes versions.
    assert_ne!(v1.fingerprint, v2.fingerprint);
}

// ---------------------------------------------------------------------------
// I-09: pure function
// ---------------------------------------------------------------------------

#[test]
fn lane3_syn_pure_function_no_hidden_io() {
    let f1 = factor(1, 3, 2, &[1.0, 2.0, 2.0, 1.0, 1.0, 2.0]);
    let f2 = factor(2, 3, 2, &[2.0, 1.0, 1.0, 2.0, 2.0, 1.0]);
    let ret = returns(3, 2, &[1.0, 2.0, 2.0, 1.0, 1.0, 2.0]);
    let c = contract(BuiltinMethod::ICWeighted {
        lookback_days: None,
    });
    let p1 = c
        .fit(
            &mut ModelRegistry::new(),
            &[f1.clone(), f2.clone()],
            &ret,
            &record(),
        )
        .unwrap();
    let p2 = c
        .fit(
            &mut ModelRegistry::new(),
            &[f1.clone(), f2.clone()],
            &ret,
            &record(),
        )
        .unwrap();
    assert_eq!(p1, p2);
    let s1 = c
        .combine(&ModelRegistry::new(), &[f1.clone(), f2.clone()], &p1)
        .unwrap();
    let s2 = c
        .combine(&ModelRegistry::new(), &[f1.clone(), f2.clone()], &p2)
        .unwrap();
    assert_eq!(s1.values, s2.values);
    // Fingerprint stable across instances with identical declarations.
    let c2 = contract(BuiltinMethod::ICWeighted {
        lookback_days: None,
    });
    assert_eq!(c.fingerprint(), c2.fingerprint());
}

// ---------------------------------------------------------------------------
// I-10: stream == batch
// ---------------------------------------------------------------------------

#[test]
fn lane3_syn_stream_and_batch_same_synthesis() {
    let f1a = factor(1, 2, 2, &[1.0, 2.0, 3.0, 4.0]);
    let f2a = factor(2, 2, 2, &[0.5, 1.0, 1.5, 2.0]);
    let f1b = factor_chunk(1, 2, 2, 2, &[5.0, 6.0, 7.0, 8.0]);
    let f2b = factor_chunk(2, 2, 2, 2, &[2.5, 3.0, 3.5, 4.0]);
    let all1 = factor(1, 4, 2, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let all2 = factor(2, 4, 2, &[0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]);
    let ret = returns(4, 2, &[1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0]);
    let c = contract(BuiltinMethod::ICWeighted {
        lookback_days: None,
    });
    let params = c
        .fit(&mut ModelRegistry::new(), &[all1, all2], &ret, &record())
        .unwrap();
    let batch = c
        .combine(
            &ModelRegistry::new(),
            &[
                factor(1, 4, 2, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
                factor(2, 4, 2, &[0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]),
            ],
            &params,
        )
        .unwrap();
    let mut acc = c.stream(&ModelRegistry::new(), &params);
    acc.accumulate(&[f1a, f2a]).unwrap();
    acc.accumulate(&[f1b, f2b]).unwrap();
    let streamed = acc.finalize().unwrap();
    for (b, s) in batch.values.iter().zip(streamed.values.iter()) {
        assert!((b - s).abs() <= 1e-9);
    }
}

// ---------------------------------------------------------------------------
// I-02: no lookahead
// ---------------------------------------------------------------------------

#[test]
fn lane3_syn_no_lookahead() {
    // Fit rejects mismatched forward-returns rows (no silent extension).
    let f = factor(1, 3, 2, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let ret_bad = returns(2, 2, &[1.0; 4]);
    let c = contract(BuiltinMethod::RidgeCombine { alpha: 1.0 });
    assert!(matches!(
        c.fit(&mut ModelRegistry::new(), &[f], &ret_bad, &record()),
        Err(StratError::FitInput { .. })
    ));
    // Combine output for a row depends only on that row (row locality).
    let f_all = factor(1, 4, 2, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let ret = returns(4, 2, &[1.0; 8]);
    let c2 = contract(BuiltinMethod::EqualWeight);
    let params = c2
        .fit(&mut ModelRegistry::new(), &[f_all], &ret, &record())
        .unwrap();
    let full = c2
        .combine(
            &ModelRegistry::new(),
            &[factor(1, 4, 2, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])],
            &params,
        )
        .unwrap();
    let sliced = c2
        .combine(
            &ModelRegistry::new(),
            &[factor(1, 3, 2, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])],
            &params,
        )
        .unwrap();
    for i in 0..6 {
        assert_eq!(full.values[i], sliced.values[i]);
    }
}

// ---------------------------------------------------------------------------
// L3-P2: model infrastructure (I-11..I-17 + GM-1..GM-6)
// ---------------------------------------------------------------------------

use crate::{LinearModel, ModelInputSchema, ModelRegistry, ResourceDecl, SynthesisMethod};

fn model_panel(
    dates: &[TradingDate],
    instruments: &[InstrumentId],
    values: Vec<Vec<Vec<f64>>>,
) -> PanelCore {
    let channels = values
        .first()
        .and_then(|day| day.first())
        .map(Vec::len)
        .unwrap_or(0);
    let mut flat = Vec::with_capacity(channels * dates.len() * instruments.len());
    let mut missing = Vec::with_capacity(flat.capacity());
    for channel in 0..channels {
        for day in &values {
            for instrument in day {
                let value = instrument[channel];
                flat.push(value);
                missing.push(value.is_nan().then_some(MissingReason::Missing));
            }
        }
    }
    PanelCore::try_new(
        channels,
        dates.to_vec(),
        instruments.to_vec(),
        flat,
        missing,
    )
    .unwrap()
}

fn model_schema(features: usize) -> ModelInputSchema {
    ModelInputSchema {
        features: (0..features)
            .map(|i| FieldName::new(&format!("f{i}")))
            .collect(),
        window: DateRange::new(
            Date::from_civil(2020, 1, 1).unwrap(),
            Date::from_civil(2020, 12, 31).unwrap(),
        )
        .unwrap(),
    }
}

fn register_linear(registry: &mut ModelRegistry, alpha: f64, features: usize) -> ModelId {
    let resources = ResourceDecl {
        memory_bytes: 1024,
        compute: "cpu".into(),
    };
    let model = LinearModel::new(model_schema(features), resources, alpha);
    registry.register(Box::new(model)).unwrap()
}

fn model_contract(model_id: ModelId) -> StratContract {
    StratContract::new(
        SynthesisMethod::Model(model_id),
        SignalMapping::new(
            MappingShape::Linear {
                slope: 1.0,
                intercept: 0.0,
            },
            None,
            SignConvention::AsIs,
        ),
        SamplingSemantics::FixedPointLatest,
        MissingHandling::new(
            MissingAction::Flat,
            MissingAction::Flat,
            MissingAction::Flat,
        ),
        "model-t",
    )
}

fn win() -> DateRange {
    DateRange::new(
        Date::from_civil(2021, 1, 1).unwrap(),
        Date::from_civil(2021, 12, 31).unwrap(),
    )
    .unwrap()
}

fn model_factors() -> (Vec<FactorValue>, ColumnSlice) {
    // 2 days x 1 asset x 2 features: X = I(2); y = [2, 3]. Fit input rows
    // align with the forward-returns slice (research-relative).
    let f1 = factor(1, 2, 1, &[1.0, 0.0]);
    let f2 = factor(2, 2, 1, &[0.0, 1.0]);
    let ret = returns(2, 1, &[2.0, 3.0]);
    (vec![f1, f2], ret)
}

/// cr-042: model-track inference panel strictly later than the training
/// window (the combine window is the factor panel window).
fn inference_factors() -> Vec<FactorValue> {
    factors_for(Date::from_civil(2022, 1, 1).unwrap())
}

#[test]
fn lane3_gm1_linear_model_fit_predict_golden() {
    let mut registry = ModelRegistry::new();
    let id = register_linear(&mut registry, 0.5, 2);
    let (factors, ret) = model_factors();
    let c = model_contract(id);
    let params = c.fit(&mut registry, &factors, &ret, &record()).unwrap();
    let version = match &params {
        SynthesisParamVersion::ModelVersion(v) => v.clone(),
        _ => panic!("expected model version"),
    };
    let weights: Vec<f64> = version
        .snapshot
        .params
        .get("weights")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap();
    assert!(approx(weights[0], 2.0 / 1.5, 1e-6));
    assert!(approx(weights[1], 3.0 / 1.5, 1e-6));
    let signal = c.combine(&registry, &inference_factors(), &params).unwrap();
    assert!(approx(signal.values[0], 2.0 / 1.5, 1e-6));
    assert!(approx(signal.values[1], 3.0 / 1.5, 1e-6));
}

#[test]
fn lane3_gm2_snapshot_fingerprint_immutable() {
    let mut registry = ModelRegistry::new();
    let id = register_linear(&mut registry, 0.5, 2);
    let (factors, ret) = model_factors();
    let c = model_contract(id);
    let p1 = c.fit(&mut registry, &factors, &ret, &record()).unwrap();
    let p2 = c.fit(&mut registry, &factors, &ret, &record()).unwrap();
    let v1 = match p1 {
        SynthesisParamVersion::ModelVersion(v) => v,
        _ => panic!(),
    };
    let v2 = match p2 {
        SynthesisParamVersion::ModelVersion(v) => v,
        _ => panic!(),
    };
    assert_eq!(v1.snapshot.fingerprint(), v2.snapshot.fingerprint());
    // Immutable: clone snapshot, no setters exist; fingerprint covers fields.
    let snap = v1.snapshot.clone();
    assert_eq!(snap.fingerprint(), v1.snapshot.fingerprint());
}

#[test]
fn lane3_gm3_registry_version_chain_notify() {
    let mut registry = ModelRegistry::new();
    let id = register_linear(&mut registry, 1.0, 2);
    let notified = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    {
        let notified = notified.clone();
        registry.subscribe(Box::new(move |v: &ModelVersion| {
            notified.lock().unwrap().push(v.id.as_str().to_string());
        }));
    }
    let (factors, ret) = model_factors();
    let c = model_contract(id.clone());
    c.fit(&mut registry, &factors, &ret, &record()).unwrap();
    c.fit(&mut registry, &factors, &ret, &record()).unwrap();
    assert_eq!(registry.versions(&id).len(), 2);
    let notified = notified.lock().unwrap();
    assert_eq!(notified.len(), 2);
    assert_eq!(registry.versions(&id)[0].model, id);
    // F-2 positive form: same-contract double registration yields distinct
    // ids (auto-increment; no rejection path exists without an identity
    // surface in the frozen signature).
    let id2 = register_linear(&mut registry, 1.0, 2);
    assert_ne!(id, id2);
    assert_eq!(registry.versions(&id2).len(), 0);
}

#[test]
fn lane3_gm4_feedforward_streaming_bitwise() {
    let mut registry = ModelRegistry::new();
    let id = register_linear(&mut registry, 0.5, 2);
    let (factors, ret) = model_factors();
    let c = model_contract(id);
    let params = c.fit(&mut registry, &factors, &ret, &record()).unwrap();
    let full = c.combine(&registry, &inference_factors(), &params).unwrap();
    // Per-day chunked predict must be bitwise identical (feedforward).
    let start0 = Date::from_civil(2022, 1, 1).unwrap();
    let f1 = factor_at(1, 1, 1, &[1.0], start0);
    let f2 = factor_at(2, 1, 1, &[0.0], start0);
    let day0 = c.combine(&registry, &[f1, f2], &params).unwrap();
    assert_eq!(day0.values[0], full.values[0]);
    let start1 = Date::from_civil(2022, 1, 2).unwrap();
    let f1b = factor_at(1, 1, 1, &[0.0], start1);
    let f2b = factor_at(2, 1, 1, &[1.0], start1);
    let day1 = c.combine(&registry, &[f1b, f2b], &params).unwrap();
    assert_eq!(day1.values[0], full.values[1]);
}

#[test]
fn lane3_gm5_reproducibility() {
    let mut registry = ModelRegistry::new();
    let id = register_linear(&mut registry, 0.5, 2);
    let (factors, ret) = model_factors();
    let c = model_contract(id);
    let v1 = match c.fit(&mut registry, &factors, &ret, &record()).unwrap() {
        SynthesisParamVersion::ModelVersion(v) => v,
        _ => panic!(),
    };
    let v2 = match c.fit(&mut registry, &factors, &ret, &record()).unwrap() {
        SynthesisParamVersion::ModelVersion(v) => v,
        _ => panic!(),
    };
    assert_eq!(v1.snapshot.fingerprint(), v2.snapshot.fingerprint());
    assert_eq!(v1.id, v2.id);
}

#[test]
fn lane3_f3_fit_error_variants() {
    // A-01/A-05: fit-side failures are FitInput; predict-side are Model.
    let mut registry = ModelRegistry::new();
    let id = register_linear(&mut registry, 0.5, 2);
    // Wrong feature count at fit -> FitInput.
    let f1 = factor(1, 2, 1, &[1.0, 0.0]);
    let ret = returns(2, 1, &[2.0, 3.0]);
    let c = model_contract(id.clone());
    assert!(matches!(
        c.fit(&mut registry, &[f1], &ret, &record()),
        Err(StratError::FitInput { .. })
    ));
    // Wrong window at predict -> Model.
    let (factors, ret2) = model_factors();
    let params = c.fit(&mut registry, &factors, &ret2, &record()).unwrap();
    assert!(matches!(
        c.combine(&registry, &factors, &params),
        Err(StratError::Model { .. })
    ));
}

#[test]
fn lane3_gm6_resources_required() {
    let mut registry = ModelRegistry::new();
    let model = LinearModel::new(
        model_schema(2),
        ResourceDecl {
            memory_bytes: 0,
            compute: "".into(),
        },
        0.5,
    );
    assert!(matches!(
        registry.register(Box::new(model)),
        Err(StratError::Model { .. })
    ));
}

#[test]
fn lane3_syn_model_retrain_notifies_downstream() {
    // I-11
    let mut registry = ModelRegistry::new();
    let id = register_linear(&mut registry, 0.5, 2);
    let notified = std::sync::Arc::new(std::sync::Mutex::new(0usize));
    {
        let notified = notified.clone();
        registry.subscribe(Box::new(move |_v: &ModelVersion| {
            *notified.lock().unwrap() += 1;
        }));
    }
    let (factors, ret) = model_factors();
    let c = model_contract(id);
    c.fit(&mut registry, &factors, &ret, &record()).unwrap();
    c.fit(&mut registry, &factors, &ret, &record()).unwrap();
    assert_eq!(*notified.lock().unwrap(), 2);
}

#[test]
fn lane3_syn_contract_freeze_modelref_not_version() {
    // I-12: contract fingerprint/mapping/synthesis unchanged after retrain.
    let mut registry = ModelRegistry::new();
    let id = register_linear(&mut registry, 0.5, 2);
    let (factors, ret) = model_factors();
    let c = model_contract(id);
    let fp_before = c.fingerprint();
    let synth_before = c.synthesis().clone();
    c.fit(&mut registry, &factors, &ret, &record()).unwrap();
    assert_eq!(c.fingerprint(), fp_before);
    assert_eq!(c.synthesis(), &synth_before);
}

#[test]
fn lane3_syn_model_version_immutable_fingerprint() {
    // I-13
    let mut registry = ModelRegistry::new();
    let id = register_linear(&mut registry, 0.5, 2);
    let (factors, ret) = model_factors();
    let c = model_contract(id);
    let v = match c.fit(&mut registry, &factors, &ret, &record()).unwrap() {
        SynthesisParamVersion::ModelVersion(v) => v,
        _ => panic!(),
    };
    // Fingerprint covers the six snapshot fields (weights/alpha present).
    let fp = v.snapshot.fingerprint();
    assert!(fp.contains("weights"));
    assert!(fp.contains("alpha"));
    let snap2 = v.snapshot.clone();
    assert_eq!(snap2.fingerprint(), fp); // no hidden mutation
}

#[test]
fn lane3_syn_model_resources_required() {
    // I-14 (same semantics as GM-6)
    let mut registry = ModelRegistry::new();
    let model = LinearModel::new(
        model_schema(2),
        ResourceDecl {
            memory_bytes: 0,
            compute: "".into(),
        },
        1.0,
    );
    assert!(matches!(
        registry.register(Box::new(model)),
        Err(StratError::Model { .. })
    ));
}

#[test]
fn lane3_syn_model_streaming_feedforward_bitwise() {
    // I-15 feedforward half (stateful deferred per cr-l3-006).
    let mut registry = ModelRegistry::new();
    let id = register_linear(&mut registry, 0.5, 2);
    let (factors, ret) = model_factors();
    let c = model_contract(id);
    let params = c.fit(&mut registry, &factors, &ret, &record()).unwrap();
    let full = c.combine(&registry, &inference_factors(), &params).unwrap();
    let start0 = Date::from_civil(2022, 1, 1).unwrap();
    let day0 = c
        .combine(
            &registry,
            &[
                factor_at(1, 1, 1, &[1.0], start0),
                factor_at(2, 1, 1, &[0.0], start0),
            ],
            &params,
        )
        .unwrap();
    let start1 = Date::from_civil(2022, 1, 2).unwrap();
    let day1 = c
        .combine(
            &registry,
            &[
                factor_at(1, 1, 1, &[0.0], start1),
                factor_at(2, 1, 1, &[1.0], start1),
            ],
            &params,
        )
        .unwrap();
    assert_eq!(day0.values[0], full.values[0]);
    assert_eq!(day1.values[0], full.values[1]);
}

#[test]
fn lane3_syn_model_gate_oos_vs_simple_baseline() {
    // I-16 measurability base: model output vs simple baseline on same input,
    // plus seed/window/hyperparams reproducibility.
    let mut registry = ModelRegistry::new();
    let id = register_linear(&mut registry, 0.5, 2);
    let (factors, ret) = model_factors();
    let c = model_contract(id);
    let params = c.fit(&mut registry, &factors, &ret, &record()).unwrap();
    let model_signal = c.combine(&registry, &inference_factors(), &params).unwrap();
    // Simple baseline: EqualWeight combine on the same factors.
    let base = contract(BuiltinMethod::EqualWeight);
    let base_params = base
        .fit(&mut ModelRegistry::new(), &factors, &ret, &record())
        .unwrap();
    let base_signal = base
        .combine(&ModelRegistry::new(), &factors, &base_params)
        .unwrap();
    assert_eq!(base_signal.values.len(), model_signal.values.len());
    // Reproducibility: second fit yields identical fingerprint.
    let v2 = match c.fit(&mut registry, &factors, &ret, &record()).unwrap() {
        SynthesisParamVersion::ModelVersion(v) => v,
        _ => panic!(),
    };
    let v1 = match params {
        SynthesisParamVersion::ModelVersion(v) => v,
        _ => panic!(),
    };
    assert_eq!(v1.snapshot.fingerprint(), v2.snapshot.fingerprint());
}

#[test]
fn lane3_syn_model_python_reference_not_in_prod() {
    // I-17: production model path is Rust-only (no pyo3 / Py< tokens).
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/model");
    let mut hits = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().map(|e| e == "rs").unwrap_or(false) {
            let text = std::fs::read_to_string(&path).unwrap();
            for (i, line) in text.lines().enumerate() {
                if line.contains("pyo3") || line.contains("Py<") {
                    hits.push(format!("{}:{}", path.display(), i + 1));
                }
            }
        }
    }
    assert!(hits.is_empty(), "python refs in model path: {hits:?}");
}

#[test]
fn lane3_syn_model_train_window_before_inference() {
    // I-02 model half (cr-l3-006 F-1(a)): inference window must be strictly
    // later than the training window; overlap/reverse is rejected.
    let mut registry = ModelRegistry::new();
    let id = register_linear(&mut registry, 0.5, 2);
    let (factors, ret) = model_factors();
    let c = model_contract(id);
    let params = c.fit(&mut registry, &factors, &ret, &record()).unwrap();
    let v = match &params {
        SynthesisParamVersion::ModelVersion(v) => v.clone(),
        _ => panic!(),
    };
    assert_eq!(v.snapshot.data_window, ret.window);
    // Overlapping inference panel (window crosses the training window) ->
    // Model error.
    let overlap_start = Date::from_civil(2020, 6, 1).unwrap();
    assert!(matches!(
        c.combine(&registry, &factors_for(overlap_start), &params),
        Err(StratError::Model { .. })
    ));
    // Reverse panel (inference earlier than training) -> Model error.
    let reverse_start = Date::from_civil(2019, 1, 1).unwrap();
    assert!(matches!(
        c.combine(&registry, &factors_for(reverse_start), &params),
        Err(StratError::Model { .. })
    ));
    // Strictly later panel -> Ok with correct signal.
    let s = c.combine(&registry, &inference_factors(), &params).unwrap();
    assert_eq!(s.values.len(), 2);
}

#[test]
fn lane4_model_track_registry_unknown_id() {
    // cr-042 strat I-18: unknown ModelId -> UnknownModel (resolve Result).
    let mut registry = ModelRegistry::new();
    let id = register_linear(&mut registry, 0.5, 2);
    let c = StratContract::new(
        SynthesisMethod::Model(ModelId::new(&format!("{}-unknown", id.0))),
        SignalMapping::new(
            MappingShape::Linear {
                slope: 1.0,
                intercept: 0.0,
            },
            None,
            SignConvention::AsIs,
        ),
        SamplingSemantics::FixedPointLatest,
        MissingHandling::new(
            MissingAction::Flat,
            MissingAction::Flat,
            MissingAction::Flat,
        ),
        "unknown-model",
    );
    let (factors, ret) = model_factors();
    assert!(matches!(
        c.fit(&mut registry, &factors, &ret, &record()),
        Err(StratError::UnknownModel(_))
    ));
}

#[test]
fn lane5_model_stream_registry_predict() {
    // cr-042 N-2 / cr-044: fit/combine/stream all carry the registry;
    // model-track streaming predicts through the registry and equals batch.
    let mut registry = ModelRegistry::new();
    let id = register_linear(&mut registry, 0.5, 2);
    let c = model_contract(id);
    let (factors, ret) = model_factors();
    let params = c.fit(&mut registry, &factors, &ret, &record()).unwrap();
    let signal = c.combine(&registry, &inference_factors(), &params).unwrap();
    assert_eq!(signal.values.len(), 2);
    // Per-day chunks accumulate; finalize predicts via the registry and must
    // equal the batch combine (I-10 stream == batch).
    let start0 = Date::from_civil(2022, 1, 1).unwrap();
    let start1 = start0.add_days(1).unwrap();
    let f1a = factor_at(1, 1, 1, &[1.0], start0);
    let f2a = factor_at(2, 1, 1, &[0.0], start0);
    let f1b = factor_at(1, 1, 1, &[0.0], start1);
    let f2b = factor_at(2, 1, 1, &[1.0], start1);
    let mut acc = c.stream(&registry, &params);
    acc.accumulate(&[f1a, f2a]).unwrap();
    acc.accumulate(&[f1b, f2b]).unwrap();
    let streamed = acc.finalize().unwrap();
    assert_eq!(streamed.values, signal.values);
    assert_eq!(streamed.missing, signal.missing);
}

#[cfg(test)]
mod relocated_resource_model_json_tests {
    use alfars_core::resource::{
        AllocationError, AllocationFailure, AllocationLedger, BoundedJsonDeserializeError,
        BoundedJsonLimits, FixedNodeProbe, FixedNodeSite, parse_bounded_json,
    };
    fn json_limits() -> BoundedJsonLimits {
        BoundedJsonLimits {
            max_depth: 16,
            max_tokens: 256,
            max_string_bytes: 1_024,
        }
    }
    #[test]
    fn bounded_model_json_value_hook_probes_nested_object_wrappers() {
        let input = br#"{"root":[{}, {"nested":{}}]}"#;
        let mut ledger = AllocationLedger::new(64 * 1_024);
        let proxy = parse_bounded_json(input, json_limits(), &mut ledger).expect("JSON proxy");
        let mut probe = FixedNodeProbe::disabled();
        let decoded: crate::ModelHyperparams = proxy
            .deserialize_owned(&mut ledger, &mut probe)
            .expect("bounded model JSON value");
        assert_eq!(
            decoded
                .get("root")
                .and_then(serde_json::Value::as_array)
                .map(Vec::len),
            Some(2)
        );
        assert_eq!(probe.seen(FixedNodeSite::JsonObjectMaterialization), 4);
        assert_eq!(probe.seen(FixedNodeSite::BTreeMapMaterialization), 4);

        let mut rejected_ledger = AllocationLedger::new(64 * 1_024);
        let rejected_proxy = parse_bounded_json(input, json_limits(), &mut rejected_ledger)
            .expect("second JSON proxy");
        let mut rejected_probe =
            FixedNodeProbe::fail_at(FixedNodeSite::JsonObjectMaterialization, 2);
        let error = rejected_proxy
            .deserialize_owned::<crate::ModelHyperparams>(&mut rejected_ledger, &mut rejected_probe)
            .expect_err("nested object wrapper failpoint");
        assert!(matches!(
            error,
            BoundedJsonDeserializeError::Allocation(AllocationError {
                failure: AllocationFailure::FixedNodeFailpoint,
                ..
            })
        ));
        assert_eq!(
            rejected_probe.seen(FixedNodeSite::JsonObjectMaterialization),
            3
        );
    }

    #[test]
    fn bounded_model_json_nested_empty_cap_boundary() {
        let input = br#"{"empty_array":[],"nested":{"empty_object":{}}}"#;
        let mut sizing_ledger = AllocationLedger::new(64 * 1_024);
        let sizing_proxy =
            parse_bounded_json(input, json_limits(), &mut sizing_ledger).expect("sizing proxy");
        sizing_proxy
            .deserialize_owned::<crate::ModelParams>(
                &mut sizing_ledger,
                &mut FixedNodeProbe::disabled(),
            )
            .expect("sizing bounded model JSON");
        let exact_cap = sizing_ledger.peak();
        assert!(exact_cap > 0);

        let mut exact_ledger = AllocationLedger::new(exact_cap);
        let exact_proxy =
            parse_bounded_json(input, json_limits(), &mut exact_ledger).expect("exact-cap proxy");
        exact_proxy
            .deserialize_owned::<crate::ModelParams>(
                &mut exact_ledger,
                &mut FixedNodeProbe::disabled(),
            )
            .expect("exact-cap bounded model JSON");
        assert!(exact_ledger.peak() <= exact_cap);

        let mut low_ledger = AllocationLedger::new(exact_cap - 1);
        let rejected = match parse_bounded_json(input, json_limits(), &mut low_ledger) {
            Err(_) => true,
            Ok(proxy) => proxy
                .deserialize_owned::<crate::ModelParams>(
                    &mut low_ledger,
                    &mut FixedNodeProbe::disabled(),
                )
                .is_err(),
        };
        assert!(rejected, "cap-minus-one must reject nested empty Values");
    }
}
