//! Genuine published benchmark vectors with independent Decimal reference values.

use std::collections::BTreeMap;

use serde::Deserialize;

use super::{BenchmarkWeightSnapshot, PitSourceIdentity};
use crate::legacy::research::universe::{cell_f64, cell_str};
use crate::storage::sources::stable_instrument_id;
use crate::storage::sources::tushare::{hive, source::required_date_text};
use alfars_core::time::{Date, TradingDate};

#[derive(Deserialize)]
struct Golden {
    observed_at: String,
    index: String,
    revisions: Vec<Revision>,
    native_prior: Vec<NativePrior>,
}

#[derive(Deserialize)]
struct NativePrior {
    assets: Vec<u64>,
    raw_weights: Vec<f64>,
    unit_weights: Vec<f64>,
    trade_date: u64,
    context: crate::SecurityCodeHistorySnapshot,
    fingerprint: String,
}

#[derive(Deserialize)]
struct Revision {
    day: u64,
    rows: Vec<(String, f64, f64)>,
}

#[test]
#[ignore = "requires the genuine TuShare benchmark PIT observation"]
fn benchmark_published_weights_normalize_real() {
    let golden: Golden = serde_json::from_slice(
        &std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/golden/benchmark_normalization_tushare.json"
        ))
        .unwrap(),
    )
    .unwrap();
    let root = crate::testkit::require_tushare_root("benchmark_published_weights_normalize_real");
    let snapshot = hive::read_pit_as_of(
        &root.join("pit"),
        "index_weight",
        &hive::checkpoint_logical_path(&golden.index).unwrap(),
        &golden.observed_at,
    )
    .unwrap()
    .expect("genuine published observation");
    assert_eq!(snapshot.observed_at, golden.observed_at);
    let source = PitSourceIdentity::from_snapshot(
        format!("index_weight/checkpoint/{}.parquet", golden.index),
        &snapshot,
    )
    .unwrap();
    let mut published = BTreeMap::<u64, BTreeMap<u64, (String, f64)>>::new();
    for row in 0..snapshot.batch.num_rows() {
        assert_eq!(
            cell_str(&snapshot.batch, "index_code", row).unwrap(),
            golden.index
        );
        let text = required_date_text(&snapshot.batch, "trade_date", row).unwrap();
        let day = Date::from_civil(
            text[..4].parse().unwrap(),
            text[4..6].parse().unwrap(),
            text[6..].parse().unwrap(),
        )
        .unwrap()
        .days() as u64;
        let code = cell_str(&snapshot.batch, "con_code", row).unwrap();
        let raw = cell_f64(&snapshot.batch, "weight", row).unwrap();
        assert!(
            published
                .entry(day)
                .or_default()
                .insert(stable_instrument_id(&code).as_u64(), (code, raw))
                .is_none()
        );
    }
    assert_eq!(published.len(), 257);
    assert_eq!(golden.revisions.len(), published.len());
    let mut cells = 0;
    let mut maximum_error = 0.0_f64;
    for revision in &golden.revisions {
        let rows = published.remove(&revision.day).unwrap();
        assert_eq!(rows.len(), revision.rows.len());
        let keys = rows.keys().copied().collect::<Vec<_>>();
        let raw = rows.values().map(|(_, value)| *value).collect::<Vec<_>>();
        for ((code, value), (expected_code, expected_raw, _)) in rows.values().zip(&revision.rows) {
            assert_eq!(code, expected_code);
            assert_eq!(value.to_bits(), expected_raw.to_bits());
        }
        let make = |keys: Vec<u64>, raw: Vec<f64>, source: PitSourceIdentity| {
            BenchmarkWeightSnapshot::from_owner_rows(
                golden.index.clone(),
                golden.observed_at.clone(),
                keys,
                raw,
                TradingDate::from_days(revision.day),
                source,
                None,
            )
        };
        let owner = make(keys.clone(), raw.clone(), source.clone()).unwrap();
        assert!((owner.unit_weights().iter().sum::<f64>() - 1.0).abs() <= 1e-15);
        for (actual, (_, _, expected)) in owner.unit_weights().iter().zip(&revision.rows) {
            let error = (actual - expected).abs();
            maximum_error = maximum_error.max(error);
            assert!(error <= 1e-14, "day={} error={error}", revision.day);
            cells += 1;
        }
        // Invalid-input probes mutate genuine vectors; no market rows are invented.
        for invalid in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut broken = raw.clone();
            if invalid == 0.0 {
                broken.fill(0.0);
            } else {
                broken[0] = invalid;
            }
            assert!(make(keys.clone(), broken, source.clone()).is_err());
        }
        let mut duplicate = keys.clone();
        duplicate[1] = duplicate[0];
        assert!(make(duplicate, raw.clone(), source.clone()).is_err());
        let mut misordered = keys.clone();
        misordered.swap(0, 1);
        assert!(make(misordered, raw.clone(), source.clone()).is_err());
        let mut deleted = source.clone();
        deleted.deleted = true;
        assert!(make(keys, raw, deleted).is_err());
    }
    assert!(published.is_empty());
    assert_eq!(cells, 77_098);
    for prior in &golden.native_prior {
        let owner = BenchmarkWeightSnapshot::from_owner_rows(
            golden.index.clone(),
            crate::legacy::execution::account_market::compact_cutoff(
                prior.context.run_cutoff_micros(),
            )
            .unwrap(),
            prior.assets.clone(),
            prior.raw_weights.clone(),
            TradingDate::from_days(prior.trade_date),
            source.clone(),
            Some(prior.context.clone()),
        )
        .unwrap();
        assert_eq!(owner.fingerprint(), prior.fingerprint);
        assert_eq!(
            owner
                .unit_weights()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            prior
                .unit_weights
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
    }
    assert!(!golden.native_prior.is_empty());
    println!(
        "BENCHMARK_PRIOR bitwise_revisions={}",
        golden.native_prior.len()
    );
    println!(
        "BENCHMARK_NORMALIZATION revisions=257 cells={cells} max_decimal_error={maximum_error} malformed_rejected=true"
    );
}
