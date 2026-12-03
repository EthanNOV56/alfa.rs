//! Regression evidence over the retained, genuinely admitted local-mining batch.
//!
//! This test reads existing owners only. It does not construct observations,
//! publish a batch, or call a provider. Full-leaf validation counts deliberately
//! remain distinct from bounded query transport and returned semantic rows.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use super::*;

const RETAINED_BATCH_ID: &str = "9d93f3139a83fff7804c2adaeb3c7119e43deb04eb6cd8f2b618d1308755bad9";

#[derive(Serialize)]
struct LookupMeasurement {
    elapsed_seconds: f64,
    matching_rows: usize,
    canonical_rows_sha256: String,
    counters: WarehouseQueryReadStats,
}

fn rows_sha256(rows: &[WarehouseRow]) -> String {
    hex_digest(Sha256::digest(serde_json::to_vec(rows).unwrap()).into())
}

fn measured_lookup(
    lookup: impl FnOnce() -> Result<Vec<WarehouseRow>, PersistenceError>,
) -> (Vec<WarehouseRow>, LookupMeasurement) {
    reset_warehouse_query_read_stats();
    let started = Instant::now();
    let rows = lookup().expect("lookup over retained genuine warehouse");
    let measurement = LookupMeasurement {
        elapsed_seconds: started.elapsed().as_secs_f64(),
        matching_rows: rows.len(),
        canonical_rows_sha256: rows_sha256(&rows),
        counters: warehouse_query_read_stats(),
    };
    (rows, measurement)
}

// This is the previous Lab helper's public-query traversal, including its
// two-match ambiguity cap and raw-page continuation behavior.
fn exhaustive_public_lookup(
    store: &FactorWarehouseStore,
    entity_kind: WarehouseEntityKind,
    entity_id: &str,
) -> Result<Vec<WarehouseRow>, PersistenceError> {
    let mut after = None;
    let mut matches = Vec::with_capacity(2);
    loop {
        let page = match store.rows(&WarehouseQuery {
            entity_kind: Some(entity_kind),
            entity_id: Some(entity_id.to_string()),
            subject_id: None,
            family_id: None,
            cohort_id: None,
            after,
            limit: 2,
        }) {
            Ok(page) => page,
            Err(PersistenceError::NotFound) if matches.is_empty() => return Ok(matches),
            Err(error) => return Err(error),
        };
        for row in page.rows {
            matches.push(row);
            if matches.len() > 1 {
                return Ok(matches);
            }
        }
        match page.next {
            Some(next) => after = Some(next),
            None => return Ok(matches),
        }
    }
}

fn assert_exact_query_bound(measurement: &LookupMeasurement) {
    assert!(measurement.matching_rows <= 2);
    assert_eq!(measurement.counters.generic_query_calls, 1);
    assert_eq!(measurement.counters.generic_query_requested_rows, 2);
    assert!(measurement.counters.generic_query_returned_rows <= 2);
    assert!(measurement.counters.datafusion_leaf_calls <= 2);
    assert!(measurement.counters.datafusion_leaf_returned_rows <= 2);
    // A request that straddles two leaves can request two then one entries.
    assert!(measurement.counters.datafusion_leaf_requested_rows <= 4);
}

#[test]
#[ignore = "requires the retained committed real-lake warehouse; run separately with a receipt path"]
fn local_mine_exact_identity_matches_retained_committed_batch() {
    let worktree = fs::canonicalize(env!("CARGO_MANIFEST_DIR")).unwrap();
    let config_path = std::env::var_os("ALFARS_LOCAL_MINE_WAREHOUSE_CONFIG")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            worktree
                .join("target/local-mine-python-final1/temp/local-mine-real0/factor-warehouse.toml")
        });
    let receipt_path = std::env::var_os("ALFARS_LOCAL_MINE_LOOKUP_RECEIPT")
        .map(PathBuf::from)
        .unwrap_or_else(|| worktree.join("target/local-mine-evidence/warehouse-exact-lookup.json"));
    assert!(
        fs::canonicalize(&config_path)
            .unwrap()
            .starts_with(&worktree)
    );
    assert!(
        fs::canonicalize(receipt_path.parent().unwrap())
            .unwrap()
            .starts_with(&worktree)
    );
    let config_bytes = fs::read(&config_path).unwrap();
    let mut shared: toml::Value =
        toml::from_str(std::str::from_utf8(&config_bytes).unwrap()).unwrap();
    let mut warehouse = shared
        .as_table_mut()
        .unwrap()
        .remove("factor_warehouse")
        .expect("retained warehouse declaration");
    warehouse.as_table_mut().unwrap().remove("research");
    let config: FactorWarehouseConfig = warehouse.try_into().unwrap();
    config.validate().unwrap();
    assert!(
        fs::canonicalize(&config.root)
            .unwrap()
            .starts_with(&worktree)
    );
    assert!(config.root.join("heads").is_dir());

    let store = FactorWarehouseStore::open(&config).unwrap();
    let view = store.committed_view().unwrap();
    let initial_head = view.head().clone();
    assert_eq!(initial_head.sequence, 1);
    let batch_id = initial_head.batch_id.as_ref().unwrap();
    assert_eq!(batch_id.as_str(), RETAINED_BATCH_ID);
    let batch = store.load_batch(batch_id).unwrap();
    assert_eq!(batch.rows.len(), 180);
    assert!(batch.expected_prior_namespace_head.is_none());
    batch.validate().unwrap();

    let mut by_identity = BTreeMap::<(WarehouseEntityKind, String), Vec<WarehouseRow>>::new();
    let mut counts_by_kind = BTreeMap::<WarehouseEntityKind, usize>::new();
    for row in &batch.rows {
        *counts_by_kind.entry(row.entity_kind).or_default() += 1;
        by_identity
            .entry((row.entity_kind, row.entity_id.clone()))
            .or_default()
            .push(row.clone());
    }
    let identities = by_identity.keys().cloned().collect::<Vec<_>>();
    assert!(identities.len() >= 3);
    let selected = BTreeSet::from([0, identities.len() / 2, identities.len() - 1]);
    let mut exact_records = Vec::with_capacity(identities.len());
    let mut representative_records = Vec::new();
    let mut exact_selected_returned = 0usize;
    let mut public_selected_returned = 0usize;

    for (ordinal, (kind, id)) in identities.iter().enumerate() {
        let expected = by_identity[&(*kind, id.clone())]
            .iter()
            .take(2)
            .cloned()
            .collect::<Vec<_>>();
        let (actual, exact) = measured_lookup(|| store.committed_entity_rows_exact(*kind, id));
        assert_eq!(
            actual, expected,
            "canonical committed identity {kind:?}/{id}"
        );
        assert_exact_query_bound(&exact);
        if selected.contains(&ordinal) {
            let (old_rows, old) = measured_lookup(|| exhaustive_public_lookup(&store, *kind, id));
            assert_eq!(old_rows, expected, "public identity {kind:?}/{id}");
            exact_selected_returned += exact.counters.generic_query_returned_rows;
            public_selected_returned += old.counters.generic_query_returned_rows;
            representative_records.push(serde_json::json!({
                "ordinal": ordinal,
                "entity_kind": kind,
                "entity_id": id,
                "expected_rows_sha256": rows_sha256(&expected),
                "exact": &exact,
                "old_public": old,
            }));
        }
        exact_records.push(serde_json::json!({
            "ordinal": ordinal,
            "entity_kind": kind,
            "entity_id": id,
            "canonical_match_count": by_identity[&(*kind, id.clone())].len(),
            "expected_rows_sha256": rows_sha256(&expected),
            "exact": exact,
        }));
    }
    assert!(public_selected_returned > exact_selected_returned);

    let actual_kinds = counts_by_kind.keys().copied().collect::<Vec<_>>();
    let mut misses = Vec::new();
    for ordinal in &selected {
        let (source_kind, id) = &identities[*ordinal];
        let different_kind = actual_kinds
            .iter()
            .copied()
            .find(|kind| kind != source_kind && !by_identity.contains_key(&(*kind, id.clone())))
            .expect("genuine identity absent from another observed entity kind");
        let (exact_rows, exact) =
            measured_lookup(|| store.committed_entity_rows_exact(different_kind, id));
        let (old_rows, old) =
            measured_lookup(|| exhaustive_public_lookup(&store, different_kind, id));
        assert!(exact_rows.is_empty());
        assert_eq!(exact_rows, old_rows);
        assert_exact_query_bound(&exact);
        misses.push(serde_json::json!({
            "source_ordinal": ordinal,
            "source_entity_kind": source_kind,
            "queried_entity_kind": different_kind,
            "genuine_entity_id": id,
            "exact": exact,
            "old_public": old,
        }));
    }

    let final_view = store.committed_view().unwrap();
    assert_eq!(final_view.head(), &initial_head);
    let final_batch = store.load_batch(batch_id).unwrap();
    assert_eq!(final_batch, batch);
    let receipt = serde_json::json!({
        "format_version": 1,
        "anchor_class": "regression/lower-bound over genuine committed real-lake observations",
        "warehouse_config": config_path,
        "warehouse_config_sha256": hex_digest(Sha256::digest(&config_bytes).into()),
        "warehouse_root": config.root,
        "head_before": initial_head,
        "head_after": final_view.head(),
        "committed_batches_before": 1,
        "committed_batches_after": 1,
        "canonical_row_count_before": batch.rows.len(),
        "canonical_row_count_after": final_batch.rows.len(),
        "canonical_rows_sha256": rows_sha256(&batch.rows),
        "canonical_counts_by_kind": counts_by_kind,
        "actual_identity_count": identities.len(),
        "ambiguity_limit": 2,
        "counter_semantics": {
            "generic_query_requested_rows": "sum of requested index entry limits, including possible nonmatching following-prefix entries",
            "generic_query_returned_rows": "index entries returned by the bounded transport before exact-identity filtering",
            "datafusion_leaf_requested_rows": "sum of per-leaf transport limits; not a physical read or integrity-validation count",
            "datafusion_leaf_returned_rows": "entries materialized by explicit DataFusion leaf queries",
            "validated_leaf_entries": "whole-leaf entries decoded for integrity validation; these are not bounded to two",
            "matching_rows": "semantic rows returned after exact identity filtering, capped at two",
        },
        "exact_lookups": exact_records,
        "selected_public_comparisons": representative_records,
        "actual_id_different_kind_misses": misses,
        "selected_exact_index_entries_returned": exact_selected_returned,
        "selected_public_index_entries_returned": public_selected_returned,
        "compiled_source_sha256": {
            "src/persistence/factor_warehouse.rs": hex_digest(Sha256::digest(include_bytes!("factor_warehouse.rs")).into()),
            "src/lab/factor_warehouse.rs": hex_digest(Sha256::digest(include_bytes!("../../alfars-lab/src/factor_warehouse.rs")).into()),
            "src/persistence/factor_warehouse_local_mine_tests.rs": hex_digest(Sha256::digest(include_bytes!("factor_warehouse_local_mine_tests.rs")).into()),
        },
        "financial_numerical_anchors": "Existing R/NIST/SciPy references remain the correctness anchors; this test does not replace them.",
        "native_linux_runtime_acceptance": "deferred",
    });
    let receipt_bytes = serde_json::to_vec_pretty(&receipt).unwrap();
    let mut output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&receipt_path)
        .expect("new receipt path inside this worktree");
    output.write_all(&receipt_bytes).unwrap();
    output.sync_all().unwrap();
    println!(
        "LOCAL_MINE_EXACT_LOOKUP identities={} rows={} batch={} head={} receipt_sha256={}",
        identities.len(),
        batch.rows.len(),
        batch.id,
        initial_head.sequence,
        hex_digest(Sha256::digest(&receipt_bytes).into()),
    );
}
