//! Genuine Data witnesses for storage and native construction, not strategy returns.
use super::super::{gbdt, gbdt_blocks};
use super::*;
use crate::{LgbmTrainingDecl, NATIVE_LGBM_PACKAGE_VERSION};
use alfars_core::time::Date;
use alfars_data::{FieldName, Master, SyncMode};
use std::collections::BTreeMap;
use std::path::PathBuf;

fn evidence() -> PathBuf {
    PathBuf::from(std::env::var_os("ALFARS_TEST_BOUNDED_TRAINING_DIR").unwrap())
}

fn declaration() -> LgbmTrainingDecl {
    LgbmTrainingDecl {
        cadence_days: 6,
        parameters: BTreeMap::from(
            [
                ("objective", "regression"),
                ("metric", "l2"),
                ("boosting_type", "gbdt"),
                ("num_leaves", "7"),
                ("max_depth", "3"),
                ("learning_rate", "0.05"),
                ("n_estimators", "8"),
                ("min_data_in_leaf", "20"),
                ("feature_fraction", "1.0"),
                ("bagging_fraction", "1.0"),
                ("bagging_freq", "0"),
                ("lambda_l1", "0.0"),
                ("lambda_l2", "0.0"),
                ("max_bin", "255"),
                ("deterministic", "true"),
                ("force_col_wise", "true"),
            ]
            .map(|(key, value)| (key.into(), value.into())),
        ),
        seed: 17,
        num_threads: 1,
        histogram_pool_size_mb: 32,
        package_version: NATIVE_LGBM_PACKAGE_VERSION.into(),
        producer_code_hash: "bounded-real-witness".into(),
        max_model_bytes_per_window: 4 * 1024 * 1024,
        max_artifact_series_bytes: 32 * 1024 * 1024,
    }
}

#[test]
#[ignore = "requires retained genuine CR-156 Data exports"]
fn strat_disk_features_real() {
    let root = evidence();
    let source = PathBuf::from(std::env::var_os("ALFARS_TEST_FITTED_REFERENCE_DIR").unwrap());
    let meta: serde_json::Value =
        serde_json::from_slice(&std::fs::read(source.join("metadata.json")).unwrap()).unwrap();
    let bytes =
        std::fs::read(source.join(meta["features"][0]["values_file"].as_str().unwrap())).unwrap();
    let values: Vec<_> = bytes
        .chunks_exact(8)
        .map(|v| f64::from_le_bytes(v.try_into().unwrap()))
        .collect();
    assert!(values.len() > FEATURE_BLOCK_ROWS && values.iter().any(|v| v.is_nan()));
    let mut columns = FeatureColumns::new(&root, values.len(), 1).unwrap();
    let owned_path = columns.directory.path().to_owned();
    assert!(columns.seal().is_err());
    assert!(
        columns
            .write_column(0, values[..values.len() - 1].iter().copied())
            .is_err()
    );
    columns.write_column(0, values.iter().copied()).unwrap();
    assert!(columns.read_column(0).is_err());
    columns.seal().unwrap();
    assert!(columns.write_column(0, values.iter().copied()).is_err());
    let mut peak_cells = 0;
    for start in (0..values.len()).step_by(FEATURE_BLOCK_ROWS) {
        let rows: Vec<_> = (start..(start + FEATURE_BLOCK_ROWS).min(values.len())).collect();
        let block = columns.read_rows(&rows).unwrap();
        peak_cells = peak_cells.max(block.len());
        assert!(
            block
                .iter()
                .zip(&values[start..])
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
    assert_eq!(peak_cells, FEATURE_BLOCK_ROWS);
    assert!(columns.read_rows(&[1, 0]).is_err());
    assert!(columns.read_rows(&[values.len()]).is_err());
    let sorted: Vec<_> = values
        .iter()
        .enumerate()
        .filter_map(|(i, v)| v.is_finite().then_some(i as u32))
        .collect();
    columns.write_order(0, &sorted).unwrap();
    assert_eq!(columns.read_order(0).unwrap(), sorted);
    columns.orders[0].as_ref().unwrap().0.set_len(1).unwrap();
    assert!(columns.read_order(0).is_err());
    columns.columns[0].as_ref().unwrap().set_len(1).unwrap();
    assert!(columns.read_rows(&[0]).is_err());
    drop(columns);
    assert!(!owned_path.exists());
    // Namespace faults use filesystem markers, never fabricated market rows.
    let sandbox = tempfile::tempdir_in(&root).unwrap();
    let owner_root = sandbox.path().join("owner");
    std::fs::create_dir(&owner_root).unwrap();
    let guarded = super::ScratchDirectory::new(&owner_root, super::SCRATCH_PREFIX)
        .expect("create guarded scratch dir"); // policy: allow-expect
    let child = guarded.path().to_owned();
    let displaced = sandbox.path().join("displaced");
    #[cfg(windows)]
    {
        assert!(std::fs::rename(&child, &displaced).is_err());
        assert!(std::fs::rename(&owner_root, &displaced).is_err());
        guarded.validate().unwrap();
        drop(guarded);
        assert!(!child.exists());
    }
    #[cfg(unix)]
    {
        std::fs::rename(&child, &displaced).unwrap();
        std::fs::create_dir(&child).unwrap();
        std::fs::write(child.join("foreign-marker"), b"filesystem ownership marker").unwrap();
        assert!(guarded.validate().is_err());
        assert!(guarded.anonymous_file().is_err());
        drop(guarded);
        assert!(child.join("foreign-marker").is_file());
        assert!(displaced.is_dir());
        let guarded = super::ScratchDirectory::new(&owner_root, super::SCRATCH_PREFIX)
            .expect("create guarded scratch dir"); // policy: allow-expect
        let moved_root = sandbox.path().join("moved-owner");
        std::fs::rename(&owner_root, &moved_root).unwrap();
        std::fs::create_dir(&owner_root).unwrap();
        std::fs::write(
            owner_root.join("foreign-root"),
            b"filesystem ownership marker",
        )
        .unwrap();
        assert!(guarded.validate().is_err());
        drop(guarded);
        assert!(owner_root.join("foreign-root").is_file());
    }
    println!(
        "DISK_REAL rows={} peak_cells={peak_cells} exact_bits=true cleanup=true",
        values.len()
    );
}

#[test]
#[ignore = "requires genuine TuShare lake; exercises more than 200000 distinct observed rows"]
fn strat_block_training_real() {
    let root = evidence();
    let anchor = "strat_block_training_real";
    let lake = alfars_data::legacy::research::universe::UniverseLake::from_root(
        alfars_data::testkit::require_tushare_root(anchor),
    );
    // This constructor witness uses genuine declared source symbols, not a
    // historical strategy roster. It does not grant survivorship-biased scores.
    let symbols = lake.axis().unwrap();
    let names: Vec<_> = symbols.iter().take(1000).map(String::as_str).collect();
    assert_eq!(names.len(), 1000);
    let mut fixture = alfars_data::testkit::tushare_daily_ohlc_symbols_window(
        anchor,
        Date::from_civil(2018, 1, 2).unwrap(),
        Date::from_civil(2019, 12, 31).unwrap(),
        &names,
    );
    let master = Master::new(&fixture.env.archive, &fixture.env.registry);
    let pool = fixture.env.pool(&master);
    fixture
        .env
        .feed
        .sync(
            &pool,
            &fixture.source,
            &fixture.table.1,
            SyncMode::FullBaseline,
            Some(fixture.window),
        )
        .unwrap();
    let fields = ["open", "high", "low", "close"].map(FieldName::new);
    let mut observations = Vec::new();
    for (date, instrument, values, missing) in pool.column_rows(&fixture.table.1) {
        let row: Vec<_> = fields
            .iter()
            .map(|name| {
                if missing.iter().any(|(field, _)| field == name) {
                    return f64::NAN;
                }
                values
                    .iter()
                    .find_map(|(field, value)| (field == name).then_some(*value))
                    .unwrap_or(f64::NAN)
            })
            .collect();
        if row[3].is_finite() && row[..3].iter().any(|v| v.is_finite()) {
            observations.push((
                date,
                instrument.as_u64(),
                [row[0], row[1], row[2]],
                row[3] as f32,
            ));
        }
    }
    drop((pool, master, fixture));
    observations.sort_by_key(|row| (row.0, row.1));
    assert!(
        observations
            .windows(2)
            .all(|pair| (pair[0].0, pair[0].1) < (pair[1].0, pair[1].1))
    );
    assert!(observations.len() > 200_000);
    let mut columns = FeatureColumns::new(&root, observations.len(), 3).unwrap();
    for feature in 0..3 {
        columns
            .write_column(feature, observations.iter().map(|row| row.2[feature]))
            .unwrap();
    }
    columns.seal().unwrap();
    let x: Vec<_> = observations.iter().flat_map(|row| row.2).collect();
    let y: Vec<_> = observations.iter().map(|row| row.3).collect();
    let rows: Vec<_> = (0..y.len()).collect();
    let parameters = declaration();
    gbdt_blocks::verify_native_error_cleanup(&columns, &rows[..512], &y[..512]);
    let allocated =
        gbdt_blocks::training_allocation(y.len(), 3, 32).unwrap() + x.len() * 8 + y.len() * 128;
    assert!(allocated < 1024 * 1024 * 1024);
    assert!(gbdt_blocks::training_allocation(usize::MAX, 3, 32).is_none());
    let bounded = gbdt_blocks::fit_columns(&parameters, &columns, &rows, &y, 0..y.len()).unwrap();
    let dense = gbdt::fit_predict(&parameters, &x, &y, &x, 3).unwrap();
    let error = dense
        .predictions
        .iter()
        .zip(&bounded.predictions)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(error <= 1e-12, "prediction error {error}");
    assert_eq!(dense.feature_importance, bounded.feature_importance);
    assert_eq!(dense.model_bytes, bounded.model_bytes);
    let mut tiny = parameters.clone();
    tiny.max_model_bytes_per_window = 1;
    assert!(gbdt_blocks::fit_columns(&tiny, &columns, &rows, &y, 0..1).is_err());
    assert!(gbdt_blocks::fit_columns(&parameters, &columns, &rows[..2], &[y[0]], 0..1).is_err());
    for (name, data) in [
        (
            "training.f64",
            x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        ),
        (
            "labels.f32",
            y.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ),
        (
            "native-predictions.f64",
            bounded
                .predictions
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        ),
    ] {
        std::fs::write(root.join(name), data).unwrap();
    }
    let sample = gbdt_blocks::sample_indices(y.len() as i32).unwrap();
    assert_eq!(sample.len(), 200_000);
    std::fs::write(
        root.join("sample-indices.i32"),
        sample
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let summary = serde_json::json!({"rows": y.len(), "features": 3, "native_dense_max_abs_error": error,
        "sample_rows": sample.len(), "logical_witness_bytes": allocated,
        "first_date": observations.first().unwrap().0.days(), "last_date": observations.last().unwrap().0.days(),
        "parameters": gbdt::native_parameters(&parameters).unwrap(), "feature_importance": bounded.feature_importance,
        "qualification": "Authentic raw TuShare OHLC constructor witness only; close label is numerical test input, not a predictive strategy or return claim."});
    std::fs::write(
        root.join("native-summary.json"),
        serde_json::to_vec_pretty(&summary).unwrap(),
    )
    .unwrap();
    println!("BLOCK_TRAINING_REAL {summary}");
}
