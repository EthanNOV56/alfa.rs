use std::collections::BTreeMap;

use alfars_strat::{FittedLgbmPredictor, ResearchLgbmParams, StratError, fit_predict_research};

#[test]
fn af105_subsample_without_bagging_freq_auto_enables_bagging_freq_1() {
    let mut params = ResearchLgbmParams::defaults(20);
    params
        .apply_overrides(&BTreeMap::from([("subsample".into(), "0.8".into())]))
        .unwrap();
    assert_eq!(params.bagging_fraction, 0.8);
    assert_eq!(params.bagging_freq, 1);
    assert_eq!(params.to_json()["bagging_fraction"], 0.8);
    assert_eq!(params.to_json()["bagging_freq"], 1);

    let mut params_canonical = ResearchLgbmParams::defaults(20);
    params_canonical
        .apply_overrides(&BTreeMap::from([(
            "bagging_fraction".into(),
            "0.75".into(),
        )]))
        .unwrap();
    assert_eq!(params_canonical.bagging_fraction, 0.75);
    assert_eq!(params_canonical.bagging_freq, 1);
}

#[test]
fn af105_explicit_bagging_freq_and_subsample_freq_respected() {
    let mut params_5 = ResearchLgbmParams::defaults(20);
    params_5
        .apply_overrides(&BTreeMap::from([
            ("bagging_fraction".into(), "0.7".into()),
            ("bagging_freq".into(), "5".into()),
        ]))
        .unwrap();
    assert_eq!(params_5.bagging_fraction, 0.7);
    assert_eq!(params_5.bagging_freq, 5);

    let mut params_zero_alias = ResearchLgbmParams::defaults(20);
    params_zero_alias
        .apply_overrides(&BTreeMap::from([
            ("subsample".into(), "0.8".into()),
            ("subsample_freq".into(), "0".into()),
        ]))
        .unwrap();
    assert_eq!(params_zero_alias.bagging_fraction, 0.8);
    assert_eq!(params_zero_alias.bagging_freq, 0);

    let mut params_zero_canonical = ResearchLgbmParams::defaults(20);
    params_zero_canonical
        .apply_overrides(&BTreeMap::from([
            ("bagging_fraction".into(), "0.8".into()),
            ("bagging_freq".into(), "0".into()),
        ]))
        .unwrap();
    assert_eq!(params_zero_canonical.bagging_fraction, 0.8);
    assert_eq!(params_zero_canonical.bagging_freq, 0);
}

#[test]
fn af105_subsample_1_or_unset_keeps_bagging_freq_0() {
    let mut params_one = ResearchLgbmParams::defaults(20);
    params_one
        .apply_overrides(&BTreeMap::from([("subsample".into(), "1.0".into())]))
        .unwrap();
    assert_eq!(params_one.bagging_fraction, 1.0);
    assert_eq!(params_one.bagging_freq, 0);

    let mut params_unset = ResearchLgbmParams::defaults(20);
    params_unset.apply_overrides(&BTreeMap::new()).unwrap();
    assert_eq!(params_unset.bagging_fraction, 1.0);
    assert_eq!(params_unset.bagging_freq, 0);

    let mut params_invalid = ResearchLgbmParams::defaults(20);
    assert!(matches!(
        params_invalid.apply_overrides(&BTreeMap::from([("subsample".into(), "0.0".into())])),
        Err(StratError::InvalidRequest { .. })
    ));
}

#[test]
fn af133_multiclass_three_class_training_prediction_and_label_mapping() {
    // Synthetic 3-class separable dataset:
    //   x0 < -0.5 -> class 0 (-1), |x0| <= 0.5 -> class 1 (0), x0 > 0.5 -> class 2 (+1)
    let n_train = 180;
    let mut train_x = Vec::with_capacity(n_train * 2);
    let mut labels_012 = Vec::with_capacity(n_train);
    let mut labels_m101 = Vec::with_capacity(n_train);
    for i in 0..n_train {
        let x0 = -1.5 + 3.0 * (i as f64) / ((n_train - 1) as f64);
        let x1 = ((i * 7) % 13) as f64 / 13.0;
        train_x.push(x0);
        train_x.push(x1);
        let cls = if x0 < -0.5 {
            0_i32
        } else if x0 <= 0.5 {
            1_i32
        } else {
            2_i32
        };
        labels_012.push(cls as f32);
        labels_m101.push((cls - 1) as f32);
    }
    let inf_x = [-1.2, 0.5, 0.0, 0.5, 1.2, 0.5];

    let mut params = ResearchLgbmParams::defaults(25);
    params.include_model_text = true;
    params
        .apply_overrides(&BTreeMap::from([
            ("objective".into(), "multiclass".into()),
            ("num_class".into(), "3".into()),
            ("learning_rate".into(), "0.1".into()),
            ("min_data_in_leaf".into(), "10".into()),
        ]))
        .unwrap();
    assert_eq!(params.metric, "multi_logloss");
    assert_eq!(params.num_class, Some(3));
    assert_eq!(params.to_json()["num_class"], 3);

    let fit_012 =
        fit_predict_research(&params, &train_x, &labels_012, &inf_x, Some(&inf_x), 2).unwrap();
    let fit_m101 =
        fit_predict_research(&params, &train_x, &labels_m101, &inf_x, Some(&inf_x), 2).unwrap();

    assert_eq!(fit_012.predictions.len(), 3);
    assert_eq!(fit_m101.predictions.len(), 3);
    // {-1, 0, +1} mapping must produce bit-identical predictions to {0, 1, 2}.
    for i in 0..3 {
        assert_eq!(
            fit_012.predictions[i].to_bits(),
            fit_m101.predictions[i].to_bits()
        );
        assert!(
            (-1.0..=1.0).contains(&fit_012.predictions[i]),
            "reduced scalar P(2)-P(0) must be in [-1, 1], got {}",
            fit_012.predictions[i]
        );
    }
    assert!(fit_012.predictions[0] < -0.5);
    assert!(fit_012.predictions[1].abs() < 0.4);
    assert!(fit_012.predictions[2] > 0.5);

    // Restored FittedLgbmPredictor produces bit-exact reduced scalar predictions.
    let restored = FittedLgbmPredictor::new(fit_012.model_text.as_bytes(), 2).unwrap();
    let restored_preds = restored.predict(&inf_x).unwrap();
    for i in 0..3 {
        assert_eq!(
            restored_preds[i].to_bits(),
            fit_012.predictions[i].to_bits()
        );
    }

    // Explicit metric override is preserved.
    let mut custom_metric = ResearchLgbmParams::defaults(10);
    custom_metric
        .apply_overrides(&BTreeMap::from([
            ("objective".into(), "multiclass".into()),
            ("num_class".into(), "3".into()),
            ("metric".into(), "multi_error".into()),
        ]))
        .unwrap();
    assert_eq!(custom_metric.metric, "multi_error");

    // Validation guards: non-integer labels, missing num_class, num_class < 3 rejected.
    let bad_labels = vec![0.5_f32; n_train];
    assert!(fit_predict_research(&params, &train_x, &bad_labels, &inf_x, None, 2).is_err());

    let mut missing_k = ResearchLgbmParams::defaults(10);
    assert!(
        missing_k
            .apply_overrides(&BTreeMap::from([("objective".into(), "multiclass".into())]))
            .is_err()
    );
    let mut small_k = ResearchLgbmParams::defaults(10);
    assert!(
        small_k
            .apply_overrides(&BTreeMap::from([
                ("objective".into(), "multiclass".into()),
                ("num_class".into(), "2".into()),
            ]))
            .is_err()
    );
}

#[test]
fn af133_monotone_constraints_enforced_strictly() {
    let n_train = 240;
    let mut train_x = Vec::with_capacity(n_train * 2);
    let mut labels = Vec::with_capacity(n_train);
    for i in 0..n_train {
        let x0 = -2.0 + 4.0 * ((i % 24) as f64) / 23.0;
        let x1 = -2.0 + 4.0 * ((i / 24) as f64) / 9.0;
        let y = (3.0 * x0).sin() + 0.5 * x0 + (2.5 * x1).cos() - 0.4 * x1;
        train_x.push(x0);
        train_x.push(x1);
        labels.push(y as f32);
    }

    let n_grid = 41usize;
    let mut sweep_x0 = Vec::with_capacity(n_grid * 2);
    let mut sweep_x1 = Vec::with_capacity(n_grid * 2);
    for g in 0..n_grid {
        let v = -2.0 + 4.0 * (g as f64) / ((n_grid - 1) as f64);
        sweep_x0.push(v);
        sweep_x0.push(0.0);
        sweep_x1.push(0.0);
        sweep_x1.push(v);
    }

    let mut params = ResearchLgbmParams::defaults(40);
    params
        .apply_overrides(&BTreeMap::from([
            ("learning_rate".into(), "0.1".into()),
            ("min_data_in_leaf".into(), "10".into()),
            ("monotone_constraints".into(), "1,-1".into()),
        ]))
        .unwrap();
    assert_eq!(params.monotone_constraints, Some(vec![1, -1]));
    assert_eq!(
        params.to_json()["monotone_constraints"],
        serde_json::json!([1, -1])
    );

    let fit =
        fit_predict_research(&params, &train_x, &labels, &sweep_x0, Some(&sweep_x1), 2).unwrap();
    let preds_x0 = &fit.predictions;
    let preds_x1 = fit.fitted_predictions.as_ref().unwrap();

    for g in 0..(n_grid - 1) {
        assert!(
            preds_x0[g + 1] >= preds_x0[g] - 1e-12,
            "monotone +1 violated at step {g}: {} -> {}",
            preds_x0[g],
            preds_x0[g + 1]
        );
        assert!(
            preds_x1[g + 1] <= preds_x1[g] + 1e-12,
            "monotone -1 violated at step {g}: {} -> {}",
            preds_x1[g],
            preds_x1[g + 1]
        );
    }
    assert!(preds_x0[n_grid - 1] > preds_x0[0] + 0.1);
    assert!(preds_x1[n_grid - 1] < preds_x1[0] - 0.1);

    // Mismatched feature_count rejected.
    assert!(
        fit_predict_research(
            &params,
            &train_x[..n_train],
            &labels,
            &sweep_x0[..n_grid],
            None,
            1
        )
        .is_err()
    );
    // Out-of-range constraint value rejected.
    let mut bad_mc = ResearchLgbmParams::defaults(10);
    assert!(
        bad_mc
            .apply_overrides(&BTreeMap::from([(
                "monotone_constraints".into(),
                "2,0".into()
            )]))
            .is_err()
    );
}
