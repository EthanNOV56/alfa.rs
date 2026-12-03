use std::collections::BTreeMap;

use alfars::strat::{LgbmTrainingDecl, NATIVE_LGBM_PACKAGE_VERSION};

#[test]
fn strat_native_lightgbm_public_request_constructible() {
    let declaration = LgbmTrainingDecl::new(
        5,
        BTreeMap::from([
            ("objective".into(), "regression".into()),
            ("metric".into(), "l2".into()),
            ("boosting_type".into(), "gbdt".into()),
            ("num_leaves".into(), "31".into()),
            ("max_depth".into(), "6".into()),
            ("learning_rate".into(), "0.05".into()),
            ("n_estimators".into(), "100".into()),
            ("min_data_in_leaf".into(), "20".into()),
            ("feature_fraction".into(), "1.0".into()),
            ("bagging_fraction".into(), "1.0".into()),
            ("bagging_freq".into(), "0".into()),
            ("lambda_l1".into(), "0.0".into()),
            ("lambda_l2".into(), "0.0".into()),
            ("max_bin".into(), "255".into()),
            ("deterministic".into(), "true".into()),
            ("force_col_wise".into(), "true".into()),
        ]),
        17,
        1,
        32,
        4 * 1024 * 1024,
        32 * 1024 * 1024,
    )
    .unwrap();

    assert_eq!(declaration.package_version, NATIVE_LGBM_PACKAGE_VERSION);
    assert!(!declaration.producer_code_hash().is_empty());
}
