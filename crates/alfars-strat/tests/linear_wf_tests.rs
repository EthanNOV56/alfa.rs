use alfars_strat::{
    FeatureTransformKind, GramStats, ImputePolicy, LinearModelKind, LinearWfConfig, PrefixGrams,
    StratError, fit_linear_window, post_zscore_plane, project_bounded_simplex,
    transform_and_impute_cs_row, transform_cs_row_in_place,
};

#[test]
fn af047_equal_weight_and_fixed_weights_label_free() {
    assert_eq!(
        LinearModelKind::parse("equal_weight").unwrap(),
        LinearModelKind::EqualWeight
    );
    assert_eq!(LinearModelKind::EqualWeight.as_str(), "equal_weight");
    assert!(LinearModelKind::EqualWeight.is_label_free());
    assert!(!LinearModelKind::Ridge.is_label_free());
    let err = LinearModelKind::parse("unknown_model")
        .unwrap_err()
        .to_string();
    assert!(err.contains("equal_weight"), "err={err}");

    let empty_prefix = PrefixGrams::build(vec![GramStats::zeros(4); 5], 4);
    let cfg_eq = LinearWfConfig {
        model: LinearModelKind::EqualWeight,
        l1_normalize: true,
        ..Default::default()
    };
    let fit_eq = fit_linear_window(&empty_prefix, 0, 4, 0, &cfg_eq).unwrap();
    assert_eq!(fit_eq.intercept, 0.0);
    assert_eq!(fit_eq.coefficients, vec![0.25; 4]);
    assert_eq!(fit_eq.n_nonzero, 4);
    assert_eq!(fit_eq.training_samples, 0);

    // Works even with a zero-date prefix table!
    let zero_date_prefix = PrefixGrams::build(Vec::new(), 3);
    let fit_zero = fit_linear_window(&zero_date_prefix, 0, 0, 0, &cfg_eq).unwrap();
    assert_eq!(fit_zero.coefficients.len(), 3);
    for &w in &fit_zero.coefficients {
        assert!((w - 1.0 / 3.0).abs() < 1e-12);
    }

    // Fixed weights with normalization + upper bound projection.
    let cfg_fixed = LinearWfConfig {
        model: LinearModelKind::Lasso,
        l1_normalize: true,
        positive: true,
        fixed_weights: Some(vec![0.8, 0.1, 0.05, 0.05]),
        max_feature_weight: Some(0.40),
        ..Default::default()
    };
    let fit_fixed = fit_linear_window(&empty_prefix, 0, 4, 0, &cfg_fixed).unwrap();
    assert_eq!(fit_fixed.intercept, 0.0);
    assert!((fit_fixed.coefficients.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert!((fit_fixed.coefficients[0] - 0.40).abs() < 1e-12);
    for &w in &fit_fixed.coefficients {
        assert!((0.0..=0.40 + 1e-12).contains(&w));
    }

    // Mismatched fixed_weights length returns InvalidRequest.
    let cfg_bad_len = LinearWfConfig {
        model: LinearModelKind::EqualWeight,
        fixed_weights: Some(vec![0.5, 0.5]),
        ..Default::default()
    };
    assert!(matches!(
        fit_linear_window(&empty_prefix, 0, 4, 0, &cfg_bad_len),
        Err(StratError::InvalidRequest { .. })
    ));
}

#[test]
fn af056_bounded_simplex_projection_kkt_optimality() {
    let w = [0.90, 0.25, 0.05, -0.10, 0.02];
    let lo = 0.05;
    let hi = 0.35;
    let v = project_bounded_simplex(&w, lo, hi);

    let sum_v: f64 = v.iter().sum();
    assert!((sum_v - 1.0).abs() < 1e-12, "sum_v={sum_v}");
    for &vj in &v {
        assert!(vj >= lo - 1e-12 && vj <= hi + 1e-12, "vj={vj}");
    }

    let free_taus: Vec<f64> = w
        .iter()
        .zip(&v)
        .filter_map(|(&wj, &vj)| (vj > lo + 1e-9 && vj < hi - 1e-9).then_some(wj - vj))
        .collect();
    assert!(!free_taus.is_empty());
    let tau = free_taus[0];
    for &t in &free_taus {
        assert!((t - tau).abs() < 1e-10, "t={t}, tau={tau}");
    }
    for (&wj, &vj) in w.iter().zip(&v) {
        if vj >= hi - 1e-9 {
            assert!(wj - vj >= tau - 1e-10);
        }
        if vj <= lo + 1e-9 {
            assert!(wj - vj <= tau + 1e-10);
        }
    }

    // Also test hi = +inf (lower bound only).
    let v_lo_only = project_bounded_simplex(&[0.95, 0.01, 0.01, 0.03], 0.10, f64::INFINITY);
    assert!((v_lo_only.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    for &vj in &v_lo_only {
        assert!(vj >= 0.10 - 1e-12);
    }
}

#[test]
fn af056_infeasible_bounds_return_invalid_request() {
    let empty_prefix = PrefixGrams::build(vec![GramStats::zeros(4); 2], 4);

    let cfg_max_infeas = LinearWfConfig {
        model: LinearModelKind::EqualWeight,
        l1_normalize: true,
        max_feature_weight: Some(0.20), // 4 * 0.20 = 0.80 < 1.0
        ..Default::default()
    };
    assert!(matches!(
        fit_linear_window(&empty_prefix, 0, 1, 0, &cfg_max_infeas),
        Err(StratError::InvalidRequest { .. })
    ));

    let cfg_min_infeas = LinearWfConfig {
        model: LinearModelKind::EqualWeight,
        l1_normalize: true,
        min_feature_weight: Some(0.30), // 4 * 0.30 = 1.20 > 1.0
        ..Default::default()
    };
    assert!(matches!(
        fit_linear_window(&empty_prefix, 0, 1, 0, &cfg_min_infeas),
        Err(StratError::InvalidRequest { .. })
    ));

    let cfg_inverted = LinearWfConfig {
        model: LinearModelKind::EqualWeight,
        min_feature_weight: Some(0.50),
        max_feature_weight: Some(0.20),
        ..Default::default()
    };
    assert!(matches!(
        cfg_inverted.validate(),
        Err(StratError::InvalidRequest { .. })
    ));
}

#[test]
fn af056_lasso_winner_take_all_capped_and_signed_l1_preserved() {
    let p = 5;
    let mut per_day = Vec::new();
    for d in 0..10 {
        let mut g = GramStats::zeros(p);
        for r in 0..16 {
            let mut x = [0.0_f64; 5];
            for (j, xj) in x.iter_mut().enumerate().take(p) {
                *xj = if ((r >> j) & 1) == 1 { 1.0 } else { -1.0 };
            }
            let y = 3.0 * x[0]
                + 0.35 * x[1]
                + 0.15 * x[2]
                + 0.02 * x[3]
                + 0.01 * x[4]
                + (d as f64) * 1e-4;
            g.add_row(&x, y);
        }
        per_day.push(g);
    }
    let prefix = PrefixGrams::build(per_day, p);

    let cfg_uncapped = LinearWfConfig {
        model: LinearModelKind::Lasso,
        alpha: Some(0.05),
        positive: true,
        l1_normalize: true,
        ..Default::default()
    };
    let fit_uncapped = fit_linear_window(&prefix, 0, 9, 0, &cfg_uncapped).unwrap();
    assert!(fit_uncapped.coefficients[0] > 0.70);

    let cfg_capped = LinearWfConfig {
        model: LinearModelKind::Lasso,
        alpha: Some(0.05),
        positive: true,
        l1_normalize: true,
        min_feature_weight: Some(0.05),
        max_feature_weight: Some(0.35),
        ..Default::default()
    };
    let fit_capped = fit_linear_window(&prefix, 0, 9, 0, &cfg_capped).unwrap();
    assert!((fit_capped.coefficients.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert!((fit_capped.coefficients[0] - 0.35).abs() < 1e-12);
    for &wj in &fit_capped.coefficients {
        assert!((0.05 - 1e-12..=0.35 + 1e-12).contains(&wj), "wj={wj}");
    }
    assert!(fit_capped.coefficients[0] >= fit_capped.coefficients[1] - 1e-12);
    assert!(fit_capped.coefficients[1] >= fit_capped.coefficients[2] - 1e-12);

    // Signed weights with l1_normalize=true and positive=false: preserves signs and caps |w_j|.
    let cfg_signed = LinearWfConfig {
        model: LinearModelKind::EqualWeight,
        positive: false,
        l1_normalize: true,
        fixed_weights: Some(vec![-0.8, 0.1, -0.05, 0.03, 0.02]),
        max_feature_weight: Some(0.35),
        ..Default::default()
    };
    let fit_signed = fit_linear_window(&prefix, 0, 9, 0, &cfg_signed).unwrap();
    let l1_sum: f64 = fit_signed.coefficients.iter().map(|v| v.abs()).sum();
    assert!((l1_sum - 1.0).abs() < 1e-12, "l1_sum={l1_sum}");
    assert!(fit_signed.coefficients[0] < 0.0);
    assert!((fit_signed.coefficients[0].abs() - 0.35).abs() < 1e-12);
    assert!(fit_signed.coefficients[1] > 0.0);
    assert!(fit_signed.coefficients[2] < 0.0);

    // Non-normalized clamping mode.
    let cfg_clamp = LinearWfConfig {
        model: LinearModelKind::EqualWeight,
        positive: false,
        l1_normalize: false,
        fixed_weights: Some(vec![-0.8, 0.1, 0.5, 0.03, 0.02]),
        min_feature_weight: Some(-0.3),
        max_feature_weight: Some(0.3),
        ..Default::default()
    };
    let fit_clamp = fit_linear_window(&prefix, 0, 9, 0, &cfg_clamp).unwrap();
    assert_eq!(fit_clamp.coefficients, vec![-0.3, 0.1, 0.3, 0.03, 0.02]);

    // All-zero Lasso output (huge alpha) with bounded simplex falls back cleanly to uniform projection.
    let cfg_all_zero = LinearWfConfig {
        model: LinearModelKind::Lasso,
        alpha: Some(1000.0),
        positive: true,
        l1_normalize: true,
        min_feature_weight: Some(0.05),
        max_feature_weight: Some(0.35),
        ..Default::default()
    };
    let fit_zero = fit_linear_window(&prefix, 0, 9, 0, &cfg_all_zero).unwrap();
    assert!((fit_zero.coefficients.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    for &wj in &fit_zero.coefficients {
        assert!((wj - 0.20).abs() < 1e-12, "expected uniform 0.20, got {wj}");
    }

    // Non-finite fixed_weights rejected.
    let cfg_nan = LinearWfConfig {
        model: LinearModelKind::EqualWeight,
        fixed_weights: Some(vec![0.5, f64::NAN, 0.5, 0.0, 0.0]),
        ..Default::default()
    };
    assert!(matches!(
        cfg_nan.validate(),
        Err(StratError::InvalidRequest { .. })
    ));
}

/// Reference implementation mirroring `strat_linear_research::prepare_feature_matrix`
/// step-for-step to verify bit-identical parity.
fn reference_linear_wf_row(
    vals: &[f64],
    mask: Option<&[bool]>,
    transform: FeatureTransformKind,
    impute: ImputePolicy,
) -> Vec<f64> {
    let n = vals.len();
    let mut col_buf = vec![f64::NAN; n];
    for a in 0..n {
        let active = mask.is_none_or(|m| m[a]);
        col_buf[a] = if active && vals[a].is_finite() {
            vals[a]
        } else {
            f64::NAN
        };
    }
    transform_cs_row_in_place(&mut col_buf, transform);
    match impute {
        ImputePolicy::Zero => {
            for a in 0..n {
                let active = mask.is_none_or(|m| m[a]);
                if active && !col_buf[a].is_finite() {
                    col_buf[a] = 0.0;
                }
            }
        }
        ImputePolicy::Median => {
            let mut finite: Vec<f64> = col_buf.iter().copied().filter(|v| v.is_finite()).collect();
            let fill = if finite.is_empty() {
                0.0
            } else {
                finite.sort_by(f64::total_cmp);
                let mid = finite.len() / 2;
                if finite.len().is_multiple_of(2) {
                    0.5 * (finite[mid - 1] + finite[mid])
                } else {
                    finite[mid]
                }
            };
            for a in 0..n {
                let active = mask.is_none_or(|m| m[a]);
                if active && !col_buf[a].is_finite() {
                    col_buf[a] = fill;
                }
            }
        }
        ImputePolicy::Drop => {}
    }
    col_buf
}

fn assert_bit_identical(actual: &[f64], expected: &[f64], ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        if a.is_nan() && e.is_nan() {
            continue;
        }
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "{ctx}[{i}]: actual={a:?} ({:#x}) != expected={e:?} ({:#x})",
            a.to_bits(),
            e.to_bits()
        );
    }
}

#[test]
fn af095_af093_transform_and_impute_cs_row_bit_parity_all_modes() {
    type ParityCase<'a> = (&'a str, &'a [f64], Option<&'a [bool]>);
    let cases: &[ParityCase<'_>] = &[
        (
            "skewed_with_ties_nan_inf_and_mask",
            &[
                10.0,
                -0.0,
                2.0,
                2.0,
                f64::NAN,
                f64::INFINITY,
                100.0,
                -5.0,
                f64::NEG_INFINITY,
            ],
            Some(&[true, true, true, true, true, true, false, true, false]),
        ),
        (
            "unmasked_even_finite_count",
            &[1.0, 2.0, f64::NAN, 10.0, 100.0, f64::INFINITY],
            None,
        ),
        (
            "all_nan_active_with_masked_finite",
            &[f64::NAN, f64::NAN, 42.0, f64::INFINITY],
            Some(&[true, true, false, true]),
        ),
        (
            "single_finite_active",
            &[f64::NAN, 7.5, 99.0, f64::NAN],
            Some(&[true, true, false, false]),
        ),
        (
            "constant_cross_section",
            &[3.0, 3.0, 3.0, f64::NAN],
            Some(&[true, true, true, true]),
        ),
    ];

    let transforms = [
        FeatureTransformKind::None,
        FeatureTransformKind::CsRank,
        FeatureTransformKind::CsZScore,
        FeatureTransformKind::CsRankGauss,
    ];
    let imputes = [ImputePolicy::Zero, ImputePolicy::Median, ImputePolicy::Drop];

    for &(case_name, vals, mask) in cases {
        for &transform in &transforms {
            for &impute in &imputes {
                let actual = transform_and_impute_cs_row(vals, mask, transform, impute);
                let expected = reference_linear_wf_row(vals, mask, transform, impute);
                assert_bit_identical(
                    &actual,
                    &expected,
                    &format!("{case_name}/{transform:?}/{impute:?}"),
                );
                // Masked-out entries must ALWAYS remain NaN regardless of impute policy.
                if let Some(m) = mask {
                    for (i, &active) in m.iter().enumerate() {
                        if !active {
                            assert!(
                                actual[i].is_nan(),
                                "{case_name}/{transform:?}/{impute:?}[{i}]: masked-out cell must stay NaN, got {}",
                                actual[i]
                            );
                        }
                    }
                }
            }
        }
    }

    // Verify ddof=1 on CsZScore and exact ndtri((avg_rank - 0.5)/N) on CsRankGauss.
    let z = transform_and_impute_cs_row(
        &[1.0, 2.0, 3.0, f64::NAN],
        None,
        FeatureTransformKind::CsZScore,
        ImputePolicy::Zero,
    );
    assert!((z[0] - (-1.0)).abs() < 1e-14); // sample std of [1,2,3] with ddof=1 is 1.0
    assert!((z[1] - 0.0).abs() < 1e-14);
    assert!((z[2] - 1.0).abs() < 1e-14);
    assert_eq!(z[3], 0.0);

    // Skewed CsZScore with ImputePolicy::Median fills with median of transformed z-scores (not 0.0!).
    let z_med = transform_and_impute_cs_row(
        &[0.0, 0.0, 0.0, 100.0, f64::NAN],
        None,
        FeatureTransformKind::CsZScore,
        ImputePolicy::Median,
    );
    assert!(
        z_med[4] < -0.4,
        "median of skewed z-scores should be negative (equals z[0]), got {}",
        z_med[4]
    );
    assert_eq!(z_med[4].to_bits(), z_med[0].to_bits());

    // Confirm post_zscore_plane public export works and matches row-wise CsZScore.
    let mut plane = vec![1.0, 2.0, 3.0, 10.0, f64::NAN, 20.0];
    post_zscore_plane(&mut plane, 2, 3);
    assert_bit_identical(
        &plane[0..3],
        &transform_and_impute_cs_row(
            &[1.0, 2.0, 3.0],
            None,
            FeatureTransformKind::CsZScore,
            ImputePolicy::Drop,
        ),
        "post_zscore_plane row 0",
    );
    assert_bit_identical(
        &plane[3..6],
        &transform_and_impute_cs_row(
            &[10.0, f64::NAN, 20.0],
            None,
            FeatureTransformKind::CsZScore,
            ImputePolicy::Drop,
        ),
        "post_zscore_plane row 1",
    );
}
