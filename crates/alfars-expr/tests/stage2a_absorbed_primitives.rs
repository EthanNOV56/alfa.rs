use std::sync::Arc;

use alfars_expr::kernels::cs::{
    CsStandardizeMode, CsWinsorizeMode, FwlRowBasis, MAD_NORMAL_SCALE, sorted_quantile,
    standardize_row_in_place, winsorize_row_in_place,
};
use alfars_expr::parser::{LabelFwdOpKind, parse_checked_label_expression, reject_label_only_ops};
use alfars_expr::{
    Expr, FactorError, Literal, OperatorRegistry, WarmupRequirements, parse_checked_expression,
    parse_checked_program,
};

// ---------------------------------------------------------------------------
// 1. Stateless CS Row Kernels (winsorize, FWL basis, standardize)
// ---------------------------------------------------------------------------

#[test]
fn stage2a_cs_winsorize_and_sorted_quantile_semantics() {
    assert!(sorted_quantile(&[], 0.5).is_nan());
    assert_eq!(sorted_quantile(&[42.0], 0.25), 42.0);
    assert_eq!(sorted_quantile(&[1.0, 2.0, 3.0, 4.0], 0.5), 2.5);
    assert!((MAD_NORMAL_SCALE - 1.4826).abs() < 1e-15);

    // MAD winsorization clamps extreme outlier and is a no-op when MAD == 0.
    let mut mad_vals = vec![1.0, 2.0, 3.0, 4.0, 100.0];
    winsorize_row_in_place(&mut mad_vals, CsWinsorizeMode::Mad(3.0));
    let expected_hi = 3.0 + 3.0 * MAD_NORMAL_SCALE * 1.0;
    assert!((mad_vals[4] - expected_hi).abs() < 1e-12);
    assert_eq!(mad_vals[0], 1.0);

    let mut mad_zero = vec![5.0, 5.0, 5.0, 5.0, 999.0];
    winsorize_row_in_place(&mut mad_zero, CsWinsorizeMode::Mad(3.0));
    assert_eq!(mad_zero[4], 999.0);

    // Sigma winsorization clamps outlier while leaving constant row untouched.
    let mut sig_vals: Vec<f64> = (0..25).map(|i| i as f64).collect();
    sig_vals[24] = 1000.0;
    winsorize_row_in_place(&mut sig_vals, CsWinsorizeMode::Sigma(3.0));
    assert!(sig_vals[24] < 700.0);
    assert!((sig_vals[12] - 12.0).abs() < 1e-12);

    // Quantile winsorization clamps to [q_lo, q_hi].
    let mut q_vals = vec![0.0, 10.0, 20.0, 30.0, 40.0];
    winsorize_row_in_place(&mut q_vals, CsWinsorizeMode::Quantile(0.25, 0.75));
    assert_eq!(q_vals, vec![10.0, 10.0, 20.0, 30.0, 30.0]);
}

#[test]
fn stage2a_cs_standardize_all_modes_and_collinear_micro_scale_guards() {
    // ZScore with relative floor & singleton_zero = true.
    let mut row = vec![1.0, 2.0, 3.0, f64::NAN, f64::INFINITY];
    standardize_row_in_place(
        &mut row,
        CsStandardizeMode::ZScore {
            relative_floor: Some(1e-12),
            singleton_zero: true,
        },
        None,
    );
    assert!((row[0] + 1.0).abs() < 1e-14);
    assert!(row[1].abs() < 1e-14);
    assert!((row[2] - 1.0).abs() < 1e-14);
    assert!(row[3].is_nan() && row[4].is_nan());

    // Singleton behavior: singleton_zero = true -> 0.0; singleton_zero = false -> NaN.
    let mut single_zero = vec![f64::NAN, 7.5];
    standardize_row_in_place(
        &mut single_zero,
        CsStandardizeMode::ZScore {
            relative_floor: None,
            singleton_zero: true,
        },
        None,
    );
    assert_eq!(single_zero[1], 0.0);

    let mut single_nan = vec![f64::NAN, 7.5];
    standardize_row_in_place(
        &mut single_nan,
        CsStandardizeMode::ZScore {
            relative_floor: None,
            singleton_zero: false,
        },
        None,
    );
    assert!(single_nan[1].is_nan());

    // Rank in [-0.5, 0.5] with ties and -0.0 canonicalization.
    let mut rank_row = vec![10.0, -0.0, 0.0, f64::NAN, -5.0];
    standardize_row_in_place(
        &mut rank_row,
        CsStandardizeMode::Rank {
            lo: -0.5,
            hi: 0.5,
            singleton_zero: true,
        },
        None,
    );
    assert!((rank_row[4] + 0.5).abs() < 1e-15);
    assert!(rank_row[1].abs() < 1e-15);
    assert_eq!(rank_row[1].to_bits(), rank_row[2].to_bits());
    assert!((rank_row[0] - 0.5).abs() < 1e-15);
    assert!(rank_row[3].is_nan());

    // RankGauss delegates to alfars_finmath::norm_inv_scalar and stays symmetric.
    let mut rg = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    standardize_row_in_place(
        &mut rg,
        CsStandardizeMode::RankGauss {
            singleton_zero: true,
        },
        None,
    );
    assert!(rg[2].abs() < 1e-14);
    assert!((rg[0] + rg[4]).abs() < 1e-14);
    assert!((rg[0] - alfars_finmath::norm_inv_scalar(0.1)).abs() < 1e-15);

    // Post-FWL collinearity guard via scale_override: 1e-16 noise collapses to 0.0,
    // while genuine 1e-15 micro-scale signal with y_scale = 5e-15 preserves dispersion.
    let mut noise = vec![1e-16, -2e-16, 0.5e-16, 0.5e-16];
    standardize_row_in_place(
        &mut noise,
        CsStandardizeMode::RankGauss {
            singleton_zero: true,
        },
        Some(10.0),
    );
    assert_eq!(noise, vec![0.0; 4]);

    let mut micro = vec![1e-15, 2e-15, 3e-15, 4e-15, 5e-15];
    standardize_row_in_place(
        &mut micro,
        CsStandardizeMode::RankGauss {
            singleton_zero: true,
        },
        Some(5e-15),
    );
    assert!(micro[4] > 0.8 && micro[0] < -0.8);
}

#[test]
fn stage2a_fwl_row_basis_weighted_orthogonality_singleton_drop_and_reuse() {
    // 10 assets: groups 0 (4), 1 (4), 2 (1 singleton -> dropped), None (1 -> dropped).
    let active_idx: Vec<usize> = (0..10).collect();
    let group_ids: Vec<Option<usize>> = vec![
        Some(0),
        Some(0),
        Some(0),
        Some(0),
        Some(1),
        Some(1),
        Some(1),
        Some(1),
        Some(2),
        None,
    ];
    let weights: Vec<f64> = (0..10).map(|i| 1.0 + 0.25 * (i as f64)).collect();
    let x1: Vec<f64> = (0..10).map(|i| (i as f64 + 1.0).ln()).collect();
    let x2: Vec<f64> = (0..10).map(|i| ((i as f64) - 4.5).powi(2)).collect();

    let basis = FwlRowBasis::build(
        &active_idx,
        Some(&group_ids),
        3,
        true,
        Some(&weights),
        &[&x1, &x2],
    );
    assert!(!basis.zero_dof());
    assert_eq!(basis.dropped_assets(), &[9, 8]);
    assert_eq!(basis.reg_assets(), &[0, 1, 2, 3, 4, 5, 6, 7]);

    // Factor 1: pure linear combination of group dummies + x1 + x2 -> residuals ~ 0.
    let f_collinear: Vec<f64> = (0..10)
        .map(|i| 2.0 * (group_ids[i].unwrap_or(0) as f64) + 1.5 * x1[i] - 0.3 * x2[i])
        .collect();
    let (res_col, y_scale_col) = basis.project(&f_collinear);
    assert!(y_scale_col > 1.0);
    for &r in &res_col {
        assert!(r.abs() < 1e-12, "collinear residual={r}");
    }

    // Factor 2 reusing the exact same basis: residual must be W-orthogonal to groups, x1, x2.
    let f_alpha: Vec<f64> = (0..10)
        .map(|i| 3.0 * (group_ids[i].unwrap_or(0) as f64) + x1[i] + ((i * 7 + 3) % 5) as f64)
        .collect();
    let (res_alpha, _) = basis.project(&f_alpha);
    for g in 0..2 {
        let w_sum: f64 = basis
            .reg_assets()
            .iter()
            .zip(&res_alpha)
            .filter(|&(&a, _)| group_ids[a] == Some(g))
            .map(|(&a, &r)| weights[a] * r)
            .sum();
        assert!(w_sum.abs() < 1e-11, "group {g} W-residual={w_sum}");
    }
    let w_dot_x1: f64 = basis
        .reg_assets()
        .iter()
        .zip(&res_alpha)
        .map(|(&a, &r)| weights[a] * x1[a] * r)
        .sum();
    let w_dot_x2: f64 = basis
        .reg_assets()
        .iter()
        .zip(&res_alpha)
        .map(|(&a, &r)| weights[a] * x2[a] * r)
        .sum();
    assert!(w_dot_x1.abs() < 1e-11, "x1 W-residual={w_dot_x1}");
    assert!(w_dot_x2.abs() < 1e-11, "x2 W-residual={w_dot_x2}");

    // Zero-DoF case: 3 assets, 1 intercept + 2 covariates -> m == n_params -> zero_dof = true.
    let small_basis = FwlRowBasis::build(&[0, 1, 2], None, 1, false, None, &[&x1, &x2]);
    assert!(small_basis.zero_dof());
    let (z_res, _) = small_basis.project(&[1.0, 2.0, 3.0]);
    assert_eq!(z_res, vec![0.0; 3]);
}

// ---------------------------------------------------------------------------
// 2. Registry-Driven AST Warmup Inference
// ---------------------------------------------------------------------------

#[test]
fn stage2a_warmup_requirements_finite_recursive_and_demanded_let() {
    let reg = OperatorRegistry::platform();

    let cases = [
        (
            "cs_rank(1d:close)",
            WarmupRequirements {
                minimum_observations: 1,
                all_available_history: false,
            },
        ),
        (
            "ts_delay(1d:close, 5)",
            WarmupRequirements {
                minimum_observations: 6,
                all_available_history: false,
            },
        ),
        (
            "ts_delta(1d:close, 3)",
            WarmupRequirements {
                minimum_observations: 4,
                all_available_history: false,
            },
        ),
        (
            "returns(1d:close)",
            WarmupRequirements {
                minimum_observations: 2,
                all_available_history: false,
            },
        ),
        (
            "returns(1d:close, 4)",
            WarmupRequirements {
                minimum_observations: 5,
                all_available_history: false,
            },
        ),
        (
            "ts_mean(ts_delay(1d:close, 5), 10)",
            WarmupRequirements {
                minimum_observations: 15,
                all_available_history: false,
            },
        ),
        (
            "ts_rsquare(1d:close, 5)",
            WarmupRequirements {
                minimum_observations: 5,
                all_available_history: false,
            },
        ),
        (
            "ts_rsquare(1d:close, 1d:open, 7)",
            WarmupRequirements {
                minimum_observations: 7,
                all_available_history: false,
            },
        ),
        (
            "cs_mean_abs_tscorr(1d:close, 20)",
            WarmupRequirements {
                minimum_observations: 20,
                all_available_history: false,
            },
        ),
        (
            "ekop_pin_mle(1d:buy, 1d:sell, 15)",
            WarmupRequirements {
                minimum_observations: 15,
                all_available_history: false,
            },
        ),
        // Recursive operators beyond the legacy 6-op hardcoded list:
        (
            "ffill(1d:close)",
            WarmupRequirements {
                minimum_observations: 1,
                all_available_history: true,
            },
        ),
        (
            "ts_expanding_mean(1d:close)",
            WarmupRequirements {
                minimum_observations: 1,
                all_available_history: true,
            },
        ),
        (
            "ts_ewm_var(ts_delay(1d:close, 2), 10)",
            WarmupRequirements {
                minimum_observations: 3,
                all_available_history: true,
            },
        ),
        (
            "volume_clock_vpin(1d:close, 1d:volume, 5, 10)",
            WarmupRequirements {
                minimum_observations: 1,
                all_available_history: true,
            },
        ),
        (
            "resample_calendar(1d:close, '1M', 'last', 0)",
            WarmupRequirements {
                minimum_observations: 1,
                all_available_history: true,
            },
        ),
        // Q1 and align expressions:
        (
            "align(ts_delay(1q:equity_parent_q, 4), asof_prev_quarter_v1, 1d)",
            WarmupRequirements {
                minimum_observations: 5,
                all_available_history: false,
            },
        ),
    ];

    for (src, expected) in cases {
        let checked = parse_checked_expression(src, &reg)
            .unwrap_or_else(|e| panic!("failed to parse {src}: {e:?}"));
        let got = checked
            .warmup_requirements(&reg)
            .unwrap_or_else(|e| panic!("warmup failed for {src}: {e:?}"));
        assert_eq!(got, expected, "mismatch for {src}");
    }

    // Undemanded Let binding containing recursive op must NOT taint warmup.
    let prog = parse_checked_program("unused = ema(1d:close, 10); ts_mean(1d:close, 4)", &reg)
        .expect("program parses");
    assert_eq!(
        prog.warmup_requirements(&reg).unwrap(),
        WarmupRequirements {
            minimum_observations: 4,
            all_available_history: false,
        }
    );
}

// ---------------------------------------------------------------------------
// 3. AST-Backed Non-Causal Label Guard & Parser
// ---------------------------------------------------------------------------

#[test]
fn stage2a_label_guard_and_ast_compiler_edge_cases() {
    let reg = OperatorRegistry::platform();

    // Standard causal entrypoints MUST remain 100% PIT-safe.
    for src in ["fwd_ret(close, 5)", "fwd_ret_c2c(close, 5)"] {
        assert!(matches!(
            parse_checked_expression(src, &reg),
            Err(FactorError::UnknownOperator { .. })
        ));
        assert!(matches!(
            parse_checked_program(src, &reg),
            Err(FactorError::UnknownOperator { .. })
        ));
        assert!(matches!(
            reject_label_only_ops(src),
            Err(FactorError::ContractViolation { .. })
        ));
    }

    // Comments, quoted strings, and non-call column identifiers MUST NOT false-trigger!
    for safe in [
        "cs_rank(close)",
        "# fwd_ret(close, 5)\ncs_rank(close)",
        "eq_str(symbol, \"fwd_ret(close, 5)\")",
        "eq_str(symbol, 'fwd_ret_c2c(open, 1)')",
        "fwd_ret + 1",
    ] {
        reject_label_only_ops(safe).unwrap_or_else(|e| panic!("false positive on {safe}: {e:?}"));
    }

    // Empty/whitespace/comment-only input rejected cleanly.
    for empty in ["", "   \n\t ", "# fwd_ret(close, 5)"] {
        assert!(matches!(
            reject_label_only_ops(empty),
            Err(FactorError::Parse { .. })
        ));
    }

    // Pure causal label expression -> 0 fwd nodes, 0 purge.
    let causal = parse_checked_label_expression("cs_rank(close)", &reg).unwrap();
    assert!(causal.fwd_nodes.is_empty());
    assert_eq!(causal.required_purge_sessions, 0);

    // Comment & string containing fwd_ret in label expression do not create fake nodes.
    let with_comment = parse_checked_label_expression(
        "# fwd_ret(open, 99)\ncs_rank_gauss(cs_neutralize(cs_winsorize_q(fwd_ret(vwap, 2 + 3), 0.01, 0.99), cs_rank(close)))",
        &reg,
    )
    .unwrap();
    assert_eq!(with_comment.fwd_nodes.len(), 1);
    assert_eq!(
        with_comment.fwd_nodes[0].placeholder,
        "__alfars_fwd_ret_0__"
    );
    assert_eq!(with_comment.fwd_nodes[0].kind, LabelFwdOpKind::Forward);
    assert_eq!(with_comment.fwd_nodes[0].horizon, 5);
    assert_eq!(with_comment.required_purge_sessions, 5);

    // Close-to-close settles at t -> required_purge_sessions == 0.
    let c2c = parse_checked_label_expression("fwd_ret_c2c(close, 5)", &reg).unwrap();
    assert_eq!(c2c.fwd_nodes.len(), 1);
    assert_eq!(c2c.fwd_nodes[0].kind, LabelFwdOpKind::CloseToClose);
    assert_eq!(c2c.fwd_nodes[0].horizon, 5);
    assert_eq!(c2c.required_purge_sessions, 0);

    // Multiple forward nodes preserve left-to-right ordering and take max settlement offset.
    let multi = parse_checked_label_expression(
        "cs_demean(fwd_ret(close, 5) - fwd_ret(open, 1) + fwd_ret_c2c(vwap, 10))",
        &reg,
    )
    .unwrap();
    assert_eq!(multi.fwd_nodes.len(), 3);
    assert_eq!(multi.fwd_nodes[0].placeholder, "__alfars_fwd_ret_0__");
    assert_eq!(multi.fwd_nodes[0].horizon, 5);
    assert_eq!(multi.fwd_nodes[1].placeholder, "__alfars_fwd_ret_1__");
    assert_eq!(multi.fwd_nodes[1].horizon, 1);
    assert_eq!(multi.fwd_nodes[2].placeholder, "__alfars_fwd_ret_2__");
    assert_eq!(multi.fwd_nodes[2].kind, LabelFwdOpKind::CloseToClose);
    assert_eq!(multi.required_purge_sessions, 5);

    // Invalid label constructs fail closed.
    for bad in [
        "fwd_ret(fwd_ret(close, 2), 3)",
        "fwd_ret(close)",
        "fwd_ret(close, 5, 1)",
        "fwd_ret(close, 0)",
        "fwd_ret(close, -1)",
        "fwd_ret(close, 1.5)",
    ] {
        assert!(
            matches!(
                parse_checked_label_expression(bad, &reg),
                Err(FactorError::ContractViolation { .. })
            ),
            "expected ContractViolation for {bad}"
        );
    }
}

// ---------------------------------------------------------------------------
// 4. Canonical Iterative Expr::render_source() Round-Trip
// ---------------------------------------------------------------------------

#[test]
fn stage2a_render_source_round_trip_all_variants_and_deep_stack_safety() {
    let reg = OperatorRegistry::platform();

    let expressions = [
        "1d:close",
        "ts_mean(1d:close, 5) + 2.5 * ts_std(1d:volume, 10)",
        "if(gt(1d:close, 0.0), neg(1d:open), null)",
        "not(and(true, false))",
        "vec_mean(vec(ret)) + vec_index(vec(ret), 2)",
        "align(1q:equity_parent_q, asof_prev_quarter_v1, 1d)",
        "group_by(1d:close, 1d:industry, 1w)",
        "ts_multi_ols_beta(1d:close, [1d:open, 1d:volume], 20, 1, 5, 1)",
        "cs_regbetas(1d:close, [1d:open, 1d:volume], 1, 30, 1)",
    ];
    for src in expressions {
        let orig = parse_checked_expression(src, &reg)
            .unwrap_or_else(|e| panic!("failed to parse {src}: {e:?}"));
        let rendered = orig.normalized().render_source();
        let reparsed = parse_checked_expression(&rendered, &reg)
            .unwrap_or_else(|e| panic!("failed to reparse {rendered:?} (from {src}): {e:?}"));
        assert_eq!(reparsed.canonical(), orig.canonical(), "src={src}");
        assert_eq!(reparsed.key(), orig.key(), "src={src}");
    }

    // Multi-binding SSA Let program round-trips with identical DAG canonical & FactorKey.
    let prog_src = "x = power(1d:close, 2); y = ts_mean(x, 3); add(y, y)";
    let prog = parse_checked_program(prog_src, &reg).unwrap();
    let rendered_prog = prog.normalized().render_source();
    let reparsed_prog = parse_checked_program(&rendered_prog, &reg)
        .unwrap_or_else(|e| panic!("failed to reparse program {rendered_prog:?}: {e:?}"));
    assert_eq!(reparsed_prog.canonical(), prog.canonical());
    assert_eq!(reparsed_prog.key(), prog.key());

    // Stack-safety check: deep chain on a 128 KiB thread stack never overflows.
    std::thread::Builder::new()
        .stack_size(128 * 1024)
        .spawn(|| {
            let mut expr = Expr::Literal(Literal::Integer(1));
            for _ in 0..5_000 {
                expr = Expr::Unary {
                    op: "abs".to_string(),
                    expr: Arc::new(expr),
                };
            }
            let rendered = expr.render_source();
            assert!(rendered.starts_with("abs(abs("));
            assert!(rendered.contains("abs(1))"));
            assert!(rendered.ends_with(")))"));
        })
        .unwrap()
        .join()
        .unwrap();
}
