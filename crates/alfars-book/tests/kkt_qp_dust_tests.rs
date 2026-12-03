use alfars_book::{
    KktSolveParams, ResearchQpCovariance, ResearchQpMode, ResearchQpProblem, solve_kkt_section,
    solve_l1_capped_simplex, solve_research_qp,
};

#[test]
fn kkt_af059_25_asset_10_day_signal_flip_zero_dust_and_turnover_bound() {
    let n = 25;
    let lb = vec![0.0; n];
    let ub = vec![0.08; n];
    let mut h_prev = vec![1.0 / (n as f64); n];

    let mut state = 0xAF059u64;
    let mut next_f = || -> f64 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64) / ((1u64 << 53) as f64)
    };

    for day in 0..10 {
        let alpha: Vec<f64> = (0..n)
            .map(|i| {
                let base = if (i + day) % 2 == 0 { 1.8 } else { -1.5 };
                let ramp = ((i as f64) - 12.0) * if day % 2 == 0 { 0.18 } else { -0.18 };
                base + ramp + (next_f() - 0.5) * 0.4
            })
            .collect();

        let h = solve_kkt_section(
            &alpha,
            &h_prev,
            &lb,
            &ub,
            None,
            &KktSolveParams {
                gamma: 4.0,
                lam_tc: 0.2,
                max_group_weight: None,
                max_turnover_1way: Some(0.20),
                min_pos_weight: 0.04,
                target_sum: 1.0,
            },
        )
        .unwrap();

        let sum_w: f64 = h.iter().sum();
        assert!(
            (sum_w - 1.0).abs() <= 1e-4,
            "day {day}: sum_w={sum_w} drifted from 1.0"
        );
        let to_1way: f64 = 0.5
            * h.iter()
                .zip(&h_prev)
                .map(|(a, b)| (a - b).abs())
                .sum::<f64>();
        assert!(
            to_1way <= 0.20 + 1e-4,
            "day {day}: to_1way={to_1way} exceeded 0.20"
        );
        let mut min_nz = f64::INFINITY;
        for (i, &w) in h.iter().enumerate() {
            assert!(
                (-1e-9..=0.08 + 1e-6).contains(&w),
                "day {day} asset {i}: w={w}"
            );
            if w > 1e-9 {
                min_nz = min_nz.min(w);
            }
        }
        assert!(
            min_nz >= 0.04 - 1e-6,
            "day {day}: dust detected! min_nz={min_nz}, weights={h:?}"
        );
        h_prev = h;
    }
}

#[test]
fn kkt_af059_hard_incumbent_turnover_and_group_cap_with_forced_exits() {
    // Stress case: forced exits (ub=0) + tight turnover + group cap + min_pos_weight.
    let n = 25;
    let group_ids: Vec<i64> = (0..n).map(|i| (i / 5) as i64).collect();
    let lb = vec![0.0; n];
    let mut ub = vec![0.08; n];
    let mut h_prev = vec![0.0; n];
    for w in h_prev.iter_mut().take(13) {
        *w = 1.0 / 13.0;
    }
    // Force exit on asset 0 (delisted/suspended-exit)
    ub[0] = 0.0;
    // Flip signal strongly toward assets 13..25
    let alpha: Vec<f64> = (0..n)
        .map(|i| {
            if i < 13 {
                -2.0
            } else {
                2.0 + (i as f64) * 0.05
            }
        })
        .collect();

    let h = solve_kkt_section(
        &alpha,
        &h_prev,
        &lb,
        &ub,
        Some(&group_ids),
        &KktSolveParams {
            gamma: 4.0,
            lam_tc: 0.2,
            max_group_weight: Some(0.35),
            max_turnover_1way: Some(0.20),
            min_pos_weight: 0.04,
            target_sum: 1.0,
        },
    )
    .unwrap();

    assert_eq!(h[0], 0.0);
    let sum_w: f64 = h.iter().sum();
    assert!((sum_w - 1.0).abs() <= 1e-4, "sum_w={sum_w}");
    let to_1way: f64 = 0.5
        * h.iter()
            .zip(&h_prev)
            .map(|(a, b)| (a - b).abs())
            .sum::<f64>();
    assert!(to_1way <= 0.20 + 1e-4, "to_1way={to_1way}");
    let min_nz = h
        .iter()
        .copied()
        .filter(|&w| w > 1e-9)
        .fold(f64::INFINITY, f64::min);
    assert!(min_nz >= 0.04 - 1e-6, "min_nz={min_nz}");
}

#[test]
fn kkt_af042_target_sum_zero_and_half_vol_overlay() {
    let n = 25;
    let alpha: Vec<f64> = (0..n).map(|i| (i as f64 - 12.0) * 0.2).collect();
    let h_prev = vec![1.0 / (n as f64); n];
    let lb = vec![0.0; n];
    let ub = vec![0.08; n];

    let h_cash = solve_kkt_section(
        &alpha,
        &h_prev,
        &lb,
        &ub,
        None,
        &KktSolveParams {
            gamma: 4.0,
            lam_tc: 0.2,
            max_group_weight: None,
            max_turnover_1way: Some(0.20),
            min_pos_weight: 0.04,
            target_sum: 0.0,
        },
    )
    .unwrap();
    assert_eq!(h_cash, vec![0.0; n]);

    let h_half = solve_kkt_section(
        &alpha,
        &h_prev,
        &lb,
        &ub,
        None,
        &KktSolveParams {
            gamma: 4.0,
            lam_tc: 0.2,
            max_group_weight: None,
            max_turnover_1way: Some(0.30),
            min_pos_weight: 0.04,
            target_sum: 0.5,
        },
    )
    .unwrap();
    let sum_half: f64 = h_half.iter().sum();
    assert!((sum_half - 0.5).abs() <= 1e-4, "sum_half={sum_half}");
    let min_nz = h_half
        .iter()
        .copied()
        .filter(|&w| w > 1e-9)
        .fold(f64::INFINITY, f64::min);
    assert!(min_nz >= 0.04 - 1e-6, "min_nz={min_nz}");
}

#[test]
fn qp_af059_25_asset_10_day_signal_flip_zero_dust_and_turnover_bound() {
    let n = 25;
    let lb = vec![0.0; n];
    let ub = vec![0.08; n];
    let mut h_prev = vec![1.0 / (n as f64); n];

    let mut state = 0xAF059u64;
    let mut next_f = || -> f64 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64) / ((1u64 << 53) as f64)
    };

    for day in 0..10 {
        let alpha: Vec<f64> = (0..n)
            .map(|i| {
                let base = if (i + day) % 2 == 0 { 1.8 } else { -1.5 };
                let ramp = ((i as f64) - 12.0) * if day % 2 == 0 { 0.18 } else { -0.18 };
                base + ramp + (next_f() - 0.5) * 0.4
            })
            .collect();

        let sol = solve_research_qp(&ResearchQpProblem {
            mode: ResearchQpMode::LongOnly,
            alpha: &alpha,
            h_prev: &h_prev,
            lb: &lb,
            ub: &ub,
            covariance: ResearchQpCovariance::None,
            risk_aversion: 0.0,
            regularization_l2: 4.0,
            turnover_l1: 0.2,
            turnover_l2: 0.0,
            max_turnover_1way: Some(0.20),
            min_pos_weight: 0.04,
            target_sum: 1.0,
            gross_limit: None,
            group_ids: None,
            group_neutral: false,
            max_group_weight: None,
            styles: None,
            n_styles: 0,
            style_neutral: false,
            style_bounds: None,
            benchmark_weights: None,
            solver_tol: 1e-8,
            solver_max_iter: 200,
            ..ResearchQpProblem::default()
        })
        .unwrap();

        let sum_w: f64 = sol.weights.iter().sum();
        assert!(
            (sum_w - 1.0).abs() <= 1e-4,
            "QP day {day}: sum_w={sum_w} drifted from 1.0"
        );
        let to_1way: f64 = 0.5
            * sol
                .weights
                .iter()
                .zip(&h_prev)
                .map(|(a, b)| (a - b).abs())
                .sum::<f64>();
        assert!(
            to_1way <= 0.20 + 1e-4,
            "QP day {day}: to_1way={to_1way} exceeded 0.20"
        );
        let mut min_nz = f64::INFINITY;
        for (i, &w) in sol.weights.iter().enumerate() {
            assert!(
                (-1e-9..=0.08 + 1e-6).contains(&w),
                "QP day {day} asset {i}: w={w}"
            );
            if w > 1e-9 {
                min_nz = min_nz.min(w);
            }
        }
        assert!(
            min_nz >= 0.04 - 1e-6,
            "QP day {day}: dust detected! min_nz={min_nz}, weights={:?}",
            sol.weights
        );
        h_prev = sol.weights;
    }
}

#[test]
fn qp_af042_target_sum_zero_and_half() {
    let n = 25;
    let alpha: Vec<f64> = (0..n).map(|i| (i as f64 - 12.0) * 0.2).collect();
    let h_prev = vec![1.0 / (n as f64); n];
    let lb = vec![0.0; n];
    let ub = vec![0.08; n];

    let sol_cash = solve_research_qp(&ResearchQpProblem {
        mode: ResearchQpMode::LongOnly,
        alpha: &alpha,
        h_prev: &h_prev,
        lb: &lb,
        ub: &ub,
        covariance: ResearchQpCovariance::None,
        risk_aversion: 0.0,
        regularization_l2: 4.0,
        turnover_l1: 0.2,
        turnover_l2: 0.0,
        max_turnover_1way: Some(0.20),
        min_pos_weight: 0.04,
        target_sum: 0.0,
        gross_limit: None,
        group_ids: None,
        group_neutral: false,
        max_group_weight: None,
        styles: None,
        n_styles: 0,
        style_neutral: false,
        style_bounds: None,
        benchmark_weights: None,
        solver_tol: 1e-8,
        solver_max_iter: 200,
        ..ResearchQpProblem::default()
    })
    .unwrap();
    assert_eq!(sol_cash.weights, vec![0.0; n]);

    let sol_half = solve_research_qp(&ResearchQpProblem {
        mode: ResearchQpMode::LongOnly,
        alpha: &alpha,
        h_prev: &h_prev,
        lb: &lb,
        ub: &ub,
        covariance: ResearchQpCovariance::None,
        risk_aversion: 0.0,
        regularization_l2: 4.0,
        turnover_l1: 0.2,
        turnover_l2: 0.0,
        max_turnover_1way: Some(0.30),
        min_pos_weight: 0.04,
        target_sum: 0.5,
        gross_limit: None,
        group_ids: None,
        group_neutral: false,
        max_group_weight: None,
        styles: None,
        n_styles: 0,
        style_neutral: false,
        style_bounds: None,
        benchmark_weights: None,
        solver_tol: 1e-8,
        solver_max_iter: 200,
        ..ResearchQpProblem::default()
    })
    .unwrap();
    let sum_half: f64 = sol_half.weights.iter().sum();
    assert!((sum_half - 0.5).abs() <= 1e-4, "sum_half={sum_half}");
    let min_nz = sol_half
        .weights
        .iter()
        .copied()
        .filter(|&w| w > 1e-9)
        .fold(f64::INFINITY, f64::min);
    assert!(min_nz >= 0.04 - 1e-6, "min_nz={min_nz}");
}

#[test]
fn kkt_and_qp_exact_parity_preserved() {
    let n = 30;
    let alpha: Vec<f64> = (0..n).map(|i| ((i * 11) % 17) as f64 * 0.2 - 1.5).collect();
    let h_prev = vec![1.0 / n as f64; n];
    let lb = vec![0.0; n];
    let ub = vec![0.08; n];
    let w_kkt = solve_l1_capped_simplex(&alpha, &h_prev, &lb, &ub, 10.0, 0.45, 1.0).unwrap();
    let sol_qp = solve_research_qp(&ResearchQpProblem {
        mode: ResearchQpMode::LongOnly,
        alpha: &alpha,
        h_prev: &h_prev,
        lb: &lb,
        ub: &ub,
        covariance: ResearchQpCovariance::None,
        risk_aversion: 0.0,
        regularization_l2: 10.0,
        turnover_l1: 0.45,
        turnover_l2: 0.0,
        max_turnover_1way: None,
        min_pos_weight: 0.0,
        target_sum: 1.0,
        gross_limit: None,
        group_ids: None,
        group_neutral: false,
        max_group_weight: None,
        styles: None,
        n_styles: 0,
        style_neutral: false,
        style_bounds: None,
        benchmark_weights: None,
        solver_tol: 1e-8,
        solver_max_iter: 200,
        ..ResearchQpProblem::default()
    })
    .unwrap();
    let max_diff = w_kkt
        .iter()
        .zip(&sol_qp.weights)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(max_diff <= 1e-5, "max_diff={max_diff}");
}

#[test]
fn kkt_af059_sub_min_weight_remainder_and_alpha_rotation_stress() {
    // max_weight = 0.07 (14 * 0.07 = 0.98 -> 0.02 < 0.04 remainder!), 30-day flips + delistings.
    let n = 25;
    let lb = vec![0.0; n];
    let mut h_prev = vec![0.0; n];
    // Start with pre-existing incumbent dust on assets 0 and 1 to stress Step 1 dust cleaning.
    h_prev[0] = 0.015;
    h_prev[1] = 0.025;
    for w in h_prev.iter_mut().take(18).skip(2) {
        *w = 0.06;
    }

    for day in 0..30 {
        let mut ub = vec![0.07; n];
        // Rotate a forced exit (ub = 0.0) every 5 days.
        if day % 5 == 2 {
            ub[day % n] = 0.0;
        }
        let alpha: Vec<f64> = (0..n)
            .map(|i| {
                let sgn = if ((i / 5) + day) % 2 == 0 { 1.0 } else { -1.0 };
                sgn * (1.2 + 0.1 * ((i % 7) as f64))
            })
            .collect();

        let h = solve_kkt_section(
            &alpha,
            &h_prev,
            &lb,
            &ub,
            None,
            &KktSolveParams {
                gamma: 4.0,
                lam_tc: 0.2,
                max_group_weight: None,
                max_turnover_1way: Some(0.20),
                min_pos_weight: 0.04,
                target_sum: 1.0,
            },
        )
        .unwrap();

        let sum_w: f64 = h.iter().sum();
        assert!((sum_w - 1.0).abs() <= 1e-4, "day {day}: sum_w={sum_w}");
        let to_1way: f64 = 0.5
            * h.iter()
                .zip(&h_prev)
                .map(|(a, b)| (a - b).abs())
                .sum::<f64>();
        assert!(to_1way <= 0.20 + 1e-4, "day {day}: to_1way={to_1way}");
        for (i, &w) in h.iter().enumerate() {
            assert!(w >= -1e-9 && w <= ub[i] + 1e-6, "day {day} i={i} w={w}");
            assert!(w <= 1e-9 || w >= 0.04 - 1e-6, "day {day} i={i}: dust w={w}");
        }
        h_prev = h;
    }

    // Verify fresh-dust rotation does not stall when ALL new high-alpha candidates start at 0.
    let mut hp_flip = vec![0.0; n];
    for w in hp_flip.iter_mut().take(13) {
        *w = 1.0 / 13.0;
    }
    let alpha_flip: Vec<f64> = (0..n)
        .map(|i| {
            if i < 13 {
                -1.5
            } else {
                2.0 + 0.05 * (i as f64)
            }
        })
        .collect();
    let h_rot = solve_kkt_section(
        &alpha_flip,
        &hp_flip,
        &lb,
        &vec![0.08; n],
        None,
        &KktSolveParams {
            gamma: 4.0,
            lam_tc: 0.2,
            max_group_weight: None,
            max_turnover_1way: Some(0.20),
            min_pos_weight: 0.04,
            target_sum: 1.0,
        },
    )
    .unwrap();
    let new_mass: f64 = h_rot[13..].iter().sum();
    assert!(
        new_mass >= 0.16 - 1e-4,
        "expected rotation into high-alpha new names, got new_mass={new_mass}, h={h_rot:?}"
    );
}

#[test]
fn qp_af059_dense_covariance_and_group_cap_zero_dust() {
    let n = 25;
    let lb = vec![0.0; n];
    let ub = vec![0.08; n];
    let gids: Vec<i64> = (0..n).map(|i| (i / 5) as i64).collect();
    let mut h_prev = vec![0.0; n];
    for w in h_prev.iter_mut().take(15) {
        *w = 1.0 / 15.0;
    }
    let alpha: Vec<f64> = (0..n)
        .map(|i| {
            if i < 15 {
                -1.0
            } else {
                2.0 + 0.05 * (i as f64)
            }
        })
        .collect();
    // Positive-definite dense covariance: 0.04 * I + 0.01 * 1 1^T
    let mut sigma = vec![0.01; n * n];
    for i in 0..n {
        sigma[i * n + i] += 0.04;
    }

    let sol = solve_research_qp(&ResearchQpProblem {
        mode: ResearchQpMode::LongOnly,
        alpha: &alpha,
        h_prev: &h_prev,
        lb: &lb,
        ub: &ub,
        covariance: ResearchQpCovariance::Dense(&sigma),
        risk_aversion: 5.0,
        regularization_l2: 1.0,
        turnover_l1: 0.2,
        turnover_l2: 0.0,
        max_turnover_1way: Some(0.20),
        min_pos_weight: 0.04,
        target_sum: 1.0,
        gross_limit: None,
        group_ids: Some(&gids),
        group_neutral: false,
        max_group_weight: Some(0.35),
        styles: None,
        n_styles: 0,
        style_neutral: false,
        style_bounds: None,
        benchmark_weights: None,
        solver_tol: 1e-8,
        solver_max_iter: 200,
        ..ResearchQpProblem::default()
    })
    .unwrap();

    assert!((sol.weights.iter().sum::<f64>() - 1.0).abs() <= 1e-4);
    let to: f64 = 0.5
        * sol
            .weights
            .iter()
            .zip(&h_prev)
            .map(|(a, b)| (a - b).abs())
            .sum::<f64>();
    assert!(to <= 0.20 + 1e-4, "to={to}");
    for g in 0..5 {
        let gsum: f64 = (g * 5..(g + 1) * 5).map(|i| sol.weights[i]).sum();
        assert!(gsum <= 0.35 + 1e-3, "group {g} sum={gsum}");
    }
    for &w in &sol.weights {
        assert!(w <= 1e-9 || w >= 0.04 - 1e-6, "dust w={w}");
    }
}

#[test]
fn qp_af091_boundary_ub_below_min_pos_weight_no_panic_zero_dust() {
    // Reproduces the exact AF-091 panic (`min = 0.025, max = 0.02499999999999966`) through
    // `solve_research_qp` -> `enforce_min_pos_weight_active_set` -> `discrete_dust_free_fallback`.
    let n = 60;
    let min_w = 0.025;
    let lb = vec![0.0; n];
    let mut h_prev = vec![0.0; n];
    for w in h_prev.iter_mut().take(16) {
        *w = 1.0 / 16.0;
    }
    let mut ub = vec![0.0625; n];
    ub[0] = 0.0;
    for u in ub.iter_mut().take(40).skip(16) {
        *u = min_w - 3.4e-16;
    }
    for u in ub.iter_mut().take(60).skip(40) {
        *u = min_w - 1e-15;
    }
    let alpha: Vec<f64> = (0..n)
        .map(|i| {
            if i < 16 {
                -2.0 - 0.02 * (i as f64)
            } else {
                3.0 + 0.01 * ((n - i) as f64)
            }
        })
        .collect();
    // Benchmark is h_prev (exposure = +0.0625 from asset 0 which is forced out).
    // Only candidates 16..38 carry style = +1.0; active-set keeps floor(0.0625 / 0.025) = 2 names
    // (max sum 0.05 < 0.0625), so Round 1 QP is infeasible and enters `discrete_dust_free_fallback`
    // with remaining turnover budget, hitting Option A with `amt_lo = 0.025 > amt_hi = 0.025 - 3.4e-16`.
    let styles: Vec<f64> = (0..n)
        .map(|i| {
            if i == 0 || (16..38).contains(&i) {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let style_bounds = [0.001];

    let solve_with = |lb_in: &[f64], ub_in: &[f64], with_style: bool| {
        solve_research_qp(&ResearchQpProblem {
            mode: ResearchQpMode::LongOnly,
            alpha: &alpha,
            h_prev: &h_prev,
            lb: lb_in,
            ub: ub_in,
            covariance: ResearchQpCovariance::None,
            risk_aversion: 0.0,
            regularization_l2: 12.0,
            turnover_l1: 0.05,
            turnover_l2: 0.0,
            max_turnover_1way: Some(0.35),
            min_pos_weight: min_w,
            target_sum: 1.0,
            gross_limit: None,
            group_ids: None,
            group_neutral: false,
            max_group_weight: None,
            styles: if with_style { Some(&styles) } else { None },
            n_styles: if with_style { 1 } else { 0 },
            style_neutral: false,
            style_bounds: if with_style {
                Some(&style_bounds)
            } else {
                None
            },
            benchmark_weights: if with_style { Some(&h_prev) } else { None },
            solver_tol: 1e-8,
            solver_max_iter: 200,
            ..ResearchQpProblem::default()
        })
    };

    let sol1 = solve_with(&lb, &ub, true).unwrap();
    let sol2 = solve_with(&lb, &ub, true).unwrap();
    assert_eq!(sol1.weights, sol2.weights, "QP solve must be deterministic");

    let sum_w: f64 = sol1.weights.iter().sum();
    assert!((sum_w - 1.0).abs() <= 1e-6, "sum_w={sum_w}");
    let to_1way: f64 = 0.5
        * sol1
            .weights
            .iter()
            .zip(&h_prev)
            .map(|(a, b)| (a - b).abs())
            .sum::<f64>();
    assert!(to_1way <= 0.35 + 1e-4, "to_1way={to_1way}");
    for (i, &w) in sol1.weights.iter().enumerate() {
        assert!(
            w >= -1e-9 && w <= ub[i] + 1e-6,
            "QP asset {i}: w={w} outside [0, {}]",
            ub[i]
        );
        assert!(
            w <= 1e-9 || w >= min_w - 1e-9,
            "QP asset {i} has dust w={w} (min_w={min_w})"
        );
    }

    // Tiny FP box-bound inversion (lb[i] - ub[i] <= 1e-12) must be relaxed cleanly, never panic.
    let mut lb_tiny_inv = vec![0.0; n];
    let mut ub_tiny_inv = vec![0.08; n];
    lb_tiny_inv[1] = min_w;
    ub_tiny_inv[1] = min_w - 3.4e-16;
    lb_tiny_inv[2] = min_w;
    ub_tiny_inv[2] = min_w - 1e-15;
    let sol_inv = solve_with(&lb_tiny_inv, &ub_tiny_inv, false).unwrap();
    let sum_inv: f64 = sol_inv.weights.iter().sum();
    assert!((sum_inv - 1.0).abs() <= 1e-6, "sum_inv={sum_inv}");
    for (i, &w) in sol_inv.weights.iter().enumerate() {
        if lb_tiny_inv[i] <= 1e-9 {
            assert!(
                w <= 1e-9 || w >= min_w - 1e-9,
                "QP tiny-inv asset {i} dust w={w}"
            );
        } else {
            assert!((w - min_w).abs() <= 1e-6, "pinned asset {i} w={w}");
        }
    }

    // Genuine infeasible entry bounds (lb[i] > ub[i] + 1e-12) must return Err, never panic.
    let mut lb_bad = vec![0.0; n];
    let mut ub_bad = vec![0.08; n];
    lb_bad[3] = min_w;
    ub_bad[3] = min_w - 1e-9;
    assert!(
        solve_with(&lb_bad, &ub_bad, false).is_err(),
        "genuine lb > ub + 1e-12 must return Err"
    );

    // Non-finite entry bounds must return Err, never panic.
    let mut ub_nan = vec![0.08; n];
    ub_nan[4] = f64::NAN;
    assert!(
        solve_with(&lb, &ub_nan, false).is_err(),
        "NaN ub must return Err"
    );
}

#[test]
fn kkt_af091_boundary_ub_below_min_pos_weight_no_panic_zero_dust() {
    let n = 60;
    let min_w = 0.025;
    let lb = vec![0.0; n];
    let mut h_prev = vec![0.0; n];
    for w in h_prev.iter_mut().take(16) {
        *w = 1.0 / 16.0;
    }
    let mut ub = vec![0.0625; n];
    ub[0] = 0.0;
    for u in ub.iter_mut().take(40).skip(16) {
        *u = min_w - 3.4e-16;
    }
    for u in ub.iter_mut().take(60).skip(40) {
        *u = min_w - 1e-15;
    }
    let gids: Vec<i64> = (0..n).map(|i| (i % 4) as i64).collect();
    let alpha: Vec<f64> = (0..n)
        .map(|i| {
            if i < 16 {
                -2.0 - 0.02 * (i as f64)
            } else {
                3.0 + 0.01 * ((n - i) as f64)
            }
        })
        .collect();
    let params = KktSolveParams {
        gamma: 12.0,
        lam_tc: 0.05,
        max_group_weight: Some(0.30),
        max_turnover_1way: Some(0.35),
        min_pos_weight: min_w,
        target_sum: 1.0,
    };

    let h1 = solve_kkt_section(&alpha, &h_prev, &lb, &ub, Some(&gids), &params).unwrap();
    let h2 = solve_kkt_section(&alpha, &h_prev, &lb, &ub, Some(&gids), &params).unwrap();
    assert_eq!(h1, h2, "KKT solve must be deterministic");

    let sum_w: f64 = h1.iter().sum();
    assert!((sum_w - 1.0).abs() <= 1e-6, "KKT sum_w={sum_w}");
    let to_1way: f64 = 0.5
        * h1.iter()
            .zip(&h_prev)
            .map(|(a, b)| (a - b).abs())
            .sum::<f64>();
    assert!(to_1way <= 0.35 + 1e-4, "KKT to_1way={to_1way}");
    for (i, &w) in h1.iter().enumerate() {
        assert!(
            w >= -1e-9 && w <= ub[i] + 1e-6,
            "KKT asset {i}: w={w} outside [0, {}]",
            ub[i]
        );
        assert!(
            w <= 1e-9 || w >= min_w - 1e-9,
            "KKT asset {i} has dust w={w} (min_w={min_w})"
        );
    }

    // Tiny FP box-bound inversion (lb[i] - ub[i] <= 1e-12) relaxed cleanly.
    let mut lb_tiny_inv = vec![0.0; n];
    let mut ub_tiny_inv = vec![0.08; n];
    lb_tiny_inv[1] = min_w;
    ub_tiny_inv[1] = min_w - 3.4e-16;
    lb_tiny_inv[2] = min_w;
    ub_tiny_inv[2] = min_w - 1e-15;
    let h_inv =
        solve_kkt_section(&alpha, &h_prev, &lb_tiny_inv, &ub_tiny_inv, None, &params).unwrap();
    let sum_inv: f64 = h_inv.iter().sum();
    assert!((sum_inv - 1.0).abs() <= 1e-6, "KKT sum_inv={sum_inv}");
    for (i, &w) in h_inv.iter().enumerate() {
        if lb_tiny_inv[i] <= 1e-9 {
            assert!(
                w <= 1e-9 || w >= min_w - 1e-9,
                "KKT tiny-inv asset {i} dust w={w}"
            );
        }
    }

    // Genuine infeasible bounds (lb[i] > ub[i] + 1e-12) return Err.
    let mut lb_bad = vec![0.0; n];
    let mut ub_bad = vec![0.08; n];
    lb_bad[3] = min_w;
    ub_bad[3] = min_w - 1e-9;
    assert!(solve_kkt_section(&alpha, &h_prev, &lb_bad, &ub_bad, None, &params).is_err());
}

#[test]
fn discrete_fallback_af091_boundary_ub_trim_and_inverted_bounds_no_panic() {
    use alfars_book::kkt::discrete_dust_free_fallback;

    let n = 50;
    let min_w = 0.025;
    let target_sum = 1.0;

    // Case A: Option A hits `amt_lo = 0.025 > amt_hi = 0.02499999999999966` via `ub[b]`.
    let lb_a = vec![0.0; n];
    let mut ub_a = vec![0.08; n];
    for u in ub_a.iter_mut().take(35).skip(20) {
        *u = min_w - 3.4e-16;
    }
    for u in ub_a.iter_mut().take(50).skip(35) {
        *u = min_w - 1e-15;
    }
    let mut h_prev_a = vec![0.0; n];
    for w in h_prev_a.iter_mut().take(20) {
        *w = 0.05;
    }
    let alpha_a: Vec<f64> = (0..n)
        .map(|i| {
            if i < 20 {
                -2.0 - 0.01 * (i as f64)
            } else {
                3.0 + 0.01 * ((n - i) as f64)
            }
        })
        .collect();

    let w_a1 = discrete_dust_free_fallback(
        &alpha_a,
        &h_prev_a,
        &lb_a,
        &ub_a,
        None,
        12.0,
        0.05,
        min_w,
        target_sum,
        Some(0.35),
    );
    let w_a2 = discrete_dust_free_fallback(
        &alpha_a,
        &h_prev_a,
        &lb_a,
        &ub_a,
        None,
        12.0,
        0.05,
        min_w,
        target_sum,
        Some(0.35),
    );
    assert_eq!(w_a1, w_a2, "fallback Case A must be deterministic");
    let sum_a: f64 = w_a1.iter().sum();
    assert!((sum_a - target_sum).abs() <= 1e-6, "Case A sum={sum_a}");
    let to_a: f64 = 0.5
        * w_a1
            .iter()
            .zip(&h_prev_a)
            .map(|(a, b)| (a - b).abs())
            .sum::<f64>();
    assert!(to_a <= 0.35 + 1e-6, "Case A to={to_a}");
    for (i, &w) in w_a1.iter().enumerate() {
        assert!(
            w <= 1e-9 || w >= min_w - 1e-9,
            "Case A asset {i} dust w={w}"
        );
    }

    // Case B: Option A hits `amt_lo = 0.025 > amt_hi = 0.025 - 3.4e-16` via `trim_max`
    // (`w[s] = 0.05 - 3.4e-16` while all `ub = 0.08`).
    let ub_b = vec![0.08; n];
    let mut h_prev_b = vec![0.0; n];
    for w in h_prev_b.iter_mut().take(19) {
        *w = 0.05 - 3.4e-16;
    }
    h_prev_b[19] = 1.0 - 19.0 * (0.05 - 3.4e-16);
    let w_b = discrete_dust_free_fallback(
        &alpha_a,
        &h_prev_b,
        &lb_a,
        &ub_b,
        None,
        12.0,
        0.05,
        min_w,
        target_sum,
        Some(0.35),
    );
    let sum_b: f64 = w_b.iter().sum();
    assert!((sum_b - target_sum).abs() <= 1e-6, "Case B sum={sum_b}");
    for (i, &w) in w_b.iter().enumerate() {
        assert!(
            w <= 1e-9 || w >= min_w - 1e-9,
            "Case B asset {i} dust w={w}"
        );
    }

    // Case C: Direct inverted `lb[i] = 0.025 > ub[i] = 0.025 - 3.4e-16` (Step 0 + `set_w` clamp).
    let mut lb_c = vec![0.0; n];
    let mut ub_c = vec![0.08; n];
    lb_c[0] = min_w;
    ub_c[0] = min_w - 3.4e-16;
    lb_c[1] = min_w;
    ub_c[1] = min_w - 1e-15;
    let w_c = discrete_dust_free_fallback(
        &alpha_a,
        &h_prev_a,
        &lb_c,
        &ub_c,
        None,
        12.0,
        0.05,
        min_w,
        target_sum,
        Some(0.35),
    );
    let sum_c: f64 = w_c.iter().sum();
    assert!((sum_c - target_sum).abs() <= 1e-6, "Case C sum={sum_c}");
    for (i, &w) in w_c.iter().enumerate() {
        if lb_c[i] <= 1e-9 {
            assert!(
                w <= 1e-9 || w >= min_w - 1e-9,
                "Case C asset {i} dust w={w}"
            );
        }
    }
}
