use alfars_book::{
    FeasibilityError, ResearchQpCovariance, ResearchQpMode, ResearchQpProblem, solve_research_qp,
    solve_risk_budget,
};

fn make_correlated_cov(n: usize) -> Vec<f64> {
    let mut cov = vec![0.0_f64; n * n];
    for i in 0..n {
        let vol_i = 0.12 + 0.02 * ((i % 5) as f64);
        let beta_i = 0.5 + 0.1 * ((i % 4) as f64);
        let sec_i = if i % 2 == 0 { 0.3 } else { -0.2 };
        for j in 0..n {
            let vol_j = 0.12 + 0.02 * ((j % 5) as f64);
            let beta_j = 0.5 + 0.1 * ((j % 4) as f64);
            let sec_j = if j % 2 == 0 { 0.3 } else { -0.2 };
            let mut val = vol_i * vol_j * (0.4 * beta_i * beta_j + 0.2 * sec_i * sec_j);
            if i == j {
                val += vol_i * vol_i * 0.5;
            }
            cov[i * n + j] = val;
        }
    }
    cov
}

#[test]
fn af116_long_only_strictly_nonnegative_and_simplex_respects_ub() {
    let n = 40;
    let alpha: Vec<f64> = (0..n)
        .map(|i| if i < 10 { 3.0 + 0.1 * (i as f64) } else { -5.0 })
        .collect();
    let h_prev = vec![0.0; n];
    let lb = vec![0.0; n];
    let ub = vec![0.12; n];
    let diag = vec![0.04; n];

    let sol = solve_research_qp(&ResearchQpProblem {
        mode: ResearchQpMode::LongOnly,
        alpha: &alpha,
        h_prev: &h_prev,
        lb: &lb,
        ub: &ub,
        covariance: ResearchQpCovariance::Diagonal(&diag),
        risk_aversion: 2.0,
        regularization_l2: 0.5,
        target_sum: 1.0,
        ..ResearchQpProblem::default()
    })
    .unwrap();

    let sum_w: f64 = sol.weights.iter().sum();
    assert!((sum_w - 1.0).abs() <= 1e-10, "sum_w={sum_w}");
    for (i, &w) in sol.weights.iter().enumerate() {
        assert!(w >= 0.0, "asset {i} has negative dust weight {w}");
        assert!(!w.is_sign_negative(), "asset {i} has -0.0");
        assert!(w <= ub[i] + 1e-10, "asset {i} exceeded ub: w={w}");
    }
}

#[test]
fn af117_zero_signal_market_neutral_exact_zero_short_circuit_and_post_clamp() {
    let n = 15;
    let alpha = vec![0.0; n];
    let h_prev = vec![0.0; n];
    let lb = vec![-0.2; n];
    let ub = vec![0.2; n];
    let diag = vec![0.04; n];

    let sol = solve_research_qp(&ResearchQpProblem {
        mode: ResearchQpMode::MarketNeutral,
        alpha: &alpha,
        h_prev: &h_prev,
        lb: &lb,
        ub: &ub,
        covariance: ResearchQpCovariance::Diagonal(&diag),
        risk_aversion: 2.0,
        regularization_l2: 1.0,
        target_sum: 0.0,
        gross_limit: Some(1.0),
        ..ResearchQpProblem::default()
    })
    .unwrap();
    assert_eq!(sol.iterations, 0);
    assert_eq!(sol.weights, vec![0.0; n]);
    assert_eq!(sol.max_constraint_residual, 0.0);

    let h_prev_nz: Vec<f64> = (0..n)
        .map(|i| if i % 2 == 0 { 0.05 } else { -0.05 })
        .collect();
    let sol2 = solve_research_qp(&ResearchQpProblem {
        mode: ResearchQpMode::MarketNeutral,
        alpha: &alpha,
        h_prev: &h_prev_nz,
        lb: &lb,
        ub: &ub,
        covariance: ResearchQpCovariance::Diagonal(&diag),
        risk_aversion: 2.0,
        regularization_l2: 1.0,
        target_sum: 0.0,
        gross_limit: Some(1.0),
        ..ResearchQpProblem::default()
    })
    .unwrap();
    assert_eq!(sol2.weights, vec![0.0; n]);
}

#[test]
fn af128_active_risk_and_max_active_weight() {
    let n = 5;
    let wb = [0.35, 0.25, 0.20, 0.12, 0.08];
    let alpha_zero = [0.0; 5];
    let h_prev = [0.0; 5];
    let lb = [0.0; 5];
    let ub = [0.5; 5];
    let mut sigma = vec![0.01; n * n];
    for i in 0..n {
        sigma[i * n + i] = 0.04 + 0.01 * (i as f64);
    }

    let sol_dense = solve_research_qp(&ResearchQpProblem {
        mode: ResearchQpMode::LongOnly,
        alpha: &alpha_zero,
        h_prev: &h_prev,
        lb: &lb,
        ub: &ub,
        covariance: ResearchQpCovariance::Dense(&sigma),
        risk_aversion: 3.0,
        regularization_l2: 0.5,
        target_sum: 1.0,
        benchmark_weights: Some(&wb),
        active_risk: true,
        ..ResearchQpProblem::default()
    })
    .unwrap();
    for i in 0..n {
        assert!((sol_dense.weights[i] - wb[i]).abs() < 1e-6);
    }

    let diag = [0.04, 0.05, 0.06, 0.07, 0.08];
    let sol_diag = solve_research_qp(&ResearchQpProblem {
        mode: ResearchQpMode::LongOnly,
        alpha: &alpha_zero,
        h_prev: &h_prev,
        lb: &lb,
        ub: &ub,
        covariance: ResearchQpCovariance::Diagonal(&diag),
        risk_aversion: 3.0,
        regularization_l2: 0.5,
        target_sum: 1.0,
        benchmark_weights: Some(&wb),
        active_risk: true,
        ..ResearchQpProblem::default()
    })
    .unwrap();
    for i in 0..n {
        assert!((sol_diag.weights[i] - wb[i]).abs() < 1e-6);
    }

    let alpha_strong = [5.0, -5.0, 4.0, -4.0, 2.0];
    let sol_capped = solve_research_qp(&ResearchQpProblem {
        mode: ResearchQpMode::LongOnly,
        alpha: &alpha_strong,
        h_prev: &h_prev,
        lb: &lb,
        ub: &ub,
        covariance: ResearchQpCovariance::Dense(&sigma),
        risk_aversion: 1.0,
        regularization_l2: 0.1,
        target_sum: 1.0,
        benchmark_weights: Some(&wb),
        active_risk: true,
        max_active_weight: Some(0.05),
        ..ResearchQpProblem::default()
    })
    .unwrap();
    for i in 0..n {
        assert!((sol_capped.weights[i] - wb[i]).abs() <= 0.05 + 1e-6);
    }

    let tight_ub = [0.20, 0.5, 0.5, 0.5, 0.5];
    let err = solve_research_qp(&ResearchQpProblem {
        mode: ResearchQpMode::LongOnly,
        alpha: &alpha_strong,
        h_prev: &h_prev,
        lb: &lb,
        ub: &tight_ub,
        covariance: ResearchQpCovariance::None,
        regularization_l2: 1.0,
        target_sum: 1.0,
        benchmark_weights: Some(&wb),
        active_risk: true,
        max_active_weight: Some(0.05),
        ..ResearchQpProblem::default()
    });
    assert!(matches!(err, Err(FeasibilityError::InfeasibleSet { .. })));
}

#[test]
fn af129_signed_directional_unconstrained_and_net_bounds() {
    let sol_long = solve_research_qp(&ResearchQpProblem {
        mode: ResearchQpMode::MarketNeutral,
        alpha: &[10.0],
        h_prev: &[0.0],
        lb: &[-1.0],
        ub: &[1.0],
        covariance: ResearchQpCovariance::Diagonal(&[0.04]),
        risk_aversion: 1.0,
        regularization_l2: 0.1,
        gross_limit: Some(1.0),
        enforce_target_sum: false,
        net_bounds: None,
        ..ResearchQpProblem::default()
    })
    .unwrap();
    assert!((sol_long.weights[0] - 1.0).abs() < 1e-6);

    let sol_short = solve_research_qp(&ResearchQpProblem {
        mode: ResearchQpMode::MarketNeutral,
        alpha: &[-10.0],
        h_prev: &[0.0],
        lb: &[-1.0],
        ub: &[1.0],
        covariance: ResearchQpCovariance::Diagonal(&[0.04]),
        risk_aversion: 1.0,
        regularization_l2: 0.1,
        gross_limit: Some(1.0),
        enforce_target_sum: false,
        net_bounds: None,
        ..ResearchQpProblem::default()
    })
    .unwrap();
    assert!((sol_short.weights[0] + 1.0).abs() < 1e-6);

    let n = 6;
    let alpha = vec![4.0; n];
    let h_prev = vec![0.0; n];
    let lb = vec![-0.5; n];
    let ub = vec![0.5; n];
    let diag = vec![0.04; n];
    let sol_bounded = solve_research_qp(&ResearchQpProblem {
        mode: ResearchQpMode::MarketNeutral,
        alpha: &alpha,
        h_prev: &h_prev,
        lb: &lb,
        ub: &ub,
        covariance: ResearchQpCovariance::Diagonal(&diag),
        risk_aversion: 1.0,
        regularization_l2: 0.5,
        gross_limit: Some(1.0),
        enforce_target_sum: false,
        net_bounds: Some((-0.3, 0.4)),
        ..ResearchQpProblem::default()
    })
    .unwrap();
    let net: f64 = sol_bounded.weights.iter().sum();
    let gross: f64 = sol_bounded.weights.iter().map(|w| w.abs()).sum();
    assert!((-0.3 - 1e-6..=0.4 + 1e-6).contains(&net));
    assert!((net - 0.4).abs() < 1e-4);
    assert!(gross <= 1.0 + 1e-6);
}

#[test]
fn af127_erc_and_risk_budgeting_oracles() {
    // 1. Diagonal analytical closed form
    let sigmas = [0.10, 0.20, 0.40, 0.15];
    let budgets = [0.40, 0.30, 0.20, 0.10];
    let n = sigmas.len();
    let mut diag_cov = vec![0.0; n * n];
    for i in 0..n {
        diag_cov[i * n + i] = sigmas[i] * sigmas[i];
    }
    let sol = solve_risk_budget(&diag_cov, n, &budgets, 1.0, 1e-10, 100).unwrap();
    assert!(sol.converged);
    let raw: Vec<f64> = budgets
        .iter()
        .zip(&sigmas)
        .map(|(b, s)| b.sqrt() / s)
        .collect();
    let raw_sum: f64 = raw.iter().sum();
    for i in 0..n {
        assert!((sol.weights[i] - raw[i] / raw_sum).abs() < 1e-8);
        assert!(sol.weights[i] >= 0.0);
    }

    // 2. Correlated 3-to-20 asset ERC
    for k in [3usize, 5, 10, 20] {
        let cov = make_correlated_cov(k);
        let eq_b = vec![1.0 / (k as f64); k];
        let s = solve_risk_budget(&cov, k, &eq_b, 0.9, 1e-9, 100).unwrap();
        assert!(s.converged);
        assert!(s.max_budget_error < 1e-7);
        assert!((s.weights.iter().sum::<f64>() - 0.9).abs() < 1e-12);
        assert!(s.weights.iter().all(|&w| w >= 0.0));
    }

    // 3. Asymmetric [0.5, 0.3, 0.2]
    let cov3 = make_correlated_cov(3);
    let asym = [0.5, 0.3, 0.2];
    let s3 = solve_risk_budget(&cov3, 3, &asym, 1.0, 1e-10, 100).unwrap();
    assert!(s3.converged);
    assert!(s3.max_budget_error < 1e-7);
    for i in 0..3 {
        assert!((s3.risk_contributions[i] - asym[i]).abs() < 1e-7);
    }

    // 4. Zero / NaN budget exclusion
    let cov5 = make_correlated_cov(5);
    let excl_b = [0.6, 0.0, f64::NAN, 0.4, -0.1];
    let s5 = solve_risk_budget(&cov5, 5, &excl_b, 1.0, 1e-10, 100).unwrap();
    assert!(s5.converged);
    assert_eq!(s5.weights[1], 0.0);
    assert_eq!(s5.weights[2], 0.0);
    assert_eq!(s5.weights[4], 0.0);
    assert!((s5.risk_contributions[0] - 0.6).abs() < 1e-7);
    assert!((s5.risk_contributions[3] - 0.4).abs() < 1e-7);
    assert!((s5.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
}
