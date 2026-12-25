//! Core `alfars-book` solver Criterion micro-benchmarks (ADR-013 Stage 3).
//!
//! 100% offline, deterministic synthetic fixtures exercising the real single-book
//! construction engines with zero file I/O and zero legacy `Optimizer` imports:
//! - Exact KKT dual-bisection / active-set solver (`solve_kkt_section`)
//! - Linearly constrained convex Clarabel QP (`solve_research_qp`, diagonal & dense)
//! - Spinu log-barrier Newton / Roncalli CCD risk budgeting (`solve_risk_budget`)
//! - Clarabel-free Top-K heuristic allocation (`signal_to_weights`)

use std::hint::black_box;

use alfars::book::{
    KktSolveParams, ResearchQpCovariance, ResearchQpMode, ResearchQpProblem, SignalAllocation,
    SignalMatrixView, signal_to_weights, solve_kkt_section, solve_research_qp, solve_risk_budget,
};
use alfars::time::TradingDate;
use criterion::{Criterion, criterion_group, criterion_main};

struct SyntheticKktFixture {
    alpha: Vec<f64>,
    h_prev: Vec<f64>,
    lb: Vec<f64>,
    ub: Vec<f64>,
    group_ids: Vec<i64>,
    params: KktSolveParams,
}

fn make_kkt_fixture(n: usize) -> SyntheticKktFixture {
    let alpha: Vec<f64> = (0..n)
        .map(|i| {
            let x = (i as f64 + 1.0) * 0.37;
            x.sin() + 0.35 * (x * 1.7).cos()
        })
        .collect();
    let h_prev = vec![1.0 / (n as f64); n];
    let lb = vec![0.0; n];
    let ub = vec![(3.0 / (n as f64)).max(0.02); n];
    let group_ids: Vec<i64> = (0..n).map(|i| (i % 10) as i64).collect();
    let params = KktSolveParams {
        gamma: 10.0,
        lam_tc: 0.25,
        max_group_weight: Some(0.18),
        max_turnover_1way: Some(0.25),
        min_pos_weight: 0.005,
        target_sum: 1.0,
    };
    SyntheticKktFixture {
        alpha,
        h_prev,
        lb,
        ub,
        group_ids,
        params,
    }
}

fn make_factor_pd_cov(n: usize, k_factors: usize) -> Vec<f64> {
    let mut b = vec![0.0_f64; n * k_factors];
    for i in 0..n {
        for f in 0..k_factors {
            let phase = (i as f64 + 1.0) * (f as f64 + 1.3) * 0.23;
            b[i * k_factors + f] = 0.08 * phase.sin() + 0.04 * (phase * 0.7).cos();
        }
    }
    let mut cov = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0.0_f64;
            for f in 0..k_factors {
                acc += b[i * k_factors + f] * b[j * k_factors + f];
            }
            if i == j {
                let idio_vol = 0.12 + 0.08 * ((i as f64) * 0.19).sin().abs();
                acc += idio_vol * idio_vol;
            }
            cov[i * n + j] = acc;
        }
    }
    cov
}

struct SyntheticQpFixture {
    alpha: Vec<f64>,
    h_prev: Vec<f64>,
    lb: Vec<f64>,
    ub: Vec<f64>,
    diag_var: Vec<f64>,
    dense_cov: Vec<f64>,
    styles: Vec<f64>,
    style_bounds: Vec<f64>,
}

fn make_qp_fixture(n: usize, dense: bool) -> SyntheticQpFixture {
    let alpha: Vec<f64> = (0..n)
        .map(|i| 0.05 * ((i as f64 + 1.0) * 0.29).sin() + 0.02 * ((i as f64) * 0.71).cos())
        .collect();
    let h_prev = vec![1.0 / (n as f64); n];
    let lb = vec![0.0; n];
    let ub = vec![(4.0 / (n as f64)).max(0.05); n];
    let diag_var: Vec<f64> = (0..n)
        .map(|i| {
            let vol = 0.14 + 0.06 * ((i as f64) * 0.31).sin().abs();
            vol * vol
        })
        .collect();
    let dense_cov = if dense {
        make_factor_pd_cov(n, 3)
    } else {
        Vec::new()
    };
    let n_styles = 3usize;
    let mut styles = vec![0.0_f64; n * n_styles];
    for k in 0..n_styles {
        let mut raw = Vec::with_capacity(n);
        for i in 0..n {
            raw.push(((i as f64 + 1.0) * (k as f64 + 1.1) * 0.43).cos());
        }
        let mean = raw.iter().sum::<f64>() / (n as f64);
        for (i, &v) in raw.iter().enumerate() {
            styles[i * n_styles + k] = v - mean;
        }
    }
    let style_bounds = vec![0.25; n_styles];
    SyntheticQpFixture {
        alpha,
        h_prev,
        lb,
        ub,
        diag_var,
        dense_cov,
        styles,
        style_bounds,
    }
}

fn make_erc_fixture(n: usize) -> (Vec<f64>, Vec<f64>) {
    let cov = make_factor_pd_cov(n, 4);
    let raw: Vec<f64> = (0..n)
        .map(|i| 1.0 + 0.6 * ((i as f64 + 1.0) * 0.41).sin().abs())
        .collect();
    let sum: f64 = raw.iter().sum();
    let budgets: Vec<f64> = raw.into_iter().map(|v| v / sum).collect();
    (cov, budgets)
}

struct SyntheticHeuristicFixture {
    dates: Vec<TradingDate>,
    values: Vec<f64>,
    valid_mask: Vec<bool>,
    symbols: Vec<String>,
    alloc: SignalAllocation,
}

fn make_heuristic_fixture(n_dates: usize, n_assets: usize) -> SyntheticHeuristicFixture {
    let dates: Vec<TradingDate> = (0..n_dates)
        .map(|t| TradingDate::from_days(19_723 + t as u64))
        .collect();
    let symbols: Vec<String> = (0..n_assets)
        .map(|i| format!("{:06}.SH", 600_000 + i))
        .collect();
    let mut values = Vec::with_capacity(n_dates * n_assets);
    for t in 0..n_dates {
        for i in 0..n_assets {
            values.push(((t as f64 + 1.0) * 0.13 + (i as f64 + 1.0) * 0.27).sin());
        }
    }
    let valid_mask = vec![true; n_dates * n_assets];
    let alloc = SignalAllocation {
        top_k: Some(20),
        top_hold: Some(30),
        rebalance_every: 5,
        warmup: 1,
        min_score: None,
        fallback: None,
    };
    SyntheticHeuristicFixture {
        dates,
        values,
        valid_mask,
        symbols,
        alloc,
    }
}

fn bench(c: &mut Criterion) {
    let kkt_100 = make_kkt_fixture(100);
    let kkt_500 = make_kkt_fixture(500);
    let qp_diag_200 = make_qp_fixture(200, false);
    let qp_dense_50 = make_qp_fixture(50, true);
    let (erc_cov_20, erc_b_20) = make_erc_fixture(20);
    let (erc_cov_100, erc_b_100) = make_erc_fixture(100);
    let heu_200 = make_heuristic_fixture(60, 200);

    // Pre-verify all fixtures solve cleanly before timing.
    assert!(
        solve_kkt_section(
            &kkt_100.alpha,
            &kkt_100.h_prev,
            &kkt_100.lb,
            &kkt_100.ub,
            Some(&kkt_100.group_ids),
            &kkt_100.params,
        )
        .is_ok()
    );
    assert!(
        solve_kkt_section(
            &kkt_500.alpha,
            &kkt_500.h_prev,
            &kkt_500.lb,
            &kkt_500.ub,
            Some(&kkt_500.group_ids),
            &kkt_500.params,
        )
        .is_ok()
    );

    let qp_diag_prob = ResearchQpProblem {
        mode: ResearchQpMode::LongOnly,
        alpha: &qp_diag_200.alpha,
        h_prev: &qp_diag_200.h_prev,
        lb: &qp_diag_200.lb,
        ub: &qp_diag_200.ub,
        covariance: ResearchQpCovariance::Diagonal(&qp_diag_200.diag_var),
        risk_aversion: 2.0,
        regularization_l2: 1e-3,
        turnover_l1: 0.005,
        turnover_l2: 0.0,
        max_turnover_1way: Some(0.30),
        min_pos_weight: 0.0,
        target_sum: 1.0,
        gross_limit: None,
        group_ids: None,
        group_neutral: false,
        max_group_weight: None,
        group_active_bound: None,
        styles: Some(&qp_diag_200.styles),
        n_styles: 3,
        style_neutral: false,
        style_bounds: Some(&qp_diag_200.style_bounds),
        benchmark_weights: None,
        active_risk: false,
        max_active_weight: None,
        max_off_benchmark_weight: None,
        max_ex_ante_te: None,
        enforce_target_sum: true,
        net_bounds: None,
        solver_tol: 1e-8,
        solver_max_iter: 200,
    };
    assert!(solve_research_qp(&qp_diag_prob).is_ok());

    let qp_dense_prob = ResearchQpProblem {
        mode: ResearchQpMode::LongOnly,
        alpha: &qp_dense_50.alpha,
        h_prev: &qp_dense_50.h_prev,
        lb: &qp_dense_50.lb,
        ub: &qp_dense_50.ub,
        covariance: ResearchQpCovariance::Dense(&qp_dense_50.dense_cov),
        risk_aversion: 2.0,
        regularization_l2: 1e-3,
        turnover_l1: 0.005,
        turnover_l2: 0.0,
        max_turnover_1way: Some(0.30),
        min_pos_weight: 0.0,
        target_sum: 1.0,
        gross_limit: None,
        group_ids: None,
        group_neutral: false,
        max_group_weight: None,
        group_active_bound: None,
        styles: Some(&qp_dense_50.styles),
        n_styles: 3,
        style_neutral: false,
        style_bounds: Some(&qp_dense_50.style_bounds),
        benchmark_weights: None,
        active_risk: false,
        max_active_weight: None,
        max_off_benchmark_weight: None,
        max_ex_ante_te: None,
        enforce_target_sum: true,
        net_bounds: None,
        solver_tol: 1e-8,
        solver_max_iter: 200,
    };
    assert!(solve_research_qp(&qp_dense_prob).is_ok());
    assert!(solve_risk_budget(&erc_cov_20, 20, &erc_b_20, 1.0, 1e-10, 200).is_ok());
    assert!(solve_risk_budget(&erc_cov_100, 100, &erc_b_100, 1.0, 1e-10, 200).is_ok());

    let heu_view = SignalMatrixView {
        dates: &heu_200.dates,
        values: &heu_200.values,
        valid_mask: &heu_200.valid_mask,
        symbols: &heu_200.symbols,
    };
    assert!(signal_to_weights(&heu_view, &heu_200.alloc, None).is_ok());

    let mut group = c.benchmark_group("opt_solve");

    group.bench_function("kkt_section_100", |b| {
        b.iter(|| {
            if let Ok(w) = solve_kkt_section(
                black_box(&kkt_100.alpha),
                black_box(&kkt_100.h_prev),
                black_box(&kkt_100.lb),
                black_box(&kkt_100.ub),
                Some(black_box(&kkt_100.group_ids)),
                black_box(&kkt_100.params),
            ) {
                black_box(w);
            }
        });
    });

    group.bench_function("kkt_section_500", |b| {
        b.iter(|| {
            if let Ok(w) = solve_kkt_section(
                black_box(&kkt_500.alpha),
                black_box(&kkt_500.h_prev),
                black_box(&kkt_500.lb),
                black_box(&kkt_500.ub),
                Some(black_box(&kkt_500.group_ids)),
                black_box(&kkt_500.params),
            ) {
                black_box(w);
            }
        });
    });

    group.bench_function("research_qp_diag_200", |b| {
        b.iter(|| {
            if let Ok(sol) = solve_research_qp(black_box(&qp_diag_prob)) {
                black_box(sol.weights);
            }
        });
    });

    group.bench_function("research_qp_dense_50", |b| {
        b.iter(|| {
            if let Ok(sol) = solve_research_qp(black_box(&qp_dense_prob)) {
                black_box(sol.weights);
            }
        });
    });

    group.bench_function("risk_budget_20", |b| {
        b.iter(|| {
            if let Ok(sol) = solve_risk_budget(
                black_box(&erc_cov_20),
                20,
                black_box(&erc_b_20),
                1.0,
                1e-10,
                200,
            ) {
                black_box(sol.weights);
            }
        });
    });

    group.bench_function("risk_budget_100", |b| {
        b.iter(|| {
            if let Ok(sol) = solve_risk_budget(
                black_box(&erc_cov_100),
                100,
                black_box(&erc_b_100),
                1.0,
                1e-10,
                200,
            ) {
                black_box(sol.weights);
            }
        });
    });

    group.bench_function("heuristic_topk_200", |b| {
        b.iter(|| {
            if let Ok(out) =
                signal_to_weights(black_box(&heu_view), black_box(&heu_200.alloc), None)
            {
                black_box(out.weights);
            }
        });
    });

    group.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
