use alfars_diag::multiple_testing::{
    DsrResult, PboResult, bh_fdr_nan_safe, deflated_sharpe_ratio, inv_norm_cdf,
    probability_of_backtest_overfitting, two_sided_normal_p,
};
use alfars_diag::tearsheet_metrics::{
    BacktestSeriesInput, PeriodicFreq, PmTearsheet, classify_vol_regimes_causal,
    compute_monthly_matrix, compute_periodic_table, compute_pm_tearsheet, compute_rolling_metrics,
};
use chrono::{Datelike, Duration, NaiveDate};
use std::f64::consts::{E, EULER_GAMMA};

use alfars_finmath::norm_cdf;

struct TestRng(u64);

impl TestRng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn approx_normal(&mut self) -> f64 {
        let mut s = 0.0;
        for _ in 0..6 {
            s += (self.next_u64() as f64) / (u64::MAX as f64);
        }
        (s - 3.0) * 2.0_f64.sqrt()
    }
}

fn business_dates(start: NaiveDate, n: usize) -> Vec<NaiveDate> {
    let mut out = Vec::with_capacity(n);
    let mut cur = start;
    while out.len() < n {
        if cur.weekday().num_days_from_monday() < 5 {
            out.push(cur);
        }
        cur += Duration::days(1);
    }
    out
}

#[test]
fn two_sided_normal_p_exact_identities_and_symmetry() {
    // Exact high-precision mathematical references (16 digits):
    assert!((two_sided_normal_p(0.0) - 1.0).abs() < 1e-15);
    assert!((two_sided_normal_p(1.0) - 0.317_310_507_862_914_1).abs() < 1e-15);
    assert!((two_sided_normal_p(1.959_963_984_540_054) - 0.05).abs() < 1e-14);
    assert!((two_sided_normal_p(2.575_829_303_548_900_4) - 0.01).abs() < 1e-14);
    assert!((two_sided_normal_p(3.290_526_731_491_925_5) - 0.001).abs() < 1e-14);
    // Cross-check exact tail identity `2 * Phi(-|t|)` and bitwise even symmetry.
    for &t in &[0.0, 0.5, 1.0, 1.96, 2.575_829_303_548_900_4, 5.0, -3.2] {
        let p = two_sided_normal_p(t);
        let oracle = 2.0 * norm_cdf(-t.abs());
        assert!((p - oracle).abs() < 1e-15, "t={t}: p={p}, oracle={oracle}");
        assert_eq!(
            two_sided_normal_p(t).to_bits(),
            two_sided_normal_p(-t).to_bits()
        );
    }
    assert!(two_sided_normal_p(f64::NAN).is_nan());
    assert!(two_sided_normal_p(f64::INFINITY).is_nan());
    assert!(two_sided_normal_p(f64::NEG_INFINITY).is_nan());
}

#[test]
fn inv_norm_cdf_precision_under_1e_14_across_tail_domain() {
    let grid = [
        1e-15,
        1e-13,
        1e-10,
        1e-7,
        1e-4,
        0.01,
        0.02425,
        0.1,
        0.25,
        0.5,
        0.75,
        0.9,
        0.97575,
        0.99,
        1.0 - 1e-4,
        1.0 - 1e-7,
        1.0 - 1e-10,
        1.0 - 1e-13,
        1.0 - 1e-15,
    ];
    for &p in &grid {
        let z = inv_norm_cdf(p);
        assert!(z.is_finite());
        // Verify inverse via tail-exact erfc formula: Phi(z) - p < 1e-14 (and relative tail < 1e-13).
        let abs_err = if p <= 0.5 {
            (norm_cdf(z) - p).abs()
        } else {
            ((1.0 - p) - norm_cdf(-z)).abs()
        };
        assert!(abs_err < 1e-14, "p={p}: z={z}, abs_err={abs_err}");
        let tail = p.min(1.0 - p);
        assert!(
            abs_err / tail < 1e-13,
            "p={p}: relative tail err={}",
            abs_err / tail
        );
    }
    // Cross-check against 16-digit NIST standard normal quantiles.
    let nist_refs = [
        (0.001, -3.090_232_306_167_813_6),
        (0.01, -2.326_347_874_040_840_8),
        (0.025, -1.959_963_984_540_054),
        (0.05, -1.644_853_626_951_472_2),
        (0.10, -1.281_551_565_544_600_4),
        (0.90, 1.281_551_565_544_600_4),
        (0.95, 1.644_853_626_951_472_2),
        (0.975, 1.959_963_984_540_054),
        (0.99, 2.326_347_874_040_840_8),
        (0.999, 3.090_232_306_167_813_6),
    ];
    for &(p, ref_z) in &nist_refs {
        let z = inv_norm_cdf(p);
        assert!(
            (z - ref_z).abs() < 1e-14,
            "NIST quantile mismatch at p={p}: z={z}, ref={ref_z}"
        );
    }
    assert_eq!(inv_norm_cdf(0.0), f64::NEG_INFINITY);
    assert_eq!(inv_norm_cdf(1.0), f64::INFINITY);
    assert_eq!(inv_norm_cdf(0.5), 0.0);
    assert!(inv_norm_cdf(-1e-9).is_nan());
    assert!(inv_norm_cdf(1.0 + 1e-9).is_nan());
    assert!(inv_norm_cdf(f64::NAN).is_nan());
}

#[test]
fn bh_fdr_nan_safe_monotonicity_ties_and_nan_exclusion() {
    // Hand-checked BH step-up with NaN and ties:
    // valid p: idx0=0.001, idx2=0.04, idx3=0.03, idx4=0.04, idx6=0.5 (m = 5)
    // sorted: (0,0.001), (3,0.03), (2,0.04), (4,0.04), (6,0.5)
    // q_raw:  0.005,     0.075,    0.066667, 0.05,     0.5
    // cummin: 0.005,     0.05,     0.05,     0.05,     0.5
    let p = [0.001, f64::NAN, 0.04, 0.03, 0.04, f64::NEG_INFINITY, 0.5];
    let q = bh_fdr_nan_safe(&p);
    assert!((q[0] - 0.005).abs() < 1e-15);
    assert!(q[1].is_nan());
    assert!((q[2] - 0.05).abs() < 1e-15);
    assert!((q[3] - 0.05).abs() < 1e-15);
    assert!((q[4] - 0.05).abs() < 1e-15);
    assert!(q[5].is_nan());
    assert!((q[6] - 0.5).abs() < 1e-15);

    // Clamping to [0, 1] and empty / all-NaN handling.
    let q_hi = bh_fdr_nan_safe(&[0.8, 0.9]);
    assert_eq!(q_hi, vec![0.9, 0.9]);
    assert!(bh_fdr_nan_safe(&[]).is_empty());
    assert!(bh_fdr_nan_safe(&[f64::NAN]).iter().all(|v| v.is_nan()));
}

#[test]
fn dsr_closed_form_parity_trial_penalty_and_higher_moments() {
    let mut rng = TestRng(2026);
    let rets: Vec<f64> = (0..400)
        .map(|_| 0.0012 + 0.01 * rng.approx_normal())
        .collect();

    let res = deflated_sharpe_ratio(&rets, 25, &[0.0001], 252.0, Some(0.8));

    // Independent closed-form recomputation.
    let ex: Vec<f64> = rets.iter().map(|&r| r - 0.0001).collect();
    let t = ex.len() as f64;
    let mean = ex.iter().sum::<f64>() / t;
    let s2: f64 = ex.iter().map(|&x| (x - mean).powi(2)).sum();
    let s3: f64 = ex.iter().map(|&x| (x - mean).powi(3)).sum();
    let s4: f64 = ex.iter().map(|&x| (x - mean).powi(4)).sum();
    let sample_std = (s2 / (t - 1.0)).sqrt();
    let sr = mean / sample_std;
    let m2 = s2 / t;
    let g3 = (s3 / t) / m2.powf(1.5);
    let k = (s4 / t) / (m2 * m2);
    let gamma = EULER_GAMMA;
    let z1 = inv_norm_cdf(1.0 - 1.0 / 25.0);
    let z2 = inv_norm_cdf(1.0 - 1.0 / (25.0 * E));
    let sr_star = (0.8 / 252.0_f64.sqrt()) * ((1.0 - gamma) * z1 + gamma * z2);
    let denom_sq = (1.0 - g3 * sr + ((k - 1.0) / 4.0) * sr * sr).max(1e-12);
    let z = (sr - sr_star) * (t - 1.0).sqrt() / denom_sq.sqrt();
    let expected_dsr = norm_cdf(z);

    assert!((res.dsr - expected_dsr).abs() < 1e-14);
    assert!((res.sr_ann - sr * 252.0_f64.sqrt()).abs() < 1e-14);
    assert!((res.sr_benchmark_ann - sr_star * 252.0_f64.sqrt()).abs() < 1e-14);
    assert!((res.skew - g3).abs() < 1e-14);
    assert!((res.excess_kurtosis - (k - 3.0)).abs() < 1e-14);
    assert_eq!(res.n_obs, 400);
    assert_eq!(res.n_trials, 25);

    // JSON round-trip check.
    let json = serde_json::to_string(&res).expect("serialize DsrResult");
    let rt: DsrResult = serde_json::from_str(&json).expect("deserialize DsrResult");
    assert!((rt.dsr - res.dsr).abs() < 1e-15);

    // Trial penalty monotonicity.
    let d1 = deflated_sharpe_ratio(&rets, 1, &[], 252.0, None);
    let d5 = deflated_sharpe_ratio(&rets, 5, &[], 252.0, None);
    let d50 = deflated_sharpe_ratio(&rets, 50, &[], 252.0, None);
    assert_eq!(d1.sr_benchmark_ann, 0.0);
    assert!(d1.dsr > d5.dsr && d5.dsr > d50.dsr);

    // Negative skew vs mirrored positive skew (same mean, variance, kurtosis).
    let neg_skew: Vec<f64> = (0..300)
        .map(|i| if i % 25 == 0 { -0.06 } else { 0.004 })
        .collect();
    let mu = neg_skew.iter().sum::<f64>() / neg_skew.len() as f64;
    let pos_skew: Vec<f64> = neg_skew.iter().map(|&r| 2.0 * mu - r).collect();
    let d_neg = deflated_sharpe_ratio(&neg_skew, 1, &[], 252.0, None);
    let d_pos = deflated_sharpe_ratio(&pos_skew, 1, &[], 252.0, None);
    assert!(d_neg.skew < -2.0 && d_pos.skew > 2.0);
    assert!(d_neg.dsr < d_pos.dsr);

    // Edge cases: T < 3 and zero variance.
    assert!(
        deflated_sharpe_ratio(&[0.01, 0.02], 5, &[], 252.0, None)
            .dsr
            .is_nan()
    );
    assert!(
        deflated_sharpe_ratio(&[0.01; 20], 5, &[], 252.0, None)
            .dsr
            .is_nan()
    );
}

#[test]
fn cscv_pbo_detects_overfitting_and_is_bit_deterministic() {
    let s = 8;
    let blk = 20;
    let t_len = s * blk;

    // 1. Dominant true-alpha strategy -> PBO == 0.0.
    let mut rng = TestRng(101);
    let mut mat_alpha = vec![vec![0.0; t_len]; 5];
    for t in 0..t_len {
        mat_alpha[0][t] = 0.007 + 0.004 * rng.approx_normal();
        for row in mat_alpha.iter_mut().skip(1) {
            row[t] = -0.001 + 0.012 * rng.approx_normal();
        }
    }
    let pbo_alpha = probability_of_backtest_overfitting(&mat_alpha, s, 2000, 42, &[], 252.0);
    assert_eq!(pbo_alpha.n_combos, 70);
    assert_eq!(pbo_alpha.pbo, 0.0);
    assert!(pbo_alpha.logit_median > 1.0);

    // 2. Overfit single-block-spike strategies -> PBO > 0.9.
    let mut mat_overfit = vec![vec![0.0; t_len]; s];
    for (k, strat) in mat_overfit.iter_mut().enumerate().take(s) {
        for b in 0..s {
            for j in 0..blk {
                let jitter = if j % 2 == 0 { 0.0005 } else { -0.0005 };
                strat[b * blk + j] = if b == k { 0.05 } else { -0.002 } + jitter;
            }
        }
    }
    let pbo_overfit = probability_of_backtest_overfitting(&mat_overfit, s, 2000, 42, &[], 252.0);
    assert_eq!(pbo_overfit.n_combos, 70);
    assert!(pbo_overfit.pbo > 0.9, "got {}", pbo_overfit.pbo);
    assert!(pbo_overfit.logit_median < 0.0);

    // 3. Seeded subsampling determinism (S = 16, C(16,8) = 12870 > max_combos = 150).
    let sub1 = probability_of_backtest_overfitting(&mat_alpha, 16, 150, 777, &[], 252.0);
    let sub2 = probability_of_backtest_overfitting(&mat_alpha, 16, 150, 777, &[], 252.0);
    assert_eq!(sub1.n_combos, 150);
    assert_eq!(sub1.pbo.to_bits(), sub2.pbo.to_bits());
    assert_eq!(sub1.logit_median.to_bits(), sub2.logit_median.to_bits());
    assert_eq!(sub1.logit_mean.to_bits(), sub2.logit_mean.to_bits());

    // JSON round-trip check.
    let json = serde_json::to_string(&sub1).expect("serialize PboResult");
    let rt: PboResult = serde_json::from_str(&json).expect("deserialize PboResult");
    assert_eq!(rt.n_combos, 150);

    // Invalid inputs return NaN cleanly with n_combos == 0.
    assert!(
        probability_of_backtest_overfitting(&[vec![0.01; 40]], 4, 100, 1, &[], 252.0)
            .pbo
            .is_nan()
    );
    assert!(
        probability_of_backtest_overfitting(&mat_alpha, 5, 100, 1, &[], 252.0)
            .pbo
            .is_nan()
    );
    assert!(
        probability_of_backtest_overfitting(&[vec![0.01; 6], vec![0.02; 6]], 4, 100, 1, &[], 252.0)
            .pbo
            .is_nan()
    );
}

#[test]
fn periodic_table_monthly_matrix_and_rolling_metrics_exact() {
    let dates = vec![
        NaiveDate::from_ymd_opt(2024, 1, 2).unwrap(),
        NaiveDate::from_ymd_opt(2024, 1, 3).unwrap(),
        NaiveDate::from_ymd_opt(2024, 2, 1).unwrap(),
        NaiveDate::from_ymd_opt(2024, 2, 2).unwrap(),
        NaiveDate::from_ymd_opt(2025, 1, 2).unwrap(),
    ];
    let rets = vec![0.10, -0.10, 0.05, 0.02, 0.03];
    let bm = vec![0.02, 0.01, -0.01, 0.02, 0.01];
    let to = vec![0.10, 0.20, 0.05, 0.05, 0.10];
    let cash = vec![0.0, 0.1, 0.2, 0.3, 0.05];
    let input = BacktestSeriesInput {
        dates: &dates,
        returns: &rets,
        turnover_1way: Some(&to),
        cash_ratio: Some(&cash),
        n_holdings: None,
    };

    let m = compute_periodic_table(&input, PeriodicFreq::Monthly, Some(&bm), 252.0);
    assert_eq!(m.len(), 3);
    assert_eq!(m[0].period, "2024-01");
    assert!((m[0].ret - (-0.01)).abs() < 1e-15);
    assert!((m[0].bm_ret - 0.0302).abs() < 1e-15);
    assert_eq!(m[0].beat_bm, Some(false));
    assert!((m[0].mdd - (-0.10)).abs() < 1e-15);

    let y = compute_periodic_table(&input, PeriodicFreq::Yearly, Some(&bm), 252.0);
    assert_eq!(y.len(), 2);
    assert_eq!(y[0].period, "2024");
    let exp_2024 = 1.10 * 0.90 * 1.05 * 1.02 - 1.0;
    assert!((y[0].ret - exp_2024).abs() < 1e-14);

    let w = compute_periodic_table(&input, PeriodicFreq::Weekly, None, 252.0);
    assert_eq!(w[0].period, "2024-W01");
    assert_eq!(w[0].beat_bm, None);

    let mat = compute_monthly_matrix(&input);
    assert_eq!(mat.len(), 2);
    assert!((mat[0].months[0] - (-0.01)).abs() < 1e-15);
    assert!(mat[0].months[2].is_nan());
    assert!((mat[0].ytd - exp_2024).abs() < 1e-14);

    // Strictly backward-looking rolling metrics.
    let roll = compute_rolling_metrics(&input, 3, Some(&bm), &[], 252.0);
    assert!(roll[0].ret.is_nan() && roll[1].ret.is_nan());
    assert!((roll[2].ret - (1.10 * 0.90 * 1.05 - 1.0)).abs() < 1e-15);
}

#[test]
fn tearsheet_steady_vs_lucky_and_strict_causal_vol_regime_invariance() {
    let n = 504;
    let dates = business_dates(NaiveDate::from_ymd_opt(2023, 1, 3).unwrap(), n);
    let bm: Vec<f64> = (0..n)
        .map(|t| 0.0002 + 0.008 * ((t as f64) * 0.37).sin())
        .collect();
    let steady: Vec<f64> = (0..n)
        .map(|t| 0.0010 + 0.004 * ((t as f64) * 0.37).sin())
        .collect();
    let mut lucky: Vec<f64> = (0..n)
        .map(|t| -0.0005 + 0.005 * ((t as f64) * 0.41).cos())
        .collect();
    for &idx in &[50, 150, 250, 350, 450] {
        lucky[idx] = 0.14;
    }

    let to = vec![0.02; n];
    let cash_s = vec![0.05; n];
    let cash_l: Vec<f64> = (0..n)
        .map(|t| if t % 2 == 0 { 0.30 } else { 0.10 })
        .collect();
    let h = vec![25.0; n];

    let ts_s = compute_pm_tearsheet(
        &BacktestSeriesInput {
            dates: &dates,
            returns: &steady,
            turnover_1way: Some(&to),
            cash_ratio: Some(&cash_s),
            n_holdings: Some(&h),
        },
        Some(&bm),
        &[],
        5,
        63,
        252.0,
    );
    let ts_l = compute_pm_tearsheet(
        &BacktestSeriesInput {
            dates: &dates,
            returns: &lucky,
            turnover_1way: Some(&to),
            cash_ratio: Some(&cash_l),
            n_holdings: Some(&h),
        },
        Some(&bm),
        &[],
        5,
        63,
        252.0,
    );

    assert!(ts_s.ex_best_n_sharpe > ts_l.ex_best_n_sharpe);
    assert!(ts_s.ex_best_n_cagr > 0.0 && ts_l.ex_best_n_cagr < 0.0);
    assert!(ts_s.monthly_active_win_rate > ts_l.monthly_active_win_rate);
    assert!(ts_s.max_underwater_days < ts_l.max_underwater_days);
    assert_eq!(ts_s.cash_pct_gt_20pct, 0.0);
    assert!((ts_l.cash_pct_gt_20pct - 0.5).abs() < 1e-12);
    assert!(ts_s.up_capture_monthly.is_finite() && ts_s.down_capture_monthly.is_finite());
    assert!(ts_s.up_capture_daily.is_finite() && ts_s.down_capture_daily.is_finite());
    assert!(ts_s.cvar_99 <= ts_s.cvar_95);
    assert!(ts_s.worst_1d <= ts_s.cvar_99);
    assert!(ts_s.tail_ratio > 0.0 && ts_s.gain_to_pain > 0.0);
    assert!(ts_s.active_ret_per_turnover_bps > 0.0);

    // JSON round-trip of full PmTearsheet.
    let json = serde_json::to_string(&ts_s).expect("serialize PmTearsheet");
    let rt: PmTearsheet = serde_json::from_str(&json).expect("deserialize PmTearsheet");
    assert_eq!(rt.max_underwater_days, ts_s.max_underwater_days);

    // Strict causal truncation invariance for vol_regime_active_ret under 15x future shock.
    let n_trunc = 120;
    let n_full = 240;
    let mut bm_shock = Vec::with_capacity(n_full);
    let mut strat_shock = Vec::with_capacity(n_full);
    for t in 0..n_full {
        let vol = if t < 50 {
            0.005
        } else if t < 90 {
            0.012
        } else if t < n_trunc {
            0.025
        } else {
            0.18 // Extreme post-truncation vol regime shock.
        };
        let sign = if t % 2 == 0 { 1.0 } else { -1.0 };
        let b = vol * (0.6 * sign + 0.4 * ((t as f64) * 0.73).sin());
        bm_shock.push(b);
        strat_shock.push(b + 0.0004);
    }
    let labels_trunc = classify_vol_regimes_causal(&bm_shock[..n_trunc]);
    let labels_full = classify_vol_regimes_causal(&bm_shock);
    assert_eq!(&labels_full[..n_trunc], &labels_trunc[..]);

    let ts_trunc = compute_pm_tearsheet(
        &BacktestSeriesInput {
            dates: &dates[..n_trunc],
            returns: &strat_shock[..n_trunc],
            turnover_1way: None,
            cash_ratio: None,
            n_holdings: None,
        },
        Some(&bm_shock[..n_trunc]),
        &[],
        5,
        63,
        252.0,
    );
    let vr = &ts_trunc.vol_regime_active_ret;
    assert!(vr.n_low > 0 && vr.n_mid > 0 && vr.n_high > 0);
    assert!((vr.low - 0.0004 * 252.0).abs() < 1e-12);
    assert!((vr.mid - 0.0004 * 252.0).abs() < 1e-12);
    assert!((vr.high - 0.0004 * 252.0).abs() < 1e-12);
}

#[test]
fn tearsheet_edge_cases_unrecovered_tail_multiple_drawdowns_and_zero_vol() {
    // 4 distinct drawdown episodes (3 recovered + 1 unrecovered tail): top_drawdowns keeps top 3 by depth.
    let dates = business_dates(NaiveDate::from_ymd_opt(2024, 1, 2).unwrap(), 14);
    let rets = vec![
        0.10,  // d0: 1.10 (peak)
        -0.05, // d1: ep1 depth -5%
        0.10,  // d2: recovered (1.1495)
        -0.15, // d3: ep2 depth -15%
        0.25,  // d4: recovered
        -0.02, // d5: ep3 depth -2% (should be dropped from top 3)
        0.05,  // d6: recovered
        -0.10, // d7: ep4 start (unrecovered tail)
        -0.10, // d8: deeper (-19%)
        0.01,  // d9: still underwater
        0.01,  // d10: still underwater
        0.01,  // d11: still underwater
        0.01,  // d12: still underwater
        0.01,  // d13: still underwater (7 days underwater!)
    ];
    let ts = compute_pm_tearsheet(
        &BacktestSeriesInput {
            dates: &dates,
            returns: &rets,
            turnover_1way: Some(&[0.0; 14]),
            cash_ratio: None,
            n_holdings: None,
        },
        None,
        &[],
        2,
        63,
        252.0,
    );
    assert_eq!(ts.max_underwater_days, 7);
    assert_eq!(ts.top_drawdowns.len(), 3);
    // Deepest is ep4 (-19%, unrecovered), second is ep2 (-15%, recovered), third is ep1 (-5%, recovered).
    assert_eq!(ts.top_drawdowns[0].recovery_date, None);
    assert_eq!(ts.top_drawdowns[0].duration_days, 7);
    assert!((ts.top_drawdowns[0].depth - (-0.19)).abs() < 1e-12);
    assert!(ts.top_drawdowns[1].recovery_date.is_some());
    assert!((ts.top_drawdowns[1].depth - (-0.15)).abs() < 1e-12);
    assert!(ts.top_drawdowns[2].recovery_date.is_some());
    assert!((ts.top_drawdowns[2].depth - (-0.05)).abs() < 1e-12);
    assert!(ts.ret_per_turnover_bps.is_nan());
    assert!(ts.rolling_sharpe_median.is_nan());
    assert!(ts.corr.is_nan());

    // Zero-vol all-cash window.
    let flat_ts = compute_pm_tearsheet(
        &BacktestSeriesInput {
            dates: &dates,
            returns: &[0.0; 14],
            turnover_1way: Some(&[0.0; 14]),
            cash_ratio: Some(&[1.0; 14]),
            n_holdings: Some(&[0.0; 14]),
        },
        None,
        &[],
        3,
        5,
        252.0,
    );
    assert_eq!(flat_ts.max_underwater_days, 0);
    assert_eq!(flat_ts.avg_drawdown, 0.0);
    assert_eq!(flat_ts.ulcer_index, 0.0);
    assert!(flat_ts.top_drawdowns.is_empty());
    assert!(flat_ts.sortino.is_nan());
    assert!(flat_ts.skew.is_nan());
    assert_eq!(flat_ts.cash_mean, 1.0);
    assert_eq!(flat_ts.cash_pct_gt_20pct, 1.0);
}
