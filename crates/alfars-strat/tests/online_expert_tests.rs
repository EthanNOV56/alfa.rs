use alfars_strat::{
    OnlineExpertConfig, OnlineExpertMethod, OnlineLossKind, live_weights_as_of,
    predict_online_live_row, run_online_expert,
};

#[test]
fn analytical_fixed_share_and_discounted_mwu_exact_oracle() {
    let n_dates = 4;
    let n_assets = 6;
    let mut e0 = vec![0.0; n_dates * n_assets];
    let mut e1 = vec![0.0; n_dates * n_assets];
    let mut y = vec![0.0; n_dates * n_assets];

    for a in 0..n_assets {
        let v = a as f64;
        // t=0: e0 +1 IC (loss 0.0), e1 -1 IC (loss 1.0)
        e0[a] = v;
        e1[a] = -v;
        y[a] = v;
        // t=1: e0 -1 IC (loss 1.0), e1 +1 IC (loss 0.0)
        e0[n_assets + a] = -v;
        e1[n_assets + a] = v;
        y[n_assets + a] = v;
        // t=2: e0 +1 IC (loss 0.0), e1 NaN (neutral loss 0.5)
        e0[2 * n_assets + a] = v;
        e1[2 * n_assets + a] = f64::NAN;
        y[2 * n_assets + a] = v;
        // t=3: scoring row
        e0[3 * n_assets + a] = 2.0 * v;
        e1[3 * n_assets + a] = -v;
        y[3 * n_assets + a] = v;
    }

    let eta = 2.0;
    let alpha = 0.1;
    let cfg_fs = OnlineExpertConfig {
        method: OnlineExpertMethod::FixedShare,
        eta,
        alpha_share: alpha,
        discount: 1.0,
        loss: OnlineLossKind::RankIc,
        purge_gap: 1,
        min_obs: 5,
        post_zscore: false,
    };
    let out_fs = run_online_expert(&[&e0, &e1], &y, None, n_dates, n_assets, 0, &cfg_fs).unwrap();
    assert_eq!(out_fs.n_updates, 3);

    let losses = [[0.0_f64, 1.0], [1.0, 0.0], [0.0, 0.5]];
    let mut w = [0.5_f64, 0.5];
    for t in 0..n_dates {
        if t > 0 {
            let l = losses[t - 1];
            let lv0 = w[0].ln() - eta * l[0];
            let lv1 = w[1].ln() - eta * l[1];
            let m = lv0.max(lv1);
            let ev0 = (lv0 - m).exp();
            let ev1 = (lv1 - m).exp();
            let v0 = ev0 / (ev0 + ev1);
            let v1 = ev1 / (ev0 + ev1);
            w = [
                (1.0 - alpha) * v0 + alpha / 2.0,
                (1.0 - alpha) * v1 + alpha / 2.0,
            ];
        }
        assert!((out_fs.weights[t * 2] - w[0]).abs() < 1e-12);
        assert!((out_fs.weights[t * 2 + 1] - w[1]).abs() < 1e-12);
        let expected_neff = 1.0 / (w[0] * w[0] + w[1] * w[1]);
        assert!((out_fs.n_eff[t] - expected_neff).abs() < 1e-12);
    }

    let discount = 0.8;
    let cfg_dmwu = OnlineExpertConfig {
        method: OnlineExpertMethod::DiscountedMwu,
        eta,
        alpha_share: 0.0,
        discount,
        loss: OnlineLossKind::RankIc,
        purge_gap: 1,
        min_obs: 5,
        post_zscore: false,
    };
    let out_dmwu =
        run_online_expert(&[&e0, &e1], &y, None, n_dates, n_assets, 0, &cfg_dmwu).unwrap();
    assert_eq!(out_dmwu.n_updates, 3);

    let mut cum = [0.0_f64, 0.0];
    for t in 0..n_dates {
        if t > 0 {
            let l = losses[t - 1];
            cum[0] = discount * cum[0] + l[0];
            cum[1] = discount * cum[1] + l[1];
        }
        let z0 = -eta * cum[0];
        let z1 = -eta * cum[1];
        let m = z0.max(z1);
        let e_0 = (z0 - m).exp();
        let e_1 = (z1 - m).exp();
        let w0 = e_0 / (e_0 + e_1);
        let w1 = e_1 / (e_0 + e_1);
        assert!((out_dmwu.weights[t * 2] - w0).abs() < 1e-12);
        assert!((out_dmwu.weights[t * 2 + 1] - w1).abs() < 1e-12);
    }
}

#[test]
fn truncation_invariance_purge_gap_isolation_and_live_parity() {
    let n_dates = 25;
    let n_assets = 12;
    let mut e0 = vec![0.0; n_dates * n_assets];
    let mut e1 = vec![0.0; n_dates * n_assets];
    let mut e2 = vec![0.0; n_dates * n_assets];
    let mut y = vec![0.0; n_dates * n_assets];
    let mut mask = vec![true; n_dates * n_assets];

    for t in 0..n_dates {
        for a in 0..n_assets {
            let idx = t * n_assets + a;
            let base = ((a as f64) - 5.5) + 0.1 * ((t % 5) as f64);
            e0[idx] = base;
            e1[idx] = -base + 0.3 * ((a * 7 + t) % 11) as f64;
            e2[idx] = ((a * 3 + t * 2) % 13) as f64;
            y[idx] = if t < 12 { base } else { -base };
            if a == 0 && t % 4 == 0 {
                mask[idx] = false;
            }
        }
    }

    let cfg = OnlineExpertConfig {
        method: OnlineExpertMethod::FixedShare,
        eta: 3.0,
        alpha_share: 0.05,
        discount: 0.9,
        loss: OnlineLossKind::RankIc,
        purge_gap: 4,
        min_obs: 5,
        post_zscore: true,
    };
    let full = run_online_expert(
        &[&e0, &e1, &e2],
        &y,
        Some(&mask),
        n_dates,
        n_assets,
        2,
        &cfg,
    )
    .unwrap();

    // 1. Truncation invariance (tol = 0.0, bit-exact)
    for t_cut in [5usize, 10, 15, 20] {
        let cut_cells = t_cut * n_assets;
        let trunc = run_online_expert(
            &[&e0[..cut_cells], &e1[..cut_cells], &e2[..cut_cells]],
            &y[..cut_cells],
            Some(&mask[..cut_cells]),
            t_cut,
            n_assets,
            2,
            &cfg,
        )
        .unwrap();
        for i in 0..cut_cells {
            assert_eq!(full.scores[i].to_bits(), trunc.scores[i].to_bits());
        }
        for i in 0..(t_cut * 3) {
            assert_eq!(full.weights[i].to_bits(), trunc.weights[i].to_bits());
        }
        for t in 0..t_cut {
            assert_eq!(full.n_eff[t].to_bits(), trunc.n_eff[t].to_bits());
        }
    }

    // 2. Purge-gap isolation: perturb labels for s > t_probe - purge_gap => 0.0 diff at t_probe
    let t_probe = 14;
    let mut y_perturbed = y.clone();
    for s in (t_probe - cfg.purge_gap + 1)..n_dates {
        for a in 0..n_assets {
            y_perturbed[s * n_assets + a] = -1000.0 * ((a + 1) as f64);
        }
    }
    let pert = run_online_expert(
        &[&e0, &e1, &e2],
        &y_perturbed,
        Some(&mask),
        n_dates,
        n_assets,
        2,
        &cfg,
    )
    .unwrap();
    for t in 0..=t_probe {
        for k in 0..3 {
            assert_eq!(
                full.weights[t * 3 + k].to_bits(),
                pert.weights[t * 3 + k].to_bits()
            );
        }
        for a in 0..n_assets {
            let idx = t * n_assets + a;
            assert_eq!(full.scores[idx].to_bits(), pert.scores[idx].to_bits());
        }
    }

    // 3. Bit-exact parity between live_weights_as_of + predict_online_live_row and run_online_expert
    for t in 2..n_dates {
        let (lw, lneff, _) = live_weights_as_of(
            &[&e0, &e1, &e2],
            &y,
            Some(&mask),
            n_dates,
            n_assets,
            2,
            t,
            &cfg,
        )
        .unwrap();
        for k in 0..3 {
            assert_eq!(lw[k].to_bits(), full.weights[t * 3 + k].to_bits());
        }
        assert_eq!(lneff.to_bits(), full.n_eff[t].to_bits());

        let off = t * n_assets;
        let live_row = predict_online_live_row(
            &[
                &e0[off..off + n_assets],
                &e1[off..off + n_assets],
                &e2[off..off + n_assets],
            ],
            &lw,
            Some(&mask[off..off + n_assets]),
            cfg.post_zscore,
        )
        .unwrap();
        for a in 0..n_assets {
            assert_eq!(live_row[a].to_bits(), full.scores[off + a].to_bits());
        }
    }
}

#[test]
fn fast_regime_switch_adaptation_and_neff_tracking() {
    let n_dates = 40;
    let n_assets = 10;
    let mut e0 = vec![0.0; n_dates * n_assets];
    let mut e1 = vec![0.0; n_dates * n_assets];
    let mut y = vec![0.0; n_dates * n_assets];

    for t in 0..n_dates {
        for a in 0..n_assets {
            let idx = t * n_assets + a;
            let v = a as f64;
            e0[idx] = v;
            e1[idx] = -v;
            y[idx] = if t < 20 { v } else { -v };
        }
    }

    let cfg = OnlineExpertConfig {
        method: OnlineExpertMethod::FixedShare,
        eta: 2.0,
        alpha_share: 0.05,
        discount: 0.9,
        loss: OnlineLossKind::RankIc,
        purge_gap: 1,
        min_obs: 5,
        post_zscore: false,
    };
    let out = run_online_expert(&[&e0, &e1], &y, None, n_dates, n_assets, 0, &cfg).unwrap();

    assert!((out.n_eff[0] - 2.0).abs() < 1e-12);
    assert!(out.weights[19 * 2] > 0.95);
    assert!(out.n_eff[19] < 1.15);
    assert!(out.weights[25 * 2 + 1] > 0.90);
    assert!(out.weights[39 * 2 + 1] > 0.95);
    assert!(out.n_eff[39] < 1.15);
}
