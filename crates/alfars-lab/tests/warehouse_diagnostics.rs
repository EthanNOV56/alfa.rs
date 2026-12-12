//! Integration tests for AF-111 (standalone read-only `FactorWarehouse` backend &
//! multi-asset discovery) and AF-112 (persisted Train-only factor diagnostics & metadata).
//!
//! All panels in this file are explicitly labeled synthetic mathematical fixtures.

use std::fs;

use arrow::array::StringArray;
use chrono::{Datelike, Duration, NaiveDate};
use tempfile::TempDir;

use alfars_data::panel::dataspec::{ColumnData, DataTable, InMemoryEnvOptions};
use alfars_lab::AlfarsLab;
use alfars_lab::data::DirectLabOptions;
use alfars_lab::factors::corr::FactorCorrMethod;
use alfars_lab::governance::declarative_warehouse::{
    DeclarativeBatchOptions, DeclarativeCandidateInput, DeclarativeFactorWarehouse,
    DeclarativeLifecycle, DeclarativeWarehouseConfig, FactorRole, corr_matrix_report,
    run_declarative_test_batch,
};

fn business_dates(start: NaiveDate, count: usize) -> Vec<NaiveDate> {
    let mut out = Vec::with_capacity(count);
    let mut cur = start;
    while out.len() < count {
        if cur.weekday().num_days_from_monday() < 5 {
            out.push(cur);
        }
        cur += Duration::days(1);
    }
    out
}

/// Deterministic linear congruential PRNG for reproducible synthetic fixtures.
struct Lcg(u64);
impl Lcg {
    fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (self.0 >> 11) as f64 / ((1u64 << 53) as f64);
        bits * 2.0 - 1.0
    }
}

/// Build a synthetic multi-year fixture spanning 2021-10 through 2022-04 so `yearly_ic`
/// and `yearly_coverage` span two calendar years (`"2021"` and `"2022"`), with two
/// distinct planted alpha signals, one pure noise alpha, and one non-monotonic context feature.
fn build_multiyear_fixture_lab(
    n_days: usize,
    n_syms: usize,
    cutoff_idx: usize,
) -> (AlfarsLab, Vec<NaiveDate>) {
    let start = NaiveDate::from_ymd_opt(2021, 10, 4).unwrap();
    let dates = business_dates(start, n_days);
    let syms: Vec<String> = (1..=n_syms).map(|i| format!("CB{i:04}.SH")).collect();
    let mut rng = Lcg(0xAF11_2001);

    let mut planted_a = vec![0.0_f64; n_days * n_syms];
    let mut planted_b = vec![0.0_f64; n_days * n_syms];
    let mut noise = vec![0.0_f64; n_days * n_syms];
    let mut regime = vec![0.0_f64; n_days * n_syms];
    let mut prices = vec![100.0_f64; n_days * n_syms];

    for t in 0..n_days {
        for i in 0..n_syms {
            // Make planted signals mildly persistent across days so rank_autocorr is non-zero.
            let prev_a = if t > 0 {
                planted_a[(t - 1) * n_syms + i]
            } else {
                0.0
            };
            let prev_b = if t > 0 {
                planted_b[(t - 1) * n_syms + i]
            } else {
                0.0
            };
            let pa = 0.45 * prev_a + 0.55 * rng.next_f64();
            let pb = 0.35 * prev_b + 0.45 * pa + 0.30 * rng.next_f64();
            let nz = if t % 2 == 0 { 1.0 } else { -1.0 } * (i as f64 - (n_syms as f64) * 0.5)
                + 0.1 * rng.next_f64();
            let reg = (pa * pa) + 0.25 + 0.1 * (i as f64 / n_syms as f64);

            planted_a[t * n_syms + i] = pa;
            planted_b[t * n_syms + i] = pb;
            noise[t * n_syms + i] = nz;
            regime[t * n_syms + i] = reg;

            if t >= 2 {
                // Strictly causal 1-session lag: signal observed at close of t-2 executes at t-1
                // and earns forward return from t-1 -> t.
                let sig_lag2 =
                    0.7 * planted_a[(t - 2) * n_syms + i] + 0.3 * planted_b[(t - 2) * n_syms + i];
                let ret = 0.018 * sig_lag2 + 0.004 * rng.next_f64();
                prices[t * n_syms + i] = prices[(t - 1) * n_syms + i] * ret.exp();
            } else if t == 1 {
                let ret = 0.004 * rng.next_f64();
                prices[t * n_syms + i] = prices[(t - 1) * n_syms + i] * ret.exp();
            }
        }
    }

    let total = n_days * n_syms;
    let mut td = Vec::with_capacity(total);
    let mut ts = Vec::with_capacity(total);
    let mut open = Vec::with_capacity(total);
    let mut high = Vec::with_capacity(total);
    let mut low = Vec::with_capacity(total);
    let mut close = Vec::with_capacity(total);
    let mut vwap = Vec::with_capacity(total);
    let mut volume = Vec::with_capacity(total);
    let mut amount = Vec::with_capacity(total);
    let mut pa_col = Vec::with_capacity(total);
    let mut pb_col = Vec::with_capacity(total);
    let mut nz_col = Vec::with_capacity(total);
    let mut rg_col = Vec::with_capacity(total);

    for (t, &d) in dates.iter().enumerate() {
        let d_str = d.format("%Y-%m-%d").to_string();
        for (i, sym) in syms.iter().enumerate() {
            let c = prices[t * n_syms + i];
            td.push(d_str.clone());
            ts.push(sym.as_str());
            open.push(c);
            high.push(c * 1.01);
            low.push(c * 0.99);
            close.push(c);
            vwap.push(c);
            volume.push(100_000.0);
            amount.push(100_000.0 * c);
            pa_col.push(planted_a[t * n_syms + i]);
            pb_col.push(planted_b[t * n_syms + i]);
            nz_col.push(noise[t * n_syms + i]);
            rg_col.push(regime[t * n_syms + i]);
        }
    }

    let table = DataTable::try_new(vec![
        ("trade_date".into(), ColumnData::Str(StringArray::from(td))),
        ("ts_code".into(), ColumnData::Str(StringArray::from(ts))),
        ("open".into(), ColumnData::f64_non_null(open)),
        ("high".into(), ColumnData::f64_non_null(high)),
        ("low".into(), ColumnData::f64_non_null(low)),
        ("close".into(), ColumnData::f64_non_null(close)),
        ("vwap".into(), ColumnData::f64_non_null(vwap)),
        ("volume".into(), ColumnData::f64_non_null(volume)),
        ("amount".into(), ColumnData::f64_non_null(amount)),
        ("planted_a".into(), ColumnData::f64_non_null(pa_col)),
        ("planted_b".into(), ColumnData::f64_non_null(pb_col)),
        ("noise_sig".into(), ColumnData::f64_non_null(nz_col)),
        ("regime_ctx".into(), ColumnData::f64_non_null(rg_col)),
    ])
    .unwrap();

    let cutoff = dates[cutoff_idx];
    let opts = DirectLabOptions {
        env_opts: InMemoryEnvOptions {
            symbols: None,
            fields: None,
            rename: None,
            aliases: None,
            calendar_source: None,
            calendar_dates: Some(dates.clone()),
            custom_fields: None,
            allow_custom_fields: true,
            market: "CN".into(),
            scope: "af111_112_fixture".into(),
            precomputed_symbols: None,
            cutoff: Some(cutoff),
        },
        data_range: Some((dates[0], cutoff)),
    };
    let built = AlfarsLab::from_data_table(table, opts).unwrap();
    (built.lab, dates)
}

fn make_candidate(
    name: &str,
    expression: &str,
    role: FactorRole,
    pillar: Option<&str>,
    hypothesis: Option<&str>,
    tags: Vec<&str>,
) -> DeclarativeCandidateInput {
    DeclarativeCandidateInput {
        name: name.to_string(),
        expression: expression.to_string(),
        universe: None,
        direction: "long".to_string(),
        role,
        tags: tags.into_iter().map(str::to_string).collect(),
        market: "cn_cb".to_string(),
        supersedes: None,
        revision_reason: None,
        truncation_max_diff: None,
        paper_vs_live_gap: None,
        max_peer_corr: None,
        pillar: pillar.map(str::to_string),
        hypothesis: hypothesis.map(str::to_string),
    }
}

#[test]
fn af112_persists_train_only_diagnostics_metadata_and_role_separation() {
    let dir = TempDir::new().unwrap();
    let store_dir = dir.path().join("wh");

    // 130 trading days (~2021-10-04 to ~2022-04-04), Train window ends at day 109 (leaving 20 OOS days).
    let (mut lab, dates) = build_multiyear_fixture_lab(130, 16, 109);
    let win_start = dates[4].format("%Y-%m-%d").to_string();
    let win_end = dates[109].format("%Y-%m-%d").to_string();

    let cfg = DeclarativeWarehouseConfig {
        store_dir: store_dir.clone(),
        asset_class: "cn_cb".to_string(),
        is_val_max_date: Some(win_end.clone()),
        fdr_method: "bh".to_string(),
        fdr_alpha: 0.10,
        minimum_effect: 0.05,
        desired_power: 0.50,
        min_monotonicity: 0.50,
        min_coverage: 0.50,
        min_finite_ratio: 0.80,
        require_truncation_audit: true,
        actor: "qr_af112".to_string(),
        family: "cb_alpha".to_string(),
        groups: 4,
        ic_horizon: 1,
        ic_horizons: vec![1, 5, 10, 20],
        execution: "open".to_string(),
    };
    lab.set_declarative_factor_warehouse(cfg).unwrap();

    let c_alpha_a = make_candidate(
        "val_alpha_a",
        "cs_rank(planted_a)",
        FactorRole::Alpha,
        Some("Valuation"),
        Some("Low-premium CBs outperform on 1d horizon"),
        vec!["value", "carry"],
    );
    let c_alpha_b = make_candidate(
        "mom_alpha_b",
        "cs_rank(planted_b)",
        FactorRole::Alpha,
        Some("Momentum"),
        Some("Persistent CB drift signal"),
        vec!["momentum"],
    );
    let c_noise = make_candidate(
        "noise_graveyard",
        "cs_rank(noise_sig)",
        FactorRole::Alpha,
        Some("Experimental"),
        Some("Pure random baseline expected to fail"),
        vec!["noise"],
    );
    let mut c_ctx = make_candidate(
        "regime_vol_ctx",
        "regime_ctx",
        FactorRole::Context,
        Some("Regime"),
        Some("Non-monotonic volatility regime state"),
        vec!["regime", "state"],
    );
    // Even if caller supplies paper_vs_live_gap on a context factor, it MUST be forced to None.
    c_ctx.paper_vs_live_gap = Some(0.05);

    let opts = DeclarativeBatchOptions {
        window: Some((win_start.clone(), win_end.clone())),
        train_end: Some(win_end.clone()),
        ..Default::default()
    };
    let report =
        run_declarative_test_batch(&mut lab, &[c_alpha_a, c_alpha_b, c_noise, c_ctx], &opts)
            .unwrap();

    assert_eq!(report.m_cum, 3);

    // 1. Admitted Alpha A: full Train-only diagnostics + metadata + tol=0.0 truncation
    let rec_a = report
        .entries
        .iter()
        .find(|r| r.display_name == "val_alpha_a")
        .unwrap();
    assert_eq!(
        rec_a.lifecycle,
        DeclarativeLifecycle::Registered,
        "val_alpha_a rejected: {:?}",
        rec_a.admission_rejections
    );
    assert_eq!(rec_a.truncation_max_diff, Some(0.0));
    assert_eq!(rec_a.pillar.as_deref(), Some("Valuation"));
    assert_eq!(
        rec_a.hypothesis.as_deref(),
        Some("Low-premium CBs outperform on 1d horizon")
    );
    assert!(rec_a.distribution_summary.is_none());

    // ic_decay covers (1, 5, 10, 20) and horizon 1 matches primary mean_ic
    let decay_a = rec_a.ic_decay.as_ref().expect("alpha ic_decay populated");
    for h in [1usize, 5, 10, 20] {
        let hs = decay_a.get(&h).expect("horizon present in ic_decay");
        assert!(hs.days > 0, "horizon {h} should have scored days");
        assert!(hs.mean_ic.is_finite(), "horizon {h} mean_ic finite");
        assert!(hs.ann_icir.is_finite(), "horizon {h} ann_icir finite");
        assert!(hs.hac_t.is_finite(), "horizon {h} hac_t finite");
        assert!(hs.p_value.is_finite(), "horizon {h} p_value finite");
        assert!(hs.win_rate.is_finite(), "horizon {h} win_rate finite");
    }
    let h1_mean = decay_a.get(&1).unwrap().mean_ic;
    assert!(
        (h1_mean - rec_a.mean_ic.unwrap()).abs() < 1e-12,
        "primary mean_ic must match horizon=1 exactly"
    );

    // rank_autocorr populated and bounded in [-1, 1]
    let rac_a = rec_a.rank_autocorr.expect("rank_autocorr populated");
    assert!(rac_a.is_finite() && (-1.0..=1.0).contains(&rac_a));

    // yearly_ic covers both 2021 and 2022
    let yic_a = rec_a.yearly_ic.as_ref().expect("yearly_ic populated");
    assert!(yic_a.contains_key("2021"), "yearly_ic missing 2021");
    assert!(yic_a.contains_key("2022"), "yearly_ic missing 2022");
    for (yr, st) in yic_a {
        assert!(st.days > 0, "year {yr} days > 0");
        assert!(st.mean_ic.is_finite());
        assert!(st.ann_icir.is_finite());
        assert!((0.0..=1.0).contains(&st.win_rate));
    }

    // quantile_profile curves strictly <= eval_window.1 and aligned in length
    let qp_a = rec_a
        .quantile_profile
        .as_ref()
        .expect("quantile_profile populated");
    assert_eq!(qp_a.groups, 4);
    assert_eq!(qp_a.buckets.len(), 4);
    assert_eq!(qp_a.buckets[0].bucket, 1);
    assert_eq!(qp_a.buckets[3].bucket, 4);
    assert!(!qp_a.dates.is_empty());
    assert!(
        qp_a.dates.iter().all(|d| d.as_str() <= win_end.as_str()),
        "all quantile_profile dates must be <= eval_window.1 ({win_end})"
    );
    assert_eq!(qp_a.cum_bucket_nav.len(), 4);
    for nav_curve in &qp_a.cum_bucket_nav {
        assert_eq!(nav_curve.len(), qp_a.dates.len());
        assert!(nav_curve.iter().all(|v| v.is_finite()));
    }
    assert_eq!(qp_a.cum_rank_ic.len(), qp_a.dates.len());
    assert!(qp_a.cum_rank_ic.iter().all(|v| v.is_finite()));

    // nearest_peers populated and sorted by descending |spearman_corr|
    assert!(
        !rec_a.nearest_peers.is_empty(),
        "val_alpha_a should have admitted peers"
    );
    for w in rec_a.nearest_peers.windows(2) {
        assert!(w[0].spearman_corr.abs() >= w[1].spearman_corr.abs() - 1e-12);
    }

    // 2. Rejected graveyard alpha STILL persists diagnostics & admission_rejections
    let rec_noise = report
        .entries
        .iter()
        .find(|r| r.display_name == "noise_graveyard")
        .unwrap();
    assert_eq!(
        rec_noise.lifecycle,
        DeclarativeLifecycle::Rejected,
        "noise_graveyard unexpectedly admitted: mean_ic={:?}, q={:?}, mono={:?}, power={:?}",
        rec_noise.mean_ic,
        rec_noise.adjusted_q_value,
        rec_noise.monotonicity,
        rec_noise.power_status,
    );
    assert!(!rec_noise.admission_rejections.is_empty());
    assert_eq!(rec_noise.pillar.as_deref(), Some("Experimental"));
    assert!(rec_noise.ic_decay.is_some());
    assert!(rec_noise.rank_autocorr.is_some());
    assert!(rec_noise.yearly_ic.is_some());
    assert!(rec_noise.quantile_profile.is_some());
    assert!(!rec_noise.nearest_peers.is_empty());

    // 3. Context factor: ALL directional fields strictly None + distribution_summary populated
    let rec_ctx = report
        .entries
        .iter()
        .find(|r| r.display_name == "regime_vol_ctx")
        .unwrap();
    assert_eq!(rec_ctx.role, FactorRole::Context);
    assert_eq!(rec_ctx.lifecycle, DeclarativeLifecycle::Registered);
    assert_eq!(rec_ctx.truncation_max_diff, Some(0.0));
    assert_eq!(rec_ctx.pillar.as_deref(), Some("Regime"));
    assert!(rec_ctx.mean_ic.is_none());
    assert!(rec_ctx.hac_t.is_none());
    assert!(rec_ctx.raw_p_value.is_none());
    assert!(rec_ctx.adjusted_q_value.is_none());
    assert!(rec_ctx.monotonicity.is_none());
    assert!(rec_ctx.paper_return_ann.is_none());
    assert!(rec_ctx.live_return_ann.is_none());
    assert!(rec_ctx.paper_vs_live_gap.is_none());
    assert!(rec_ctx.ic_decay.is_none());
    assert!(rec_ctx.yearly_ic.is_none());
    assert!(rec_ctx.quantile_profile.is_none());
    assert!(rec_ctx.rank_autocorr.is_some());
    assert!(!rec_ctx.nearest_peers.is_empty());

    let dist = rec_ctx
        .distribution_summary
        .as_ref()
        .expect("context distribution_summary populated");
    let (p05, p25, p50, p75, p95) = (
        dist.p05.unwrap(),
        dist.p25.unwrap(),
        dist.p50.unwrap(),
        dist.p75.unwrap(),
        dist.p95.unwrap(),
    );
    assert!(p05 <= p25 && p25 <= p50 && p50 <= p75 && p75 <= p95);
    assert!(dist.skew.is_some_and(f64::is_finite));
    assert!(dist.kurtosis.is_some_and(f64::is_finite));
    assert!(dist.yearly_coverage.contains_key("2021"));
    assert!(dist.yearly_coverage.contains_key("2022"));
    assert!(
        dist.yearly_coverage
            .values()
            .all(|&c| (0.0..=1.0).contains(&c) && c > 0.5)
    );

    // 4. Policy revision MUST preserve pillar, hypothesis, and persisted diagnostics
    let wh = lab.declarative_factor_warehouse().unwrap();
    let rev = wh
        .revise_policy(
            "cb_alpha",
            "bh",
            0.05,
            0.05,
            0.50,
            Some(0.50),
            "qr_reviewer",
            "tighten alpha",
        )
        .unwrap();
    let updated_a = rev
        .lifecycle_updates
        .iter()
        .find(|r| r.display_name == "val_alpha_a")
        .unwrap();
    assert_eq!(updated_a.pillar.as_deref(), Some("Valuation"));
    assert_eq!(
        updated_a.hypothesis.as_deref(),
        Some("Low-premium CBs outperform on 1d horizon")
    );
    assert!(updated_a.ic_decay.is_some());
    assert!(updated_a.yearly_ic.is_some());
    assert!(updated_a.quantile_profile.is_some());
    assert!(updated_a.rank_autocorr.is_some());
    assert!(!updated_a.nearest_peers.is_empty());
}

#[test]
fn af111_standalone_readonly_discovery_filtering_corr_reload_and_guards() {
    let dir = TempDir::new().unwrap();
    let store_dir = dir.path().join("wh_multi");

    // Populate asset_class = "cn_cb" via AlfarsLab
    let (mut lab_cb, dates) = build_multiyear_fixture_lab(110, 16, 100);
    let win_start = dates[4].format("%Y-%m-%d").to_string();
    let win_end = dates[100].format("%Y-%m-%d").to_string();

    lab_cb
        .set_declarative_factor_warehouse(DeclarativeWarehouseConfig {
            store_dir: store_dir.clone(),
            asset_class: "cn_cb".to_string(),
            is_val_max_date: Some(win_end.clone()),
            fdr_method: "bh".to_string(),
            fdr_alpha: 0.10,
            minimum_effect: 0.05,
            desired_power: 0.50,
            min_monotonicity: 0.50,
            min_coverage: 0.50,
            min_finite_ratio: 0.80,
            require_truncation_audit: true,
            actor: "qr_cb".to_string(),
            family: "cb_alpha".to_string(),
            groups: 4,
            ic_horizon: 1,
            ic_horizons: vec![1, 5, 10],
            execution: "open".to_string(),
        })
        .unwrap();

    let batch1_cands = vec![
        make_candidate(
            "cb_val_1",
            "cs_rank(planted_a)",
            FactorRole::Alpha,
            Some("Valuation"),
            Some("Convertible premium mean reversion"),
            vec!["value"],
        ),
        make_candidate(
            "cb_noise_1",
            "cs_rank(noise_sig)",
            FactorRole::Alpha,
            Some("Noise"),
            Some("Control noise factor"),
            vec!["control"],
        ),
        make_candidate(
            "cb_ctx_1",
            "regime_ctx",
            FactorRole::Context,
            Some("Regime"),
            Some("Cross-sectional volatility dispersion"),
            vec!["regime"],
        ),
    ];
    let opts = DeclarativeBatchOptions {
        window: Some((win_start.clone(), win_end.clone())),
        train_end: Some(win_end.clone()),
        ..Default::default()
    };
    run_declarative_test_batch(&mut lab_cb, &batch1_cands, &opts).unwrap();

    // Populate a second asset_class = "cn_ashare" (via reserve) + an unrelated empty directory
    let wh_ashare = DeclarativeFactorWarehouse::new(DeclarativeWarehouseConfig {
        store_dir: store_dir.clone(),
        asset_class: "cn_ashare".to_string(),
        ..Default::default()
    })
    .unwrap();
    wh_ashare
        .reserve(&make_candidate(
            "ashare_val",
            "cs_rank(close)",
            FactorRole::Alpha,
            Some("Value"),
            None,
            vec!["equity"],
        ))
        .unwrap();
    fs::create_dir_all(store_dir.join("not_a_warehouse")).unwrap();

    // 1. Multi-asset discovery
    let assets = DeclarativeFactorWarehouse::list_asset_classes(&store_dir).unwrap();
    assert_eq!(assets, vec!["cn_ashare".to_string(), "cn_cb".to_string()]);

    // Nonexistent store_dir & asset_class MUST fail closed
    let missing_dir = dir.path().join("does_not_exist");
    assert!(DeclarativeFactorWarehouse::list_asset_classes(&missing_dir).is_err());
    assert!(DeclarativeFactorWarehouse::open_readonly(missing_dir, "cn_cb").is_err());
    assert!(DeclarativeFactorWarehouse::open_readonly(store_dir.clone(), "unknown_asset").is_err());

    // 2. Standalone read-only handle (zero AlfarsLab needed!)
    let ro = DeclarativeFactorWarehouse::open_readonly(store_dir.clone(), "cn_cb").unwrap();
    assert!(ro.is_read_only());

    // 3. Read-only mutation guards fail closed
    let reserve_err = ro
        .reserve(&make_candidate(
            "forbidden",
            "cs_rank(close)",
            FactorRole::Alpha,
            None,
            None,
            vec![],
        ))
        .unwrap_err();
    assert!(
        reserve_err.to_string().to_lowercase().contains("read-only"),
        "expected read-only error, got: {reserve_err}"
    );
    let revise_err = ro
        .revise_policy("cb_alpha", "bh", 0.05, 0.02, 0.80, None, "a", "r")
        .unwrap_err();
    assert!(revise_err.to_string().to_lowercase().contains("read-only"));

    // 4. summary()
    let sum = ro.summary().unwrap();
    assert_eq!(sum.asset_class, "cn_cb");
    assert_eq!(sum.is_val_max_date.as_deref(), Some(win_end.as_str()));
    assert_eq!(sum.admitted_alpha_count, 1);
    assert_eq!(sum.admitted_context_count, 1);
    assert_eq!(sum.graveyard_count, 1);
    assert_eq!(sum.total_releases, 3);
    assert_eq!(sum.m_cum, 2);
    assert!(!sum.active_policies.is_empty());
    assert!(sum.last_updated_micros > 0);
    assert!(sum.last_updated_iso.is_some());

    // 5. list_filtered: pillar (case-insensitive exact) + search (case-insensitive substring)
    let by_pillar = ro
        .list_filtered(
            "any",
            "any",
            None,
            None,
            None,
            Some("valuation"),
            None,
            None,
            50,
        )
        .unwrap();
    assert_eq!(by_pillar.records.len(), 1);
    assert_eq!(by_pillar.records[0].display_name, "cb_val_1");

    let by_hyp_search = ro
        .list_filtered(
            "any",
            "any",
            None,
            None,
            None,
            None,
            Some("DISPERSION"),
            None,
            50,
        )
        .unwrap();
    assert_eq!(by_hyp_search.records.len(), 1);
    assert_eq!(by_hyp_search.records[0].display_name, "cb_ctx_1");

    let by_expr_search = ro
        .list_filtered(
            "rejected",
            "any",
            None,
            None,
            Some(FactorRole::Alpha),
            None,
            Some("noise_sig"),
            None,
            50,
        )
        .unwrap();
    assert_eq!(by_expr_search.records.len(), 1);
    assert_eq!(by_expr_search.records[0].display_name, "cb_noise_1");

    // 6. Persisted corr_matrix & corr_matrix_with_meta (zero market data!)
    let cm_reg = corr_matrix_report(&ro, None, "registered")
        .unwrap()
        .expect("2 registered factors");
    assert_eq!(cm_reg.names.len(), 2);
    assert_eq!(cm_reg.method, FactorCorrMethod::Spearman);
    assert_eq!(cm_reg.values.len(), 4);
    assert!(cm_reg.max_abs_offdiag.is_finite());

    // Only 1 registered alpha right now -> corr_matrix_report(Some(Alpha), "registered") returns Ok(None)
    assert!(
        corr_matrix_report(&ro, Some(FactorRole::Alpha), "registered")
            .unwrap()
            .is_none()
    );

    // 7. reload() returns false when unchanged, then picks up offline batch2 writes seamlessly!
    assert!(!ro.reload().unwrap());

    let batch2_cands = vec![make_candidate(
        "cb_mom_2",
        "cs_rank(planted_b)",
        FactorRole::Alpha,
        Some("Momentum"),
        Some("Second admitted alpha added offline"),
        vec!["momentum"],
    )];
    run_declarative_test_batch(&mut lab_cb, &batch2_cands, &opts).unwrap();

    assert!(
        ro.reload().unwrap(),
        "reload() should detect offline atomic commit"
    );
    assert!(
        !ro.reload().unwrap(),
        "second reload() with no new write should be false"
    );

    let sum_after = ro.summary().unwrap();
    assert_eq!(sum_after.admitted_alpha_count, 2);
    assert_eq!(sum_after.total_releases, 4);
    assert_eq!(sum_after.m_cum, 3);

    // Now there are 2 registered alphas -> alpha-only corr_matrix_with_meta is populated!
    let cm_alpha = ro
        .corr_matrix_with_meta(Some(FactorRole::Alpha), "registered")
        .unwrap()
        .expect("2 registered alphas after batch2");
    assert_eq!(cm_alpha.release_ids.len(), 2);
    assert_eq!(cm_alpha.display_names.len(), 2);
    assert_eq!(cm_alpha.pillars.len(), 2);
    assert_eq!(cm_alpha.method, "spearman");
    assert_eq!(cm_alpha.computed_window, Some((win_start, win_end)));
    assert!(cm_alpha.max_abs_offdiag.is_finite());
}

#[test]
fn af112_v1_schema_json_loads_backward_compatibly() {
    let dir = TempDir::new().unwrap();
    let store_dir = dir.path().join("wh_v1");
    let asset_dir = store_dir.join("legacy_asset");
    fs::create_dir_all(&asset_dir).unwrap();

    // Minimal v1 JSON file lacking all v2 fields (pillar, hypothesis, ic_decay, rank_autocorr,
    // yearly_ic, quantile_profile, nearest_peers, distribution_summary, is_val_max_date,
    // last_updated_micros, corr_snapshot).
    let v1_json = r#"{
      "schema_version": 1,
      "asset_class": "legacy_asset",
      "next_factor_id": 2,
      "next_event_seq": 2,
      "policies": {},
      "current": {
        "rel_v1_001": {
          "release_id": "rel_v1_001",
          "definition_id": "def_v1_001",
          "display_name": "legacy_alpha",
          "expression": "cs_rank(close)",
          "canonical_ast_hash": "hash_v1",
          "universe": "default",
          "direction": "long",
          "role": "alpha",
          "asset_class": "legacy_asset",
          "alias_count": 1,
          "tags": ["legacy"],
          "factor_id": 1,
          "family_id": "fam_v1",
          "policy_id": "pol_v1",
          "cohort_id": null,
          "attempt_id": null,
          "warehouse_batch_id": "batch_v1",
          "decision_event_id": "evt_v1",
          "decision": "register",
          "admission_rejections": [],
          "lifecycle": "registered",
          "freshness": "valid",
          "disposition": "registered",
          "eval_window": ["2020-01-02", "2021-12-31"],
          "mean_ic": 0.04,
          "hac_t": 3.2,
          "raw_p_value": 0.001,
          "effective_p_value": 0.001,
          "adjusted_q_value": 0.005,
          "observed_effect": 0.04,
          "minimum_effect": 0.02,
          "meets_minimum_effect": true,
          "monotonicity": 0.9,
          "coverage": 0.98,
          "finite_ratio": 0.99,
          "truncation_max_diff": 0.0,
          "paper_return_ann": 0.12,
          "live_return_ann": 0.10,
          "paper_vs_live_gap": 0.02,
          "max_peer_corr": null,
          "power_status": "adequate",
          "out_of_sample_verdict": "fresh",
          "m_cum": 1,
          "actor": "legacy_qr",
          "reason": "v1 import",
          "event_sequence": 1,
          "at_micros": 1700000000000000,
          "is_current": true
        }
      },
      "history": {},
      "aliases": {},
      "def_universe_to_release": {},
      "alpha_attempts": [],
      "external_ledger_trials": {},
      "tested_windows": []
    }"#;
    fs::write(asset_dir.join("factor_warehouse_v1.json"), v1_json).unwrap();

    let ro = DeclarativeFactorWarehouse::open_readonly(store_dir, "legacy_asset").unwrap();
    let rec = ro.get("rel_v1_001").unwrap();
    assert_eq!(rec.display_name, "legacy_alpha");
    assert!(rec.pillar.is_none());
    assert!(rec.hypothesis.is_none());
    assert!(rec.ic_decay.is_none());
    assert!(rec.rank_autocorr.is_none());
    assert!(rec.yearly_ic.is_none());
    assert!(rec.quantile_profile.is_none());
    assert!(rec.nearest_peers.is_empty());
    assert!(rec.distribution_summary.is_none());

    let sum = ro.summary().unwrap();
    assert_eq!(sum.admitted_alpha_count, 1);
    assert_eq!(sum.total_releases, 1);
    assert_eq!(sum.last_updated_micros, 1_700_000_000_000_000);
    assert!(sum.last_updated_iso.is_some());
    assert!(corr_matrix_report(&ro, None, "any").unwrap().is_none());
}
