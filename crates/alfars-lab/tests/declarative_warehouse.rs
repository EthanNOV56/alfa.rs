//! Integration tests for AF-107: Declarative, asset-agnostic FactorWarehouse
//! on `from_data_spec` / in-memory `AlfarsLab` with tiered `alpha`/`context` roles,
//! shared `TrialLedger` `M_cum` denominator, anti-snooping, OOS firewall, and
//! policy revision.
//!
//! All panels in this file are explicitly labeled synthetic mathematical fixtures.

use arrow::array::StringArray;
use chrono::{Datelike, Duration, NaiveDate};
use tempfile::TempDir;

use alfars_data::panel::dataspec::{ColumnData, DataTable, InMemoryEnvOptions};
use alfars_lab::data::DirectLabOptions;
use alfars_lab::governance::declarative_warehouse::{
    DeclarativeBatchOptions, DeclarativeCandidateInput, DeclarativeFreshness, DeclarativeLifecycle,
    DeclarativeOosVerdict, DeclarativeWarehouseConfig, FactorRole, run_declarative_test_batch,
};
use alfars_lab::governance::trial_ledger::{
    FactorTrialRecord, TrialLedgerConfig, TrialLedgerMode, TrialScopeKey, TrialSplitRole,
};
use alfars_lab::{AlfarsLab, LabError};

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

fn build_fixture_lab(
    n_days: usize,
    n_syms: usize,
    cutoff_idx: usize,
) -> (AlfarsLab, Vec<NaiveDate>) {
    let dates = business_dates(NaiveDate::from_ymd_opt(2022, 1, 3).unwrap(), n_days);
    let syms: Vec<String> = (1..=n_syms).map(|i| format!("CB{i:04}.SH")).collect();
    let mut rng = Lcg(0xAF10_7001);

    let mut planted = vec![0.0_f64; n_days * n_syms];
    let mut noise = vec![0.0_f64; n_days * n_syms];
    let mut regime = vec![0.0_f64; n_days * n_syms];
    let mut prices = vec![100.0_f64; n_days * n_syms];

    for t in 0..n_days {
        for i in 0..n_syms {
            let p = rng.next_f64();
            let n = rng.next_f64();
            planted[t * n_syms + i] = p;
            noise[t * n_syms + i] = n;
            regime[t * n_syms + i] = p.abs() + 0.25;
            if t >= 2 {
                // Strictly causal 1-session lag: signal observed at close of t-2 executes at t-1
                // and earns forward return from t-1 -> t.
                let sig_lag2 = planted[(t - 2) * n_syms + i];
                let ret = 0.015 * sig_lag2 + 0.004 * rng.next_f64();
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
    let mut p_col = Vec::with_capacity(total);
    let mut n_col = Vec::with_capacity(total);
    let mut r_col = Vec::with_capacity(total);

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
            p_col.push(planted[t * n_syms + i]);
            n_col.push(noise[t * n_syms + i]);
            r_col.push(regime[t * n_syms + i]);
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
        ("planted_alpha".into(), ColumnData::f64_non_null(p_col)),
        ("noise_alpha".into(), ColumnData::f64_non_null(n_col)),
        ("regime_ctx".into(), ColumnData::f64_non_null(r_col)),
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
            scope: "cn_cb_test".into(),
            precomputed_symbols: None,
            cutoff: Some(cutoff),
        },
        data_range: Some((dates[0], cutoff)),
    };
    let built = AlfarsLab::from_data_table(table, opts).unwrap();
    (built.lab, dates)
}

#[test]
fn af107_declarative_warehouse_end_to_end_roles_ledger_and_firewall() {
    let dir = TempDir::new().unwrap();
    let wh_dir = dir.path().join("wh");
    let ledger_dir = dir.path().join("ledger");

    let (mut lab, dates) = build_fixture_lab(80, 16, 79);
    let win_start = dates[4].format("%Y-%m-%d").to_string();
    let win_end = dates[79].format("%Y-%m-%d").to_string();

    let wh_cfg = DeclarativeWarehouseConfig {
        store_dir: wh_dir.clone(),
        asset_class: "cn_cb".into(),
        is_val_max_date: Some(win_end.clone()),
        fdr_method: "bh".into(),
        fdr_alpha: 0.10,
        minimum_effect: 0.05,
        desired_power: 0.50,
        min_monotonicity: 0.50,
        min_coverage: 0.50,
        min_finite_ratio: 0.80,
        require_truncation_audit: true,
        actor: "qr_test".into(),
        family: "cb_alpha".into(),
        groups: 4,
        ic_horizon: 1,
        ic_horizons: vec![1, 5, 10, 20],
        execution: "open".into(),
    };
    lab.set_declarative_factor_warehouse(wh_cfg).unwrap();

    lab.set_trial_ledger(TrialLedgerConfig {
        store_dir: ledger_dir,
        mode: TrialLedgerMode::Record,
        asset_class: "cn_cb".into(),
        is_val_max_date: Some(win_end.clone()),
    })
    .unwrap();

    // Seed 1 prior external trial in TrialLedger
    lab.record_factor_trial(FactorTrialRecord {
        dataset_fingerprint: "cn_cb".into(),
        eval_window: (win_start.clone(), win_end.clone()),
        label_spec: "fwd_ret(open,1)".into(),
        canonical_expr_ast_hash: "external_prior_hash_001".into(),
        factor_name: "external_prior".into(),
        mean_ic: 0.001,
        hac_t: 0.1,
        p_value: 0.92,
        recorded_at: "2026-12-01T00:00:00Z".into(),
    })
    .unwrap();

    let c_good = DeclarativeCandidateInput {
        name: "planted_good".into(),
        expression: "cs_rank(planted_alpha)".into(),
        universe: None,
        direction: "long".into(),
        role: FactorRole::Alpha,
        pillar: None,
        hypothesis: None,
        tags: vec!["value".into()],
        market: "cn_cb".into(),
        supersedes: None,
        revision_reason: None,
        truncation_max_diff: None,
        paper_vs_live_gap: None,
        max_peer_corr: None,
    };
    let c_alias = DeclarativeCandidateInput {
        name: "planted_good_alias".into(),
        expression: "cs_rank( (planted_alpha) )".into(),
        ..c_good.clone()
    };
    let c_noise = DeclarativeCandidateInput {
        name: "noise_alpha".into(),
        expression: "cs_rank(noise_alpha)".into(),
        ..c_good.clone()
    };
    let c_ctx = DeclarativeCandidateInput {
        name: "regime_ctx".into(),
        expression: "regime_ctx".into(),
        role: FactorRole::Context,
        tags: vec!["regime".into()],
        ..c_good.clone()
    };

    let opts = DeclarativeBatchOptions {
        window: Some((win_start.clone(), win_end.clone())),
        train_end: Some(win_end.clone()),
        ..Default::default()
    };
    let report =
        run_declarative_test_batch(&mut lab, &[c_good.clone(), c_alias, c_noise, c_ctx], &opts)
            .unwrap();

    // 1 external + 2 unique alpha candidates (alias + context do not inflate alpha M_cum)
    assert_eq!(report.m_cum, 3);
    let good = report
        .entries
        .iter()
        .find(|e| e.display_name == "planted_good")
        .unwrap();
    assert_eq!(
        good.lifecycle,
        DeclarativeLifecycle::Registered,
        "expected planted_good registered, got rejections={:?}, mean_ic={:?}, q={:?}, mono={:?}, trunc={:?}",
        good.admission_rejections,
        good.mean_ic,
        good.adjusted_q_value,
        good.monotonicity,
        good.truncation_max_diff,
    );
    assert_eq!(good.freshness, DeclarativeFreshness::Valid);
    assert_eq!(good.truncation_max_diff, Some(0.0));
    assert_eq!(
        good.out_of_sample_verdict,
        Some(DeclarativeOosVerdict::Fresh)
    );

    let noise = report
        .entries
        .iter()
        .find(|e| e.display_name == "noise_alpha")
        .unwrap();
    assert_eq!(noise.lifecycle, DeclarativeLifecycle::Rejected);
    assert!(!noise.admission_rejections.is_empty());

    let ctx = report
        .entries
        .iter()
        .find(|e| e.display_name == "regime_ctx")
        .unwrap();
    assert_eq!(ctx.role, FactorRole::Context);
    assert_eq!(ctx.lifecycle, DeclarativeLifecycle::Registered);
    assert_eq!(ctx.truncation_max_diff, Some(0.0));

    // Shared TrialLedger denominator must equal 3
    let scope = TrialScopeKey {
        asset_class: "cn_cb".into(),
        split_role: TrialSplitRole::Train,
        window_start: win_start.clone(),
        window_end: win_end.clone(),
    };
    let ledger = lab.query_factor_ledger(&scope).unwrap();
    assert_eq!(ledger.m_cum, 3);

    // OOS firewall: train_end < window.1 must fail closed with Lookahead
    let bad_opts = DeclarativeBatchOptions {
        window: Some((win_start, win_end)),
        train_end: Some(dates[20].format("%Y-%m-%d").to_string()),
        ..Default::default()
    };
    let err = run_declarative_test_batch(&mut lab, &[c_good], &bad_opts).unwrap_err();
    assert!(matches!(err, LabError::Lookahead { .. }));
}

fn build_fixture_lab_with_cutoff(
    start: NaiveDate,
    n_days: usize,
    n_syms: usize,
    cutoff: NaiveDate,
) -> (AlfarsLab, Vec<NaiveDate>) {
    let dates = business_dates(start, n_days);
    let syms: Vec<String> = (1..=n_syms).map(|i| format!("CB{i:04}.SH")).collect();
    let mut rng = Lcg(0xAF11_0001);

    let mut planted = vec![0.0_f64; n_days * n_syms];
    let mut regime = vec![0.0_f64; n_days * n_syms];
    let mut prices = vec![100.0_f64; n_days * n_syms];

    for t in 0..n_days {
        for i in 0..n_syms {
            let p = rng.next_f64();
            planted[t * n_syms + i] = p;
            regime[t * n_syms + i] = p.abs() + 0.25;
            if t >= 2 {
                let sig_lag2 = planted[(t - 2) * n_syms + i];
                let ret = 0.015 * sig_lag2 + 0.004 * rng.next_f64();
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
    let mut p_col = Vec::with_capacity(total);
    let mut r_col = Vec::with_capacity(total);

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
            p_col.push(planted[t * n_syms + i]);
            r_col.push(regime[t * n_syms + i]);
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
        ("planted_alpha".into(), ColumnData::f64_non_null(p_col)),
        ("regime_ctx".into(), ColumnData::f64_non_null(r_col)),
    ])
    .expect("fixture DataTable");

    let last_trading = *dates.last().expect("non-empty fixture dates");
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
            scope: "cn_cb_af110".into(),
            precomputed_symbols: None,
            cutoff: Some(cutoff),
        },
        data_range: Some((dates[0], last_trading.min(cutoff))),
    };
    let built = AlfarsLab::from_data_table(table, opts).expect("fixture AlfarsLab");
    (built.lab, dates)
}

#[test]
fn af110_weekend_window_end_snaps_downward_and_matches_friday_parity() {
    // 80 business days starting Monday 2022-09-12 ends on Friday 2022-12-30;
    // Saturday 2022-12-31 is a non-trading calendar boundary.
    let start = NaiveDate::from_ymd_opt(2022, 9, 12).unwrap();
    let friday = NaiveDate::from_ymd_opt(2022, 12, 30).unwrap();
    let saturday = NaiveDate::from_ymd_opt(2022, 12, 31).unwrap();

    let dir = TempDir::new().unwrap();
    let (mut lab_sat, dates) = build_fixture_lab_with_cutoff(start, 80, 16, saturday);
    assert_eq!(*dates.last().unwrap(), friday);
    let (mut lab_fri, _) = build_fixture_lab_with_cutoff(start, 80, 16, saturday);

    let win_start = dates[4].format("%Y-%m-%d").to_string();
    let sat_str = "2022-12-31".to_string();
    let fri_str = "2022-12-30".to_string();

    let make_cfg = |wh_sub: &str| DeclarativeWarehouseConfig {
        store_dir: dir.path().join(wh_sub),
        asset_class: "cn_cb".into(),
        is_val_max_date: Some(sat_str.clone()),
        fdr_method: "bh".into(),
        fdr_alpha: 0.10,
        minimum_effect: 0.05,
        desired_power: 0.50,
        min_monotonicity: 0.50,
        min_coverage: 0.50,
        min_finite_ratio: 0.80,
        require_truncation_audit: true,
        actor: "qr_af110".into(),
        family: "cb_alpha".into(),
        groups: 4,
        ic_horizon: 1,
        ic_horizons: vec![1, 5, 10, 20],
        execution: "open".into(),
    };
    lab_sat
        .set_declarative_factor_warehouse(make_cfg("wh_sat"))
        .unwrap();
    lab_fri
        .set_declarative_factor_warehouse(make_cfg("wh_fri"))
        .unwrap();

    lab_sat
        .set_trial_ledger(TrialLedgerConfig {
            store_dir: dir.path().join("ledger_sat"),
            mode: TrialLedgerMode::Record,
            asset_class: "cn_cb".into(),
            is_val_max_date: Some(sat_str.clone()),
        })
        .unwrap();
    lab_fri
        .set_trial_ledger(TrialLedgerConfig {
            store_dir: dir.path().join("ledger_fri"),
            mode: TrialLedgerMode::Record,
            asset_class: "cn_cb".into(),
            is_val_max_date: Some(sat_str.clone()),
        })
        .unwrap();

    let c_alpha = DeclarativeCandidateInput {
        name: "planted_good".into(),
        expression: "cs_rank(planted_alpha)".into(),
        universe: None,
        direction: "long".into(),
        role: FactorRole::Alpha,
        pillar: None,
        hypothesis: None,
        tags: vec!["value".into()],
        market: "cn_cb".into(),
        supersedes: None,
        revision_reason: None,
        truncation_max_diff: None,
        paper_vs_live_gap: None,
        max_peer_corr: None,
    };
    let c_ctx = DeclarativeCandidateInput {
        name: "regime_ctx".into(),
        expression: "regime_ctx".into(),
        role: FactorRole::Context,
        tags: vec!["regime".into()],
        ..c_alpha.clone()
    };

    let rep_sat = run_declarative_test_batch(
        &mut lab_sat,
        &[c_alpha.clone(), c_ctx.clone()],
        &DeclarativeBatchOptions {
            window: Some((win_start.clone(), sat_str.clone())),
            ..Default::default()
        },
    )
    .unwrap();
    let rep_fri = run_declarative_test_batch(
        &mut lab_fri,
        &[c_alpha.clone(), c_ctx.clone()],
        &DeclarativeBatchOptions {
            window: Some((win_start.clone(), fri_str.clone())),
            ..Default::default()
        },
    )
    .unwrap();

    assert_eq!(
        rep_sat.eval_window,
        Some((win_start.clone(), fri_str.clone()))
    );
    assert_eq!(rep_sat.eval_window, rep_fri.eval_window);
    assert_eq!(rep_sat.m_cum, 1);
    assert_eq!(rep_fri.m_cum, 1);

    for name in ["planted_good", "regime_ctx"] {
        let sat_rec = rep_sat
            .entries
            .iter()
            .find(|e| e.display_name == name)
            .unwrap();
        let fri_rec = rep_fri
            .entries
            .iter()
            .find(|e| e.display_name == name)
            .unwrap();
        assert_eq!(
            sat_rec.lifecycle,
            DeclarativeLifecycle::Registered,
            "{name} rejected: {:?} ({})",
            sat_rec.admission_rejections,
            sat_rec.reason
        );
        assert_eq!(sat_rec.lifecycle, fri_rec.lifecycle);
        assert_eq!(sat_rec.freshness, fri_rec.freshness);
        assert_eq!(sat_rec.admission_rejections, fri_rec.admission_rejections);
        assert_eq!(sat_rec.mean_ic, fri_rec.mean_ic);
        assert_eq!(sat_rec.hac_t, fri_rec.hac_t);
        assert_eq!(sat_rec.raw_p_value, fri_rec.raw_p_value);
        assert_eq!(sat_rec.effective_p_value, fri_rec.effective_p_value);
        assert_eq!(sat_rec.adjusted_q_value, fri_rec.adjusted_q_value);
        assert_eq!(sat_rec.monotonicity, fri_rec.monotonicity);
        assert_eq!(sat_rec.coverage, fri_rec.coverage);
        assert_eq!(sat_rec.finite_ratio, fri_rec.finite_ratio);
        assert_eq!(sat_rec.truncation_max_diff, fri_rec.truncation_max_diff);
        assert_eq!(sat_rec.paper_return_ann, fri_rec.paper_return_ann);
        assert_eq!(sat_rec.live_return_ann, fri_rec.live_return_ann);
    }

    // Zero TrialLedger pollution (single valid alpha entry with p < 0.05)
    let ledger = lab_sat
        .query_factor_ledger(&TrialScopeKey {
            asset_class: "cn_cb".into(),
            split_role: TrialSplitRole::Train,
            window_start: String::new(),
            window_end: String::new(),
        })
        .unwrap();
    assert_eq!(ledger.m_cum, 1);
    assert!(ledger.entries[0].record.p_value < 0.05);

    // Mid-panel weekend window[1] < lab.cutoff (Saturday 2022-12-17 -> Friday 2022-12-16)
    let (mut lab_mid_sat, _) = build_fixture_lab_with_cutoff(start, 80, 16, saturday);
    let (mut lab_mid_fri, _) = build_fixture_lab_with_cutoff(start, 80, 16, saturday);
    lab_mid_sat
        .set_declarative_factor_warehouse(make_cfg("wh_mid_sat"))
        .unwrap();
    lab_mid_fri
        .set_declarative_factor_warehouse(make_cfg("wh_mid_fri"))
        .unwrap();
    let rep_mid_sat = run_declarative_test_batch(
        &mut lab_mid_sat,
        std::slice::from_ref(&c_alpha),
        &DeclarativeBatchOptions {
            window: Some((win_start.clone(), "2022-12-17".into())),
            ..Default::default()
        },
    )
    .unwrap();
    let rep_mid_fri = run_declarative_test_batch(
        &mut lab_mid_fri,
        std::slice::from_ref(&c_alpha),
        &DeclarativeBatchOptions {
            window: Some((win_start.clone(), "2022-12-16".into())),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rep_mid_sat.eval_window, rep_mid_fri.eval_window);
    assert_eq!(
        rep_mid_sat.entries[0].mean_ic,
        rep_mid_fri.entries[0].mean_ic
    );
    assert_eq!(
        rep_mid_sat.entries[0].lifecycle,
        rep_mid_fri.entries[0].lifecycle
    );

    // Weekend-only window with zero trading sessions fails cleanly without polluting TrialLedger
    let empty_err = run_declarative_test_batch(
        &mut lab_sat,
        std::slice::from_ref(&c_alpha),
        &DeclarativeBatchOptions {
            window: Some((sat_str.clone(), sat_str.clone())),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(empty_err, LabError::Internal(_)));
    let ledger_after = lab_sat
        .query_factor_ledger(&TrialScopeKey {
            asset_class: "cn_cb".into(),
            split_role: TrialSplitRole::Train,
            window_start: String::new(),
            window_end: String::new(),
        })
        .unwrap();
    assert_eq!(ledger_after.m_cum, 1);

    // Fail-closed OOS firewall: weekend window[1] > lab.cutoff MUST raise Lookahead
    let (mut lab_strict, _) = build_fixture_lab_with_cutoff(start, 80, 16, friday);
    lab_strict
        .set_declarative_factor_warehouse(make_cfg("wh_strict"))
        .unwrap();
    let lookahead_err = run_declarative_test_batch(
        &mut lab_strict,
        std::slice::from_ref(&c_alpha),
        &DeclarativeBatchOptions {
            window: Some((win_start.clone(), sat_str.clone())),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(lookahead_err, LabError::Lookahead { .. }));

    // Fail-closed OOS firewall: weekend window[1] > train_end MUST raise Lookahead
    let train_err = run_declarative_test_batch(
        &mut lab_sat,
        std::slice::from_ref(&c_alpha),
        &DeclarativeBatchOptions {
            window: Some((win_start, sat_str)),
            train_end: Some(fri_str),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(train_err, LabError::Lookahead { .. }));
}
