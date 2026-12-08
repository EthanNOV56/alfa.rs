//! Integration tests for v0.9.0 L3 `alfars-lab` features:
//! - `AF-066`: full static exchange trading calendar injection into Expr DSL (`cal_trading_days_between`)
//! - `AF-074`: `postprocess_factors_many_with_extras` parity & `compute_factor_corr_matrix`
//! - `AF-062`: persistent cross-session asset-scoped 3-ledger `TrialLedger` governance
//!
//! All market panels and return series in this file are explicitly labeled
//! synthetic mathematical verification fixtures.

use std::collections::HashMap;

use arrow::array::StringArray;
use chrono::{Datelike, Duration, NaiveDate};
use tempfile::TempDir;

use alfars_contracts::market::missing::MissingReason;
use alfars_core::time::TradingDate;
use alfars_data::panel::dataspec::{
    ColumnData, DataTable, InMemoryEnvOptions, naive_date_to_epoch_days,
};
use alfars_lab::dataspec::DirectLabOptions;
use alfars_lab::factor_corr::{FactorCorrMethod, FactorCorrRequest, compute_factor_corr_matrix};
use alfars_lab::factor_matrix::{
    FactorMatrixCandidate, FactorMatrixRequest, eval_raw_factor_matrix,
    eval_raw_factor_matrix_many, run_factor_matrix,
};
use alfars_lab::factor_postprocess::{
    MissingIndustryPolicy, PostprocessConfig, PostprocessCovariate, PostprocessMask,
    RegressWeightSpec, StandardizeSpec, WinsorizeSpec, postprocess_factor_with_extras,
    postprocess_factors_many_with_extras,
};
use alfars_lab::records::FactorValueRecord;
use alfars_lab::trial_ledger::{
    FactorTrialRecord, StrategyTrialRecord, TestUnsealRecord, TrialLedgerConfig, TrialLedgerMode,
    TrialScopeKey, TrialSplitRole,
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

fn make_synthetic_panel_table(
    dates: &[NaiveDate],
    syms: &[String],
    future_maturity_day: i32,
) -> DataTable {
    let n = dates.len() * syms.len();
    let mut td = Vec::with_capacity(n);
    let mut ts = Vec::with_capacity(n);
    let mut open = Vec::with_capacity(n);
    let mut high = Vec::with_capacity(n);
    let mut low = Vec::with_capacity(n);
    let mut close = Vec::with_capacity(n);
    let mut vwap = Vec::with_capacity(n);
    let mut vol = Vec::with_capacity(n);
    let mut amt = Vec::with_capacity(n);
    let mut td_days = Vec::with_capacity(n);
    let mut mat_days = Vec::with_capacity(n);

    let date_strs: Vec<String> = dates
        .iter()
        .map(|d| d.format("%Y%m%d").to_string())
        .collect();

    for (si, sym) in syms.iter().enumerate() {
        for (di, d) in dates.iter().enumerate() {
            td.push(date_strs[di].as_str());
            ts.push(sym.as_str());
            // Deterministic non-collinear synthetic prices across assets and dates.
            let phase = ((si * 7 + di * 3) as f64) * 0.17;
            let c = 15.0 + (si as f64) * 1.3 + (di as f64) * 0.08 + phase.sin() * 2.5;
            open.push(c - 0.15);
            high.push(c + 0.6 + ((si + di) % 5) as f64 * 0.1);
            low.push((c - 0.55).max(1.0));
            close.push(c);
            vwap.push(c + 0.05 * ((si % 3) as f64 - 1.0));
            vol.push(10_000.0 + (si as f64) * 730.0 + (di as f64) * 41.0);
            amt.push(((si + 1) as f64) * 1.5e7 + (di as f64) * 3e5);
            td_days.push(naive_date_to_epoch_days(*d) as f64);
            mat_days.push(future_maturity_day as f64);
        }
    }

    DataTable::try_new(vec![
        ("trade_date".into(), ColumnData::Str(StringArray::from(td))),
        ("ts_code".into(), ColumnData::Str(StringArray::from(ts))),
        ("open".into(), ColumnData::f64_non_null(open)),
        ("high".into(), ColumnData::f64_non_null(high)),
        ("low".into(), ColumnData::f64_non_null(low)),
        ("close".into(), ColumnData::f64_non_null(close)),
        ("vwap".into(), ColumnData::f64_non_null(vwap)),
        ("volume".into(), ColumnData::f64_non_null(vol)),
        ("amount".into(), ColumnData::f64_non_null(amt)),
        ("td_days".into(), ColumnData::f64_non_null(td_days)),
        ("mat_days".into(), ColumnData::f64_non_null(mat_days)),
    ])
    .expect("valid synthetic DataTable")
}

fn eval_factors(lab: &mut AlfarsLab, specs: &[(&str, &str)]) -> Vec<(String, FactorValueRecord)> {
    let candidates: Vec<FactorMatrixCandidate> = specs
        .iter()
        .map(|(name, expr)| FactorMatrixCandidate {
            key: (*name).to_string(),
            aliases: Vec::new(),
            name: (*name).to_string(),
            expression: (*expr).to_string(),
            direction: "long".into(),
            class: None,
            factor_id: None,
        })
        .collect();
    let req = FactorMatrixRequest {
        universe: None,
        mask: None,
        frequency: alfars_core::time::Frequency::D1,
        market: "CN",
        candidates: &candidates,
        max_task_allocation_bytes: 2 * 1024 * 1024 * 1024,
        max_threads: Some(2),
        cache_dir: None,
        caller_retained_bytes: 0,
    };
    let mut by_key: HashMap<String, FactorValueRecord> = HashMap::new();
    let outcome = run_factor_matrix(lab, &req, &mut |v| {
        by_key.insert(v.meta.key, v.record);
        Ok(())
    })
    .expect("run_factor_matrix succeeds");
    assert!(
        outcome.failures.is_empty(),
        "unexpected eval errors: {:?}",
        outcome.failures
    );
    specs
        .iter()
        .map(|(name, _)| {
            (
                (*name).to_string(),
                by_key.remove(*name).expect("factor present"),
            )
        })
        .collect()
}

fn build_synthetic_lab(
    n_dates: usize,
    n_assets: usize,
    extra_future_cal_days: usize,
) -> (AlfarsLab, Vec<NaiveDate>, NaiveDate) {
    let start = NaiveDate::from_ymd_opt(2024, 1, 2).expect("valid start date");
    let full_cal = business_dates(start, n_dates + extra_future_cal_days);
    let panel_dates = full_cal[..n_dates].to_vec();
    let cutoff_date = *panel_dates.last().expect("non-empty panel dates");
    let maturity_date = *full_cal.last().expect("non-empty calendar");
    let maturity_day = naive_date_to_epoch_days(maturity_date);

    let syms: Vec<String> = (0..n_assets).map(|i| format!("{:06}.SZ", i + 1)).collect();
    let table = make_synthetic_panel_table(&panel_dates, &syms, maturity_day);

    let opts = DirectLabOptions {
        env_opts: InMemoryEnvOptions {
            allow_custom_fields: true,
            cutoff: Some(cutoff_date),
            calendar_dates: Some(full_cal),
            ..InMemoryEnvOptions::default()
        },
        data_range: Some((panel_dates[0], cutoff_date)),
    };
    let built = AlfarsLab::from_data_table(table, opts).expect("from_data_table succeeds");
    (built.lab, panel_dates, maturity_date)
}

// ---------------------------------------------------------------------------
// 1. AF-066: Full static exchange calendar injection into Expr DSL
// ---------------------------------------------------------------------------

#[test]
fn af066_calendar_injection_resolves_post_cutoff_maturity_dates() {
    let extra_future = 10usize;
    let n_dates = 15usize;
    let (mut lab, panel_dates, _maturity_date) = build_synthetic_lab(n_dates, 4, extra_future);

    // Calendar days should strictly include all `n_dates + extra_future` static trading days.
    let cal_days = lab
        .full_trading_calendar_days()
        .expect("bound calendar available");
    assert_eq!(cal_days.len(), n_dates + extra_future);

    // Evaluate `cal_trading_days_between(td_days, mat_days)` via eval_raw_factor_matrix.
    let raw = eval_raw_factor_matrix(
        &mut lab,
        "cal_trading_days_between(td_days, mat_days)",
        "long",
        None,
        None,
        "CN",
        1024 * 1024 * 1024,
        Some(2),
    )
    .expect("eval_raw_factor_matrix succeeds");
    let n_assets = raw.codes.len();
    assert_eq!(raw.dates.len(), n_dates);
    // On the last panel date (cutoff date, index n_dates - 1), there are exactly
    // `extra_future` trading days remaining until `maturity_date`.
    // Without full calendar injection, panel-only fallback would yield 0.0!
    for r in 0..n_dates {
        let expected = ((n_dates - 1 - r) + extra_future) as f64;
        for c in 0..n_assets {
            let got = raw.values[r * n_assets + c];
            assert!(
                (got - expected).abs() < 1e-12,
                "row={r} col={c}: expected {expected} trading days, got {got}"
            );
        }
    }

    // Verify eval_raw_factor_matrix_many matches identically.
    let many = eval_raw_factor_matrix_many(
        &mut lab,
        &[(
            "rem_td".to_string(),
            "cal_trading_days_between(td_days, mat_days)".to_string(),
        )],
        "long",
        None,
        None,
        "CN",
        1024 * 1024 * 1024,
        Some(2),
    )
    .expect("eval_raw_factor_matrix_many succeeds");
    assert!(many.failures.is_empty());
    assert_eq!(many.values[0].1, raw.values);

    // Verify lagged run_factor_matrix path also injects calendar days (row t >= 1
    // holds day t-1's value).
    let recs = eval_factors(
        &mut lab,
        &[("rem_td", "cal_trading_days_between(td_days, mat_days)")],
    );
    let panel = recs[0].1.panel();
    assert_eq!(recs[0].1.dates().len(), panel_dates.len());
    for t in 1..n_dates {
        let expected = ((n_dates - 1 - (t - 1)) + extra_future) as f64;
        for c in 0..n_assets {
            let got = panel.values[t * n_assets + c].expect("finite lagged value");
            assert!((got - expected).abs() < 1e-12);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. AF-074: postprocess_factors_many_with_extras parity & RankGauss safety
// ---------------------------------------------------------------------------

#[test]
fn af074_postprocess_factors_many_matches_single_factor_and_handles_heterogeneous_nans() {
    let n_dates = 25usize;
    let n_assets = 20usize;
    let (mut lab, _panel_dates, _) = build_synthetic_lab(n_dates, n_assets, 0);

    let base_factors = eval_factors(
        &mut lab,
        &[
            ("f_close", "close"),
            ("f_range", "sub(high, low)"),
            ("f_vwap", "sub(close, vwap)"),
            ("f_vol", "div(volume, amount)"),
        ],
    );

    // Inject heterogeneous NaN / Missing patterns into factor 2 and factor 3 so
    // factors 0 & 1 share an identical active mask (testing FWL basis reuse)
    // while factors 2 & 3 have distinct masks (testing zero cross-factor contamination).
    let cells = n_dates * n_assets;
    let mut modded: Vec<(String, FactorValueRecord)> = Vec::with_capacity(base_factors.len());
    for (idx, (name, rec)) in base_factors.into_iter().enumerate() {
        if idx < 2 {
            modded.push((name, rec));
        } else {
            let mut vals = rec.panel().values.clone();
            let mut miss = rec.panel().missing.clone();
            for t in 1..n_dates {
                for a in 0..n_assets {
                    if (idx == 2 && (t + a) % 7 == 0) || (idx == 3 && (t * 3 + a) % 5 == 0) {
                        vals[t * n_assets + a] = None;
                        miss[t * n_assets + a] = Some(MissingReason::Missing);
                    }
                }
            }
            let patched = rec
                .with_postprocessed_panel(vals, miss, format!("patched_{idx}"))
                .expect("patch factor panel");
            modded.push((name, patched));
        }
    }

    // Build 2 custom lagged covariates + 1 dynamic PIT mask (excluding asset 0 and asset 19 on odd days).
    let mut cov1 = vec![f64::NAN; cells];
    let mut cov2 = vec![f64::NAN; cells];
    let mut mask_bits = vec![false; cells];
    for t in 1..n_dates {
        for a in 0..n_assets {
            let idx = t * n_assets + a;
            cov1[idx] = ((a as f64) + 1.0).ln() + 0.03 * (t as f64);
            cov2[idx] = ((a as f64) * 0.25 - 2.0).sin() + 0.01 * (t as f64);
            mask_bits[idx] = !(a == 0 || (t % 2 == 1 && a == n_assets - 1));
        }
    }
    let extra_covs = vec![
        PostprocessCovariate {
            label: "log_size".into(),
            lagged_values: cov1,
        },
        PostprocessCovariate {
            label: "beta_proxy".into(),
            lagged_values: cov2,
        },
    ];
    let extra_mask = PostprocessMask {
        label: "tradable_mask".into(),
        lagged_active: mask_bits,
    };

    let configs = [
        PostprocessConfig {
            winsorize: Some(WinsorizeSpec::Mad(3.5)),
            industry: None,
            size: None,
            weights: RegressWeightSpec::Ols,
            missing_industry: MissingIndustryPolicy::Drop,
            standardize: Some(StandardizeSpec::ZScore),
        },
        PostprocessConfig {
            winsorize: Some(WinsorizeSpec::Quantile(0.05, 0.95)),
            industry: None,
            size: None,
            weights: RegressWeightSpec::Ols,
            missing_industry: MissingIndustryPolicy::Drop,
            standardize: Some(StandardizeSpec::RankGauss),
        },
    ];

    let max_bytes = 512 * 1024 * 1024;
    for cfg in &configs {
        let refs: Vec<(String, &FactorValueRecord)> =
            modded.iter().map(|(n, r)| (n.clone(), r)).collect();

        let batch = postprocess_factors_many_with_extras(
            &mut lab,
            &refs,
            cfg,
            &extra_covs,
            Some(&extra_mask),
            None,
            max_bytes,
            Some(2),
            None,
        )
        .expect("postprocess_factors_many_with_extras succeeds");
        assert_eq!(batch.len(), modded.len());

        for (idx, (name, batch_rec)) in batch.iter().enumerate() {
            assert_eq!(name, &modded[idx].0);
            let single_rec = postprocess_factor_with_extras(
                &mut lab,
                &modded[idx].1,
                cfg,
                &extra_covs,
                Some(&extra_mask),
                None,
                max_bytes,
                Some(2),
                None,
            )
            .expect("postprocess_factor_with_extras succeeds");

            let bp = batch_rec.panel();
            let sp = single_rec.panel();
            assert_eq!(bp.values.len(), sp.values.len());
            assert_eq!(bp.missing, sp.missing);

            for (cell_i, (&bv, &sv)) in bp.values.iter().zip(sp.values.iter()).enumerate() {
                match (bv, sv) {
                    (Some(x), Some(y)) => {
                        assert!(
                            x.is_finite(),
                            "non-finite RankGauss/ZScore at cell {cell_i}"
                        );
                        assert!(
                            (x - y).abs() <= 1e-12,
                            "factor {name} cell {cell_i}: batch={x} vs single={y}"
                        );
                    }
                    (None, None) => {}
                    _ => panic!("presence mismatch for {name} cell {cell_i}: {bv:?} vs {sv:?}"),
                }
            }

            // Verify masked-out asset 0 is strictly NotInUniverse on t >= 1.
            for t in 1..n_dates {
                let c0 = t * n_assets;
                assert!(bp.values[c0].is_none());
                assert_eq!(bp.missing[c0], Some(MissingReason::NotInUniverse));
            }
        }
    }

    // Strict cutoff guard: requesting cutoff > lab.cutoff must fail with Lookahead.
    let (lab_ts, _) = lab.epoch_snapshot().expect("cutoff set");
    let future_ts = alfars_core::time::Timestamp::from_micros(lab_ts.micros() + 86_400_000_000);
    let refs: Vec<(String, &FactorValueRecord)> =
        modded.iter().map(|(n, r)| (n.clone(), r)).collect();
    let err = postprocess_factors_many_with_extras(
        &mut lab,
        &refs,
        &configs[0],
        &extra_covs,
        Some(&extra_mask),
        Some(future_ts),
        max_bytes,
        Some(2),
        None,
    )
    .expect_err("cutoff > lab.cutoff must be rejected");
    assert!(matches!(err, LabError::Lookahead { .. }), "got {err:?}");
}

// ---------------------------------------------------------------------------
// 3. AF-074: compute_factor_corr_matrix Spearman/Pearson, mask & cutoff guard
// ---------------------------------------------------------------------------

#[test]
fn af074_compute_factor_corr_matrix_spearman_pearson_mask_and_cutoff_guard() {
    let n_dates = 12usize;
    let n_assets = 16usize;
    let (mut lab, panel_dates, _) = build_synthetic_lab(n_dates, n_assets, 0);
    let base = eval_factors(&mut lab, &[("base", "close")])
        .pop()
        .expect("base")
        .1;
    let cells = n_dates * n_assets;

    // Construct 4 controlled factors sharing `base`'s grid:
    // - f_lin:   x
    // - f_neg:   -2 * x + 5                (Pearson = -1.0, Spearman = -1.0)
    // - f_mono:  x^3 (strictly monotone!)  (Spearman = +1.0, Pearson < 1.0)
    // - f_const: constant 7.0              (degenerate -> diag NaN, off-diag NaN)
    let make_factor = |tag: &str, f: &dyn Fn(usize, usize) -> f64| -> FactorValueRecord {
        let mut vals = vec![None; cells];
        let mut miss = vec![Some(MissingReason::Missing); cells];
        for t in 1..n_dates {
            for a in 0..n_assets {
                let idx = t * n_assets + a;
                vals[idx] = Some(f(t, a));
                miss[idx] = None;
            }
        }
        base.with_postprocessed_panel(vals, miss, tag.to_string())
            .expect("build synthetic factor")
    };

    let f_lin = make_factor("lin", &|t, a| {
        if a == 0 {
            // Extreme outlier on asset 0 (to test mask exclusion)
            1_000.0
        } else {
            (a as f64) + 0.1 * (t as f64)
        }
    });
    let f_neg = make_factor("neg", &|t, a| {
        if a == 0 {
            // Same sign outlier on asset 0: distorts unmasked correlation from -1.0!
            1_000.0
        } else {
            -2.0 * ((a as f64) + 0.1 * (t as f64)) + 5.0
        }
    });
    let f_mono = make_factor("mono", &|t, a| {
        let x = (a as f64) + 0.1 * (t as f64);
        x * x * x
    });
    let f_const = make_factor("const", &|_t, _a| 7.0);

    // Mask excludes asset 0 so on active assets {1..15}: f_neg == -2*f_lin + 5 and f_mono == f_lin^3.
    let mut mask_bits = vec![true; cells];
    for t in 0..n_dates {
        mask_bits[t * n_assets] = false;
    }
    let mask = PostprocessMask {
        label: "exclude_outlier_0".into(),
        lagged_active: mask_bits,
    };

    let items: Vec<(String, &FactorValueRecord)> = vec![
        ("lin".into(), &f_lin),
        ("neg".into(), &f_neg),
        ("mono".into(), &f_mono),
        ("const".into(), &f_const),
    ];

    // Spearman WITH mask
    let req_sp = FactorCorrRequest {
        method: FactorCorrMethod::Spearman,
        window: None,
        min_obs: 10,
        min_days: 5,
        cutoff: None,
    };
    let rep_sp = compute_factor_corr_matrix(&lab, &items, Some(&mask), &req_sp, Some(2))
        .expect("spearman corr succeeds");
    assert_eq!(rep_sp.names, vec!["lin", "neg", "mono", "const"]);
    assert_eq!(rep_sp.values.len(), 16);
    assert_eq!(rep_sp.valid_days.len(), 16);
    // Symmetry & diagonals
    for i in 0..4 {
        for j in 0..4 {
            let a = rep_sp.values[i * 4 + j];
            let b = rep_sp.values[j * 4 + i];
            assert_eq!(a.to_bits(), b.to_bits(), "symmetry violated at ({i},{j})");
        }
    }
    assert_eq!(rep_sp.values[0], 1.0); // lin diag
    assert_eq!(rep_sp.values[5], 1.0); // neg diag
    assert_eq!(rep_sp.values[10], 1.0); // mono diag
    assert!(rep_sp.values[15].is_nan()); // const diag
    assert!((rep_sp.values[1] - (-1.0)).abs() < 1e-12); // (lin, neg) == -1.0
    assert!((rep_sp.values[2] - 1.0).abs() < 1e-12); // (lin, mono) == +1.0
    assert!((rep_sp.values[6] - (-1.0)).abs() < 1e-12); // (neg, mono) == -1.0
    assert!(rep_sp.values[3].is_nan()); // (lin, const) == NaN
    assert!((rep_sp.max_abs_offdiag - 1.0).abs() < 1e-12);

    // Pearson WITH mask: (lin, neg) == -1.0, (lin, mono) < 1.0 (nonlinear x^3)
    let req_pe = FactorCorrRequest {
        method: FactorCorrMethod::Pearson,
        window: None,
        min_obs: 10,
        min_days: 5,
        cutoff: None,
    };
    let rep_pe = compute_factor_corr_matrix(&lab, &items, Some(&mask), &req_pe, Some(2))
        .expect("pearson corr succeeds");
    assert!((rep_pe.values[1] - (-1.0)).abs() < 1e-12);
    assert!(rep_pe.values[2] > 0.85 && rep_pe.values[2] < 0.99);

    // Pearson WITHOUT mask: outlier on asset 0 (+1000 in BOTH lin and neg) flips (lin, neg) positive!
    let rep_unmasked = compute_factor_corr_matrix(&lab, &items, None, &req_pe, Some(2))
        .expect("unmasked pearson succeeds");
    assert!(
        rep_unmasked.values[1] > 0.9,
        "expected unmasked outlier to flip (lin, neg) positive, got {}",
        rep_unmasked.values[1]
    );

    // Strict OOS cutoff firewall: cutoff > lab.cutoff and window.1 > lab.cutoff MUST fail.
    let future_td = TradingDate::from_days(
        (naive_date_to_epoch_days(*panel_dates.last().expect("last date")) + 5) as u64,
    );
    let req_bad_cutoff = FactorCorrRequest {
        cutoff: Some(future_td),
        ..req_sp.clone()
    };
    let err1 = compute_factor_corr_matrix(&lab, &items, None, &req_bad_cutoff, None)
        .expect_err("cutoff > lab.cutoff must fail");
    assert!(matches!(err1, LabError::Lookahead { .. }));

    let start_td = TradingDate::from_days(naive_date_to_epoch_days(panel_dates[0]) as u64);
    let req_bad_window = FactorCorrRequest {
        window: Some((start_td, future_td)),
        ..req_sp
    };
    let err2 = compute_factor_corr_matrix(&lab, &items, None, &req_bad_window, None)
        .expect_err("window.1 > lab.cutoff must fail");
    assert!(matches!(err2, LabError::Lookahead { .. }));
}

// ---------------------------------------------------------------------------
// 4. AF-062: Persistent cross-session asset-scoped 3-ledger TrialLedger
// ---------------------------------------------------------------------------

fn make_factor_trial(idx: usize, p_value: f64) -> FactorTrialRecord {
    FactorTrialRecord {
        dataset_fingerprint: "ds_fp_v1".into(),
        eval_window: ("2020-01-01".into(), "2023-12-31".into()),
        label_spec: "fwd_ret(close, 5)".into(),
        canonical_expr_ast_hash: format!("ast_hash_{idx:03}"),
        factor_name: format!("alpha_{idx:03}"),
        mean_ic: 0.03 - (idx as f64) * 0.0004,
        hac_t: 3.0 - (idx as f64) * 0.05,
        p_value,
        recorded_at: "2026-01-01T00:00:00Z".into(),
    }
}

fn make_strategy_trial(
    id: &str,
    sharpe_ann: f64,
    dates: &[String],
    returns: Vec<f64>,
) -> StrategyTrialRecord {
    StrategyTrialRecord {
        dataset_fingerprint: "ds_fp_v1".into(),
        eval_window: ("2020-01-01".into(), "2023-12-31".into()),
        pipeline_fingerprint: format!("pipe_{id}"),
        exec_fingerprint: "exec_v1".into(),
        strategy_name: format!("strat_{id}"),
        sharpe_ann,
        skewness: 0.0,
        excess_kurtosis: 0.0,
        n_obs: returns.len(),
        daily_dates: dates.to_vec(),
        daily_returns: returns,
        recorded_at: "2026-01-01T00:00:00Z".into(),
    }
}

#[test]
fn af062_trial_ledger_off_mode_writes_zero_files() {
    let dir = TempDir::new().expect("tempdir");
    let store_dir = dir.path().join("ledger_off");

    let (mut lab, _, _) = build_synthetic_lab(5, 3, 0);
    // Default is Off (None)
    assert_eq!(lab.trial_ledger_mode(), TrialLedgerMode::Off);
    lab.set_trial_ledger(TrialLedgerConfig {
        store_dir: store_dir.clone(),
        mode: TrialLedgerMode::Off,
        asset_class: "cn_cb".into(),
        is_val_max_date: None,
    })
    .expect("set Off succeeds");

    assert!(
        !lab.record_factor_trial(make_factor_trial(0, 0.01))
            .expect("no-op")
    );
    let dates: Vec<String> = (0..10).map(|i| format!("2024-01-{:02}", i + 1)).collect();
    assert!(
        !lab.record_strategy_trial(make_strategy_trial("s0", 1.5, &dates, vec![0.001; 10]))
            .expect("no-op")
    );
    assert!(
        !lab.record_test_unseal(TestUnsealRecord {
            strategy_fingerprint: "fp0".into(),
            eval_window: ("2024-01-01".into(), "2024-12-31".into()),
            pre_registered_gate_meta: "gate_v1".into(),
            recorded_at: "2026-01-01T00:00:00Z".into(),
        })
        .expect("no-op")
    );

    let scope = TrialScopeKey {
        asset_class: "cn_cb".into(),
        split_role: TrialSplitRole::Train,
        window_start: "2020-01-01".into(),
        window_end: "2023-12-31".into(),
    };
    assert_eq!(lab.query_factor_ledger(&scope).expect("query").m_cum, 0);
    assert_eq!(
        lab.query_test_unseals("cn_cb")
            .expect("query")
            .n_test_unseals,
        0
    );
    assert!(
        !store_dir.exists(),
        "Off mode must perform ZERO disk I/O (store_dir must not exist)"
    );
}

#[test]
fn af062_factor_ledger_cross_session_fdr_idempotency_and_readonly() {
    let dir = TempDir::new().expect("tempdir");
    let store_dir = dir.path().join("trial_store");
    let scope = TrialScopeKey {
        asset_class: "cn_cb".into(),
        split_role: TrialSplitRole::Train,
        window_start: "2020-01-01".into(),
        window_end: "2023-12-31".into(),
    };

    // Session 1: record 20 factors
    let session1_records: Vec<FactorTrialRecord> = (0..20)
        .map(|i| {
            let p = if i < 5 {
                0.001 * ((i + 1) as f64)
            } else {
                0.05 + 0.04 * ((i - 5) as f64)
            };
            make_factor_trial(i, p)
        })
        .collect();

    let single_batch_summary = {
        let (mut lab1, _, _) = build_synthetic_lab(5, 3, 0);
        lab1.set_trial_ledger(TrialLedgerConfig {
            store_dir: store_dir.clone(),
            mode: TrialLedgerMode::Record,
            asset_class: "cn_cb".into(),
            is_val_max_date: Some("2023-12-31".into()),
        })
        .expect("configure session 1 ledger");

        for rec in &session1_records {
            assert!(lab1.record_factor_trial(rec.clone()).expect("record s1"));
        }

        // Verify is_val_max_date OOS firewall rejects eval_window.1 > 2023-12-31
        let mut oos_rec = make_factor_trial(999, 0.001);
        oos_rec.eval_window = ("2020-01-01".into(), "2024-06-30".into());
        let oos_err = lab1
            .record_factor_trial(oos_rec)
            .expect_err("Train record past is_val_max_date must fail");
        assert!(matches!(oos_err, LabError::Lookahead { .. }));

        lab1.query_factor_ledger(&scope).expect("query s1")
    };
    assert_eq!(single_batch_summary.m_cum, 20);

    // Session 2: fresh AlfarsLab pointing to the same store_dir -> record 20 NEW factors
    let (mut lab2, _, _) = build_synthetic_lab(5, 3, 0);
    lab2.set_trial_ledger(TrialLedgerConfig {
        store_dir: store_dir.clone(),
        mode: TrialLedgerMode::Record,
        asset_class: "cn_cb".into(),
        is_val_max_date: Some("2023-12-31".into()),
    })
    .expect("configure session 2 ledger");

    for i in 20..40 {
        let p = 0.25 + 0.03 * ((i - 20) as f64);
        assert!(
            lab2.record_factor_trial(make_factor_trial(i, p))
                .expect("record s2")
        );
    }

    let cum_summary = lab2.query_factor_ledger(&scope).expect("query cumulative");
    assert_eq!(cum_summary.m_cum, 40);

    // Every Session 1 factor must have cumulative bh_q >= single_batch bh_q, and by_q >= bh_q.
    let single_bh: HashMap<&str, f64> = single_batch_summary
        .entries
        .iter()
        .map(|e| (e.record.canonical_expr_ast_hash.as_str(), e.bh_q))
        .collect();
    for entry in &cum_summary.entries {
        assert!((0.0..=1.0).contains(&entry.bh_q));
        assert!((0.0..=1.0).contains(&entry.by_q));
        assert!(
            entry.by_q + 1e-15 >= entry.bh_q,
            "by_q ({}) must be >= bh_q ({})",
            entry.by_q,
            entry.bh_q
        );
        if let Some(&sb_q) = single_bh.get(entry.record.canonical_expr_ast_hash.as_str()) {
            assert!(
                entry.bh_q + 1e-15 >= sb_q,
                "cumulative bh_q ({}) must be >= single-batch bh_q ({sb_q})",
                entry.bh_q
            );
        }
    }
    // Strongest signal (p = 0.001) must strictly worsen from single-batch (M=20) to cumulative (M=40).
    let s0_single = single_bh["ast_hash_000"];
    let s0_cum = cum_summary
        .entries
        .iter()
        .find(|e| e.record.canonical_expr_ast_hash == "ast_hash_000")
        .expect("ast_hash_000")
        .bh_q;
    assert!(s0_cum > s0_single, "expected {s0_cum} > {s0_single}");

    // Re-recording Session 1 is strictly idempotent (m_cum stays 40).
    for rec in &session1_records {
        assert!(
            !lab2
                .record_factor_trial(rec.clone())
                .expect("idempotent re-record")
        );
    }
    assert_eq!(lab2.query_factor_ledger(&scope).expect("query").m_cum, 40);

    // Test Unseal Counter & OOS Firewall
    assert!(
        lab2.record_test_unseal(TestUnsealRecord {
            strategy_fingerprint: "strat_fp_1".into(),
            eval_window: ("2024-01-01".into(), "2024-12-31".into()),
            pre_registered_gate_meta: "sharpe>1.2,maxdd<15%".into(),
            recorded_at: "2026-01-02T00:00:00Z".into(),
        })
        .expect("unseal 1")
    );
    assert!(
        lab2.record_test_unseal(TestUnsealRecord {
            strategy_fingerprint: "strat_fp_2".into(),
            eval_window: ("2024-01-01".into(), "2024-12-31".into()),
            pre_registered_gate_meta: "sharpe>1.2,maxdd<15%".into(),
            recorded_at: "2026-01-03T00:00:00Z".into(),
        })
        .expect("unseal 2")
    );
    let unseals = lab2.query_test_unseals("cn_cb").expect("query unseals");
    assert_eq!(unseals.n_test_unseals, 2);
    assert_eq!(unseals.entries.len(), 2);

    // OOS firewall: Train/Val ledger queries MUST reject TrialSplitRole::Test
    let test_scope = TrialScopeKey {
        split_role: TrialSplitRole::Test,
        ..scope.clone()
    };
    assert!(matches!(
        lab2.query_factor_ledger(&test_scope),
        Err(LabError::Lookahead { .. })
    ));
    assert!(matches!(
        lab2.query_strategy_ledger(&test_scope),
        Err(LabError::Lookahead { .. })
    ));

    // Readonly mode: queries cleanly without mutating disk files
    let factor_file = store_dir.join("cn_cb").join("factor_ledger.json");
    let before_bytes = std::fs::read(&factor_file).expect("read factor ledger file");

    let (mut lab_ro, _, _) = build_synthetic_lab(5, 3, 0);
    lab_ro
        .set_trial_ledger(TrialLedgerConfig {
            store_dir: store_dir.clone(),
            mode: TrialLedgerMode::Readonly,
            asset_class: "cn_cb".into(),
            is_val_max_date: None,
        })
        .expect("configure readonly");

    let ro_summary = lab_ro.query_factor_ledger(&scope).expect("readonly query");
    assert_eq!(ro_summary.m_cum, 40);
    assert_eq!(
        lab_ro
            .query_test_unseals("cn_cb")
            .expect("readonly unseals")
            .n_test_unseals,
        2
    );
    // Mutations in Readonly mode fail closed without modifying disk
    assert!(
        lab_ro
            .record_factor_trial(make_factor_trial(500, 0.01))
            .is_err()
    );
    assert!(
        lab_ro
            .record_test_unseal(TestUnsealRecord {
                strategy_fingerprint: "blocked".into(),
                eval_window: ("2024-01-01".into(), "2024-12-31".into()),
                pre_registered_gate_meta: "none".into(),
                recorded_at: "2026-01-04T00:00:00Z".into(),
            })
            .is_err()
    );
    let after_bytes = std::fs::read(&factor_file).expect("read factor ledger file after");
    assert_eq!(before_bytes, after_bytes);
}

#[test]
fn af062_strategy_ledger_neff_and_cumulative_dsr_distinguish_correlated_vs_orthogonal() {
    let dir = TempDir::new().expect("tempdir");
    let store_dir = dir.path().join("strat_store");
    let n_obs = 252usize;
    let dates: Vec<String> =
        business_dates(NaiveDate::from_ymd_opt(2023, 1, 3).expect("date"), n_obs)
            .into_iter()
            .map(|d| d.format("%Y-%m-%d").to_string())
            .collect();

    // Use identical annualized Sharpe spread across both pools so DSR differences
    // isolate the exact multiple-testing penalty from `n_eff`!
    let sharpes = [1.20, 1.35, 1.50, 1.65, 1.80];

    // 5 orthogonal harmonic basis series (exact discrete orthogonality on t = 0..252).
    let mut orth_series: Vec<Vec<f64>> = Vec::with_capacity(5);
    for k in 0..5 {
        let freq = (k + 1) as f64;
        let v: Vec<f64> = (0..n_obs)
            .map(|t| {
                let theta = 2.0 * std::f64::consts::PI * freq * (t as f64) / (n_obs as f64);
                0.01 * theta.sin()
            })
            .collect();
        orth_series.push(v);
    }

    // 5 near-identical strategies: base signal + tiny orthogonal perturbation (corr ~ 0.995).
    let base = &orth_series[0];
    let mut corr_series: Vec<Vec<f64>> = Vec::with_capacity(5);
    for k in 0..5 {
        let pert = &orth_series[(k + 1) % 5];
        let v: Vec<f64> = base
            .iter()
            .zip(pert.iter())
            .map(|(&b, &p)| b + 0.08 * ((k as f64) * 0.25 + 0.2) * p)
            .collect();
        corr_series.push(v);
    }

    // Pool A: 5 near-identical strategies
    let (mut lab_corr, _, _) = build_synthetic_lab(5, 3, 0);
    lab_corr
        .set_trial_ledger(TrialLedgerConfig {
            store_dir: store_dir.clone(),
            mode: TrialLedgerMode::Record,
            asset_class: "cn_cb_corr".into(),
            is_val_max_date: None,
        })
        .expect("corr ledger");
    for k in 0..5 {
        assert!(
            lab_corr
                .record_strategy_trial(make_strategy_trial(
                    &format!("c{k}"),
                    sharpes[k],
                    &dates,
                    corr_series[k].clone(),
                ))
                .expect("record corr")
        );
    }
    // Idempotency check
    assert!(
        !lab_corr
            .record_strategy_trial(make_strategy_trial(
                "c0",
                sharpes[0],
                &dates,
                corr_series[0].clone(),
            ))
            .expect("idempotent corr")
    );

    // Pool B: 5 orthogonal strategies
    let (mut lab_orth, _, _) = build_synthetic_lab(5, 3, 0);
    lab_orth
        .set_trial_ledger(TrialLedgerConfig {
            store_dir: store_dir.clone(),
            mode: TrialLedgerMode::Record,
            asset_class: "cn_cb_orth".into(),
            is_val_max_date: None,
        })
        .expect("orth ledger");
    for k in 0..5 {
        assert!(
            lab_orth
                .record_strategy_trial(make_strategy_trial(
                    &format!("o{k}"),
                    sharpes[k],
                    &dates,
                    orth_series[k].clone(),
                ))
                .expect("record orth")
        );
    }

    let scope_corr = TrialScopeKey {
        asset_class: "cn_cb_corr".into(),
        split_role: TrialSplitRole::Val,
        window_start: "2020-01-01".into(),
        window_end: "2023-12-31".into(),
    };
    let scope_orth = TrialScopeKey {
        asset_class: "cn_cb_orth".into(),
        split_role: TrialSplitRole::Val,
        window_start: "2020-01-01".into(),
        window_end: "2023-12-31".into(),
    };

    let sum_corr = lab_corr
        .query_strategy_ledger(&scope_corr)
        .expect("query corr");
    let sum_orth = lab_orth
        .query_strategy_ledger(&scope_orth)
        .expect("query orth");

    assert_eq!(sum_corr.n_strategies, 5);
    assert_eq!(sum_orth.n_strategies, 5);
    assert!(
        (1.0..=1.2).contains(&sum_corr.n_eff_eigen),
        "near-identical strategies expected n_eff_eigen in [1.0, 1.2], got {}",
        sum_corr.n_eff_eigen
    );
    assert!(
        (1.0..=1.2).contains(&sum_corr.n_eff_corr),
        "near-identical strategies expected n_eff_corr in [1.0, 1.2], got {}",
        sum_corr.n_eff_corr
    );
    assert!(
        (4.5..=5.0).contains(&sum_orth.n_eff_eigen),
        "orthogonal strategies expected n_eff_eigen in [4.5, 5.0], got {}",
        sum_orth.n_eff_eigen
    );
    assert!(
        (4.5..=5.0).contains(&sum_orth.n_eff_corr),
        "orthogonal strategies expected n_eff_corr in [4.5, 5.0], got {}",
        sum_orth.n_eff_corr
    );
    assert!((sum_corr.sr_trials_std_ann - sum_orth.sr_trials_std_ann).abs() < 1e-12);

    // Every strategy in the orthogonal pool faces a strictly higher benchmark hurdle
    // and therefore a strictly stricter (lower) cumulative_dsr than its correlated twin!
    for k in 0..5 {
        let dsr_c = sum_corr.entries[k].cumulative_dsr;
        let dsr_o = sum_orth.entries[k].cumulative_dsr;
        assert!(
            dsr_o < dsr_c,
            "k={k}: expected orthogonal cumulative_dsr ({dsr_o}) < correlated ({dsr_c})"
        );
        assert!(sum_orth.entries[k].sr_benchmark_ann > sum_corr.entries[k].sr_benchmark_ann);
    }
}
