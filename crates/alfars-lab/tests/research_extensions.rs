//! Integration tests covering extended `BookSpec` (ADMM + FactorModel + SOCP TE),
//! extended `LgbmSpec` (ArborSum `0.2.1`), unconditional `NeuralSpec` / `research_neural`
//! (`FeatureDisabled` fail-closed + `--features nn` Burn e2e), 3-ecological-slot `Pipeline`
//! (`Feature` / `AlphaScore` / `DirectWeights` + `audit_truncation_table(..., tol=0.0)`),
//! `IntradayResearchLab`, `BatchOrthIcReport`, and weighted benchmarks.
//!
//! All data fixtures in this file are explicitly synthetic mathematical panels (not live market data).

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Array, StringArray, UInt16Array, UInt32Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use chrono::{Datelike, Duration, NaiveDate};

use alfars_book::PortfolioMode;
use alfars_contracts::{IntradayBarAxis, SessionSegment};
use alfars_core::time::{Date, DateRange};
use alfars_data::panel::dataspec::{ColumnData, DataTable, InMemoryEnvOptions};
use alfars_data::panel::intraday_panel::{META_BAR_INTERVAL_MS, META_SESSION_SEGMENTS};
use alfars_data::storage::parquet_rg::{KeyedParquetRowGroupWriter, ParquetRowGroupWriterConfig};
use alfars_executor::intraday::exec_skew::{IntradayTakerConfig, PassiveExecSkewConfig};
use alfars_executor::{
    FeeSchedule, LimitRule, LotRoundingPolicy, MatrixCostDecl, NavSlippageModel,
};
use alfars_expr::kernels::lob_ofi::{LobOfiConfig, TradeSide};
#[cfg(not(feature = "nn"))]
use alfars_lab::LabError;
use alfars_lab::data::{DirectLabOptions, cutoff_date_to_timestamp};
use alfars_lab::execution::reports::ExecutionSpec;
use alfars_lab::execution::t2_weights::{
    ExplicitExecution, ExplicitMode, ExplicitRebalance, ExplicitSizing, ExplicitTier,
    ExplicitWeightsRequest, normalize_weighted_benchmark_matrix, run_weighted_benchmark,
};
use alfars_lab::factors::orth_ic::{BatchOrthIcRequest, evaluate_batch_orthogonal_ic};
use alfars_lab::intraday_research::IntradayResearchLab;
use alfars_lab::modeling::research_opt::{
    ResearchCovModel, ResearchOptExtras, ResearchOptSolver, ResearchOptSpec, ResearchSignalInput,
    run_research_opt,
};
use alfars_lab::modeling::{ResearchLgbmOptions, research_lgbm_with_options};
#[cfg(not(feature = "nn"))]
use alfars_lab::modeling::{ResearchNeuralOptions, research_neural};
#[cfg(feature = "nn")]
use alfars_lab::pipeline::NeuralSpec;
use alfars_lab::pipeline::runner::{
    PipelineBookConfig, PipelineLiveOptions, PipelineRunOptions, PipelineRunner,
    TruncationTableAuditOptions, eval_lagged_factors_batch,
};
use alfars_lab::pipeline::{LinearSpec, ModelSpec, PipelineSpec};
use alfars_lab::{AlfarsLab, compiled_features};
use alfars_learn::RefitCadence;
use alfars_strat::cross_impact::{CrossImpactConfig, CrossImpactDayPanel};
use alfars_strat::roles::{DirectWeightsGuardrail, ModelOutputRole};

fn synthetic_business_dates(start: NaiveDate, count: usize) -> Vec<NaiveDate> {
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

fn make_synthetic_panel(dates: &[NaiveDate], n_syms: usize) -> (DataTable, InMemoryEnvOptions) {
    let syms: Vec<String> = (0..n_syms).map(|i| format!("SYN{i:04}.SZ")).collect();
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
    let mut mkt_cap = Vec::with_capacity(n);

    let date_strs: Vec<String> = dates
        .iter()
        .map(|d| d.format("%Y%m%d").to_string())
        .collect();

    for (si, sym) in syms.iter().enumerate() {
        let mut px = 12.0 + (si as f64) * 2.5;
        let phase = (si as f64 + 1.0) * 0.47;
        let freq = 0.19 + (si as f64) * 0.021;
        for (di, d_str) in date_strs.iter().enumerate() {
            let t = di as f64;
            let ret = 0.002 * ((t * freq + phase).sin())
                + 0.001 * (((t * 0.27) + phase * 1.3).cos())
                + ((si as f64) - (n_syms as f64) * 0.5) * 0.0002;
            let o = px * (1.0 + 0.3 * ret);
            let c = (px * (1.0 + ret)).max(1.0);
            let h = o.max(c) * 1.008;
            let l = o.min(c) * 0.992;
            let v = 120_000.0 + ((si + 1) as f64) * 18_000.0 + (di as f64) * 250.0;
            let a = v * c;
            let cap = 1_000_000.0 * ((si + 1) as f64) * (1.0 + 0.001 * t);

            td.push(d_str.as_str());
            ts.push(sym.as_str());
            open.push(o);
            high.push(h);
            low.push(l);
            close.push(c);
            vwap.push(0.5 * (o + c));
            vol.push(v);
            amt.push(a);
            mkt_cap.push(cap);
            px = c;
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
        ("volume".into(), ColumnData::f64_non_null(vol)),
        ("amount".into(), ColumnData::f64_non_null(amt)),
        ("mkt_cap".into(), ColumnData::f64_non_null(mkt_cap)),
    ])
    .expect("synthetic DataTable builds");

    let mut env_opts = InMemoryEnvOptions::default();
    env_opts.calendar_dates = Some(dates.to_vec());
    (table, env_opts)
}

fn build_synthetic_lab(
    dates: &[NaiveDate],
    n_syms: usize,
) -> (AlfarsLab, DataTable, InMemoryEnvOptions) {
    let (table, env_opts) = make_synthetic_panel(dates, n_syms);
    let mut built = AlfarsLab::from_data_table(
        table.clone(),
        DirectLabOptions {
            env_opts: env_opts.clone(),
            data_range: Some((dates[0], *dates.last().unwrap())),
        },
    )
    .expect("lab builds from synthetic table");
    built
        .lab
        .set_cutoff(cutoff_date_to_timestamp(*dates.last().unwrap()))
        .expect("set_cutoff");
    (built.lab, table, env_opts)
}

#[test]
fn compiled_features_reports_nn_and_gpu_flags() {
    let feats = compiled_features();
    assert_eq!(feats.get("gpu").copied(), Some(cfg!(feature = "gpu")));
    assert_eq!(feats.get("nn").copied(), Some(cfg!(feature = "nn")));
    assert_eq!(
        feats.get("nn_wgpu").copied(),
        Some(cfg!(feature = "nn-wgpu"))
    );
    assert_eq!(
        feats.get("nn_cuda").copied(),
        Some(cfg!(feature = "nn-cuda"))
    );
    assert_eq!(
        feats.get("nn").copied(),
        Some(alfars_learn::nn_feature_enabled())
    );
}

#[test]
fn book_spec_admm_factor_model_and_socp_te_end_to_end() {
    let dates = synthetic_business_dates(NaiveDate::from_ymd_opt(2024, 1, 2).unwrap(), 50);
    let n_syms = 12usize;
    let (mut lab, _table, _opts) = build_synthetic_lab(&dates, n_syms);

    let factors = eval_lagged_factors_batch(
        &mut lab,
        &[("sig".into(), "neg(ts_delta(close, 3))".into())],
        None,
        Some(1),
    )
    .expect("eval factor");
    let rec = &factors["sig"];
    let syms = alfars_lab::execution::t2_weights::resolve_symbols(&lab, rec.instruments()).unwrap();
    let panel = rec.panel();
    let vals: Vec<f64> = panel.values.iter().map(|v| v.unwrap_or(f64::NAN)).collect();
    let valid_mask: Vec<bool> = vals
        .iter()
        .zip(&panel.missing)
        .map(|(v, m)| m.is_none() && v.is_finite())
        .collect();
    let signal = ResearchSignalInput {
        dates: rec.dates().to_vec(),
        instruments: rec.instruments().to_vec(),
        symbols: syms.clone(),
        values: vals,
        valid_mask,
        outside_participation: None,
        lag_sessions: 1,
    };

    // Assign 3 groups and a sparse benchmark (last 2 assets are off-benchmark).
    let mut group_map = BTreeMap::new();
    let mut sorted_syms = syms.clone();
    sorted_syms.sort();
    for (i, s) in sorted_syms.iter().enumerate() {
        group_map.insert(s.clone(), (i % 3) as i64);
    }
    let mut bench = vec![0.0_f64; n_syms];
    for slot in bench.iter_mut().take(n_syms - 2) {
        *slot = 1.0 / ((n_syms - 2) as f64);
    }

    let cutoff = cutoff_date_to_timestamp(*dates.last().unwrap());
    let opt_win = DateRange::new(
        Date::from_civil(2024, 2, 20).unwrap(),
        Date::from_civil(2024, 3, 11).unwrap(),
    )
    .unwrap();

    // 1. Native ADMM (no Clarabel fallback!) + FactorModel + group_active_bound + max_off_benchmark_weight + admm_rho
    let spec_admm = ResearchOptSpec {
        solver: ResearchOptSolver::Admm,
        mode: PortfolioMode::LongOnly,
        covariance: ResearchCovModel::FactorModel,
        cov_lookback: 30,
        cov_min_obs: 15,
        risk_aversion: 5.0,
        regularization_l2: 1e-3,
        max_weight: 0.25,
        group_map: Some(group_map.clone()),
        group_active_bound: Some(0.08),
        style_exprs: vec!["cs_zscore(mkt_cap)".into()],
        style_bound_scalar: Some(0.25),
        benchmark_weights: Some(bench.clone()),
        active_risk: Some(true),
        max_off_benchmark_weight: Some(0.05),
        factor_ridge_lambda: Some(0.05),
        factor_shrinkage: Some(0.2),
        admm_rho: Some(0.05),
        admm_omega: Some(1.6),
        admm_fallback_clarabel: Some(false),
        solver_max_iter: 3000,
        ..ResearchOptSpec::default()
    };
    let res_admm = run_research_opt(
        &mut lab,
        &signal,
        &spec_admm,
        &ResearchOptExtras::default(),
        Some(opt_win),
        None,
        None,
        cutoff,
        256 * 1024 * 1024,
        Some(1),
    )
    .expect("native ADMM + FactorModel succeeds without Clarabel fallback");
    assert_eq!(res_admm.solver, "admm");
    assert_eq!(res_admm.summary.infeasible_days, 0);
    assert!(
        !res_admm.diagnostics.solver_status.is_empty()
            && res_admm
                .diagnostics
                .solver_status
                .iter()
                .all(|s| s == "solved"),
        "expected native ADMM 'solved' on every day, got {:?}",
        res_admm.diagnostics.solver_status
    );
    for t in 0..res_admm.dates.len() {
        let row = &res_admm.values[t * n_syms..(t + 1) * n_syms];
        let sum_w: f64 = row.iter().sum();
        assert!((sum_w - 1.0).abs() < 1e-4, "day {t} sum={sum_w}");
        // Off-benchmark total weight (last 2 sorted assets) <= 0.05
        let off_w = row[n_syms - 2] + row[n_syms - 1];
        assert!(off_w <= 0.05 + 1e-4, "day {t} off_bench={off_w}");
    }

    // 2. QP + FactorModel + hard SOCP max_ex_ante_te ceiling
    let spec_socp = ResearchOptSpec {
        solver: ResearchOptSolver::Qp,
        max_ex_ante_te: Some(0.015),
        ..spec_admm
    };
    let res_socp = run_research_opt(
        &mut lab,
        &signal,
        &spec_socp,
        &ResearchOptExtras::default(),
        Some(opt_win),
        None,
        None,
        cutoff,
        256 * 1024 * 1024,
        Some(1),
    )
    .expect("QP + FactorModel + SOCP TE succeeds");
    assert_eq!(res_socp.solver, "qp");
    assert_eq!(res_socp.summary.infeasible_days, 0);
}

#[test]
fn extended_lgbm_refit_cadence_sample_weights_eval_frac_and_stride() {
    let dates = synthetic_business_dates(NaiveDate::from_ymd_opt(2024, 1, 2).unwrap(), 65);
    let (mut lab, _table, _opts) = build_synthetic_lab(&dates, 10);

    let f_map = eval_lagged_factors_batch(
        &mut lab,
        &[
            ("f1".into(), "neg(ts_delta(close, 3))".into()),
            ("f2".into(), "div(sub(high, low), close)".into()),
        ],
        None,
        Some(1),
    )
    .expect("eval factors");
    let f_refs = [&f_map["f1"], &f_map["f2"]];
    let fit_dr = DateRange::new(
        Date::from_civil(2024, 1, 10).unwrap(),
        Date::from_civil(2024, 2, 26).unwrap(),
    )
    .unwrap();
    let inf_dr = DateRange::new(
        Date::from_civil(2024, 2, 27).unwrap(),
        Date::from_civil(2024, 3, 25).unwrap(),
    )
    .unwrap();

    let opts = ResearchLgbmOptions {
        label: Some("fwd_ret(close, 1)".into()),
        refit_cadence: Some(RefitCadence::TradingDays(10)),
        sample_weight_expr: Some("add(abs(mkt_cap), 1.0)".into()),
        eval_frac: Some(0.25),
        early_stopping_rounds: Some(4),
        train_stride: 2,
        ..ResearchLgbmOptions::default()
    };
    let res = research_lgbm_with_options(
        &mut lab,
        &f_refs,
        None,
        fit_dr,
        inf_dr,
        10,
        16,
        opts,
        256 * 1024 * 1024,
    )
    .expect("extended LGBM succeeds");
    assert!(!res.windows().is_empty());
    assert!(res.values().iter().any(|v| v.is_finite()));
}

#[cfg(not(feature = "nn"))]
#[test]
fn research_neural_fails_closed_when_nn_feature_disabled() {
    let dates = synthetic_business_dates(NaiveDate::from_ymd_opt(2024, 1, 2).unwrap(), 45);
    let (mut lab, _table, _opts) = build_synthetic_lab(&dates, 6);
    let f_map = eval_lagged_factors_batch(
        &mut lab,
        &[("f1".into(), "neg(ts_delta(close, 2))".into())],
        None,
        Some(1),
    )
    .expect("eval factor");
    let fit_dr = DateRange::new(
        Date::from_civil(2024, 1, 8).unwrap(),
        Date::from_civil(2024, 2, 12).unwrap(),
    )
    .unwrap();
    let inf_dr = DateRange::new(
        Date::from_civil(2024, 2, 13).unwrap(),
        Date::from_civil(2024, 2, 29).unwrap(),
    )
    .unwrap();
    let err = research_neural(
        &mut lab,
        &[&f_map["f1"]],
        None,
        fit_dr,
        inf_dr,
        10,
        ResearchNeuralOptions {
            label: Some("fwd_ret(close, 1)".into()),
            epochs: 2,
            ..ResearchNeuralOptions::default()
        },
        256 * 1024 * 1024,
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            LabError::Strat(alfars_strat::StratError::FeatureDisabled { feature: "nn", .. })
        ),
        "expected FeatureDisabled(nn), got {err:?}"
    );
}

#[test]
fn three_ecological_slot_pipeline_and_zero_tol_truncation_audit() {
    let dates = synthetic_business_dates(NaiveDate::from_ymd_opt(2024, 1, 2).unwrap(), 55);
    let (mut lab, table, env_opts) = build_synthetic_lab(&dates, 8);

    let fit_w = (dates[6], dates[30]);
    let inf_w = (dates[31], dates[54]);
    let cutoffs = [dates[42], dates[48]];

    // Slot 1 (Feature) -> Slot 2 (AlphaScore)
    let spec_slot12 = PipelineSpec {
        name: Some("slot1_to_slot2".into()),
        factors: vec![
            ("rev3".into(), "neg(ts_delta(close, 3))".into()),
            ("hl".into(), "div(sub(high, low), close)".into()),
        ],
        learned_features: Some(vec![(
            "learned_alpha_feat".into(),
            ModelSpec::Linear(LinearSpec {
                model: "ridge".into(),
                label: Some("fwd_ret(close, 1)".into()),
                cadence_days: 10,
                alpha: Some(1.0),
                role: ModelOutputRole::Feature,
                ..LinearSpec::default()
            }),
        )]),
        models: Some(vec![(
            "downstream_alpha".into(),
            ModelSpec::Linear(LinearSpec {
                model: "ridge".into(),
                label: Some("fwd_ret(close, 1)".into()),
                cadence_days: 10,
                alpha: Some(1.0),
                features: Some(vec!["rev3".into(), "learned_alpha_feat".into()]),
                role: ModelOutputRole::AlphaScore,
                ..LinearSpec::default()
            }),
        )]),
        ..PipelineSpec::default()
    };

    let audit_12 = PipelineRunner::audit_truncation_table(
        &table,
        &env_opts,
        &spec_slot12,
        &cutoffs,
        0.0,
        &TruncationTableAuditOptions {
            fit_window: Some(fit_w),
            inference_window: Some(inf_w),
            max_threads: Some(1),
            ..TruncationTableAuditOptions::default()
        },
    )
    .expect("Slot 1->2 truncation audit runs");
    assert!(
        audit_12.report.passed && audit_12.report.max_abs_diff == 0.0,
        "Slot 1->2 zero-tol truncation audit failed: {:?}",
        audit_12.report
    );

    // Slot 3 (DirectWeights) with guardrail + fail-closed rejection when combined with optimizer
    let guardrail = DirectWeightsGuardrail {
        max_abs_weight: 0.30,
        max_gross_exposure: 1.0,
        net_exposure_bounds: (1.0, 1.0),
        long_only: true,
        zero_non_tradable: true,
        renormalize_after_mask: false,
    };
    let spec_direct = PipelineSpec {
        name: Some("slot3_direct_weights".into()),
        factors: vec![
            ("rev3".into(), "neg(ts_delta(close, 3))".into()),
            ("hl".into(), "div(sub(high, low), close)".into()),
        ],
        models: Some(vec![(
            "direct_lin".into(),
            ModelSpec::Linear(LinearSpec {
                model: "ridge".into(),
                label: Some("fwd_ret(close, 1)".into()),
                cadence_days: 10,
                alpha: Some(1.0),
                role: ModelOutputRole::DirectWeights,
                ..LinearSpec::default()
            }),
        )]),
        direct_weights_guardrail: Some(guardrail.clone()),
        execution: Some(ExecutionSpec {
            tier: "t2".into(),
            sizing: Some("nav".into()),
            execution: "open".into(),
            booksize: 1_000_000.0,
            fee: Some(0.0),
            slippage: Some(0.0),
            tradable: false,
            ..ExecutionSpec::default()
        }),
        ..PipelineSpec::default()
    };

    // Fail-closed if BOTH DirectWeights and optimizer are configured
    let conflict_err = PipelineRunner::run(
        &mut lab,
        &spec_direct,
        &PipelineRunOptions {
            fit_window: Some(fit_w),
            inference_window: Some(inf_w),
            optimizer: Some(PipelineBookConfig::new(ResearchOptSpec::default())),
            ..PipelineRunOptions::default()
        },
    )
    .unwrap_err();
    assert!(conflict_err.to_string().contains("direct_weights"));

    // Run DirectWeights end-to-end into run_explicit_weights (bypassing BookSpec QP)
    let outcome = PipelineRunner::run(
        &mut lab,
        &spec_direct,
        &PipelineRunOptions {
            fit_window: Some(fit_w),
            inference_window: Some(inf_w),
            run_backtest: true,
            max_threads: Some(1),
            ..PipelineRunOptions::default()
        },
    )
    .expect("DirectWeights pipeline runs");
    let opt = outcome.opt.as_ref().expect("DirectWeights produces opt");
    assert_eq!(opt.solver, "direct_weights");
    assert_eq!(opt.mode, "long_only");
    for t in 0..opt.dates.len() {
        let row = &opt.values[t * 8..(t + 1) * 8];
        let sum_w: f64 = row.iter().sum();
        assert!((sum_w - 1.0).abs() < 1e-8);
        assert!(row.iter().all(|&w| (-1e-9..=0.30 + 1e-9).contains(&w)));
    }
    assert!(outcome.backtest.is_some());

    // Fail-closed in predict_live for learned_features and DirectWeights slots
    let live_lf_err = PipelineRunner::predict_live(
        &mut lab,
        &spec_slot12,
        &PipelineLiveOptions {
            fit_window: Some(fit_w),
            ..PipelineLiveOptions::default()
        },
    )
    .unwrap_err();
    assert!(live_lf_err.to_string().contains("learned_features"));

    let live_dw_err = PipelineRunner::predict_live(
        &mut lab,
        &spec_direct,
        &PipelineLiveOptions {
            fit_window: Some(fit_w),
            ..PipelineLiveOptions::default()
        },
    )
    .unwrap_err();
    assert!(live_dw_err.to_string().contains("direct_weights"));

    // Certify Slot 3 (DirectWeights) with audit_truncation_table(..., tol=0.0)
    let audit_direct = PipelineRunner::audit_truncation_table(
        &table,
        &env_opts,
        &spec_direct,
        &cutoffs,
        0.0,
        &TruncationTableAuditOptions {
            fit_window: Some(fit_w),
            inference_window: Some(inf_w),
            max_threads: Some(1),
            ..TruncationTableAuditOptions::default()
        },
    )
    .expect("Slot 3 DirectWeights truncation audit runs");
    assert!(
        audit_direct.report.passed && audit_direct.report.max_abs_diff == 0.0,
        "Slot 3 DirectWeights zero-tol truncation audit failed: {:?}",
        audit_direct.report
    );
}

#[cfg(feature = "nn")]
#[test]
fn burn_neural_direct_weights_pipeline_passes_zero_tol_truncation_audit() {
    let dates = synthetic_business_dates(NaiveDate::from_ymd_opt(2024, 1, 2).unwrap(), 48);
    let (_lab, table, env_opts) = build_synthetic_lab(&dates, 6);

    let fit_w = (dates[6], dates[26]);
    let inf_w = (dates[27], dates[47]);
    let cutoffs = [dates[36], dates[42]];

    let spec = PipelineSpec {
        name: Some("burn_neural_direct_weights".into()),
        factors: vec![
            ("rev3".into(), "neg(ts_delta(close, 3))".into()),
            ("hl".into(), "div(sub(high, low), close)".into()),
        ],
        models: Some(vec![(
            "mlp_direct".into(),
            ModelSpec::Neural(NeuralSpec {
                model_kind: "conditioned_mlp".into(),
                projection: "intercept_only".into(),
                hidden_dims: vec![8],
                epochs: 3,
                lr: 1e-2,
                seeds: vec![42],
                label: Some("fwd_ret(close, 1)".into()),
                cadence_days: 10,
                role: ModelOutputRole::DirectWeights,
                ..NeuralSpec::default()
            }),
        )]),
        direct_weights_guardrail: Some(DirectWeightsGuardrail {
            max_abs_weight: 0.35,
            max_gross_exposure: 1.0,
            net_exposure_bounds: (0.0, 0.0),
            long_only: false,
            zero_non_tradable: true,
            renormalize_after_mask: false,
        }),
        ..PipelineSpec::default()
    };

    let audit = PipelineRunner::audit_truncation_table(
        &table,
        &env_opts,
        &spec,
        &cutoffs,
        0.0,
        &TruncationTableAuditOptions {
            fit_window: Some(fit_w),
            inference_window: Some(inf_w),
            max_threads: Some(1),
            ..TruncationTableAuditOptions::default()
        },
    )
    .expect("Burn NeuralSpec DirectWeights truncation audit runs");
    assert!(
        audit.report.passed && audit.report.max_abs_diff == 0.0,
        "Burn NeuralSpec DirectWeights zero-tol truncation audit failed: {:?}",
        audit.report
    );
}

#[cfg(feature = "nn")]
#[test]
fn burn_causal_conv_transformer_with_purge_gap_passes_zero_tol_truncation_audit() {
    let dates = synthetic_business_dates(NaiveDate::from_ymd_opt(2024, 1, 2).unwrap(), 52);
    let (_lab, table, env_opts) = build_synthetic_lab(&dates, 6);

    let fit_w = (dates[6], dates[28]);
    let inf_w = (dates[29], dates[51]);
    let cutoffs = [dates[39], dates[45]];

    let spec = PipelineSpec {
        name: Some("burn_conv_transformer_purge3".into()),
        factors: vec![
            ("rev3".into(), "neg(ts_delta(close, 3))".into()),
            ("hl".into(), "div(sub(high, low), close)".into()),
        ],
        models: Some(vec![(
            "conv_tx".into(),
            ModelSpec::Neural(NeuralSpec {
                model_kind: "causal_conv_transformer".into(),
                projection: "intercept_only".into(),
                d_model: 4,
                n_heads: 2,
                conv_kernel: 3,
                seq_len: 5,
                epochs: 2,
                lr: 1e-2,
                seeds: vec![19],
                label: Some("fwd_ret(close, 3)".into()),
                cadence_days: 10,
                role: ModelOutputRole::AlphaScore,
                ..NeuralSpec::default()
            }),
        )]),
        ..PipelineSpec::default()
    };

    let audit = PipelineRunner::audit_truncation_table(
        &table,
        &env_opts,
        &spec,
        &cutoffs,
        0.0,
        &TruncationTableAuditOptions {
            fit_window: Some(fit_w),
            inference_window: Some(inf_w),
            max_threads: Some(1),
            ..TruncationTableAuditOptions::default()
        },
    )
    .expect("Burn CausalConvTransformer purge>=3 truncation audit runs");
    assert!(
        audit.report.passed && audit.report.max_abs_diff == 0.0,
        "Burn CausalConvTransformer purge>=3 zero-tol truncation audit failed: {:?}",
        audit.report
    );
}

#[test]
fn intraday_research_lab_end_to_end_parquet_ofi_cross_impact_and_exec_skew() {
    let segs = vec![
        SessionSegment::new(0, 34_200_000, 34_230_000).unwrap(), // 10 bars @ 3s
        SessionSegment::new(1, 46_800_000, 46_830_000).unwrap(), // 10 bars @ 3s
    ];
    let axis = IntradayBarAxis::from_segments(3_000, segs.clone()).unwrap();
    let n_bars = axis.n_bars();

    // Write a synthetic RowGroup-per-key L2 Parquet file with 2 depth levels and 2 symbols.
    let tmp = tempfile::tempdir().unwrap();
    let pq_path = tmp.path().join("day_l2.parquet");
    let schema = Arc::new(Schema::new(vec![
        Field::new("symbol", DataType::Utf8, false),
        Field::new("bar_ts_ms", DataType::UInt32, false),
        Field::new("session_id", DataType::UInt16, false),
        Field::new("mid", DataType::Float64, false),
        Field::new("last", DataType::Float64, false),
        Field::new("trade_vol", DataType::Float64, false),
        Field::new("bid_p_1", DataType::Float64, false),
        Field::new("bid_v_1", DataType::Float64, false),
        Field::new("ask_p_1", DataType::Float64, false),
        Field::new("ask_v_1", DataType::Float64, false),
        Field::new("bid_p_2", DataType::Float64, false),
        Field::new("bid_v_2", DataType::Float64, false),
        Field::new("ask_p_2", DataType::Float64, false),
        Field::new("ask_v_2", DataType::Float64, false),
    ]));
    let writer_cfg = ParquetRowGroupWriterConfig::new("symbol")
        .with_metadata(META_BAR_INTERVAL_MS, "3000")
        .with_metadata(META_SESSION_SEGMENTS, serde_json::to_string(&segs).unwrap());
    let mut writer =
        KeyedParquetRowGroupWriter::try_new(&pq_path, Arc::clone(&schema), &writer_cfg).unwrap();

    for (s_idx, sym) in ["SYN_A", "SYN_B"].iter().enumerate() {
        let base_px = 10.0 + (s_idx as f64) * 5.0;
        let sym_col: ArrayRef = Arc::new(StringArray::from(vec![*sym; n_bars]));
        let ts_col: ArrayRef = Arc::new(UInt32Array::from(axis.bar_ts_ms.clone()));
        let sid_col: ArrayRef = Arc::new(UInt16Array::from(axis.session_ids.clone()));
        let bp1: Vec<f64> = (0..n_bars)
            .map(|b| base_px + 0.01 * ((b % 4) as f64))
            .collect();
        let ap1: Vec<f64> = bp1.iter().map(|p| p + 0.02).collect();
        let bp2: Vec<f64> = bp1.iter().map(|p| p - 0.01).collect();
        let ap2: Vec<f64> = ap1.iter().map(|p| p + 0.01).collect();
        let mid: Vec<f64> = bp1.iter().zip(&ap1).map(|(b, a)| 0.5 * (b + a)).collect();
        let bv1: Vec<f64> = (0..n_bars).map(|b| 100.0 + (b as f64) * 5.0).collect();
        let av1: Vec<f64> = (0..n_bars).map(|b| 110.0 + (b as f64) * 3.0).collect();
        let bv2: Vec<f64> = vec![80.0; n_bars];
        let av2: Vec<f64> = vec![90.0; n_bars];
        let tv: Vec<f64> = vec![50.0; n_bars];
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                sym_col,
                ts_col,
                sid_col,
                Arc::new(Float64Array::from(mid.clone())),
                Arc::new(Float64Array::from(mid)),
                Arc::new(Float64Array::from(tv)),
                Arc::new(Float64Array::from(bp1)),
                Arc::new(Float64Array::from(bv1)),
                Arc::new(Float64Array::from(ap1)),
                Arc::new(Float64Array::from(av1)),
                Arc::new(Float64Array::from(bp2)),
                Arc::new(Float64Array::from(bv2)),
                Arc::new(Float64Array::from(ap2)),
                Arc::new(Float64Array::from(av2)),
            ],
        )
        .unwrap();
        writer.write_key_batch(sym, &batch).unwrap();
    }
    writer.finish().unwrap();

    let id_lab = IntradayResearchLab::try_new("symbol", 1e-6).unwrap();
    let panel = id_lab.load_day(&pq_path, None, None).unwrap();
    assert_eq!(panel.n_symbols(), 2);
    assert_eq!(id_lab.symbol_index(&panel, "SYN_B"), Some(1));

    let day_ofi = id_lab.compute_ofi_day(&panel, 2, None, None).unwrap();
    assert_eq!(day_ofi.per_symbol.len(), 2);
    let sym_ofi = id_lab
        .compute_ofi_symbol(&panel, "SYN_A", 2, None, None)
        .unwrap();
    assert_eq!(sym_ofi.mlofi.len(), n_bars * 2);

    let streamed = id_lab
        .stream_day_ofi_chunks(&pq_path, None, 1, 2, None, None)
        .unwrap();
    assert_eq!(streamed.len(), 2);

    // Raw ticks OFI + Trade Imbalance
    let ofi_cfg = LobOfiConfig::try_new(3_000, segs.clone(), 1).unwrap();
    let raw_ofi = id_lab
        .compute_ofi_raw_ticks(
            &[34_201_000, 34_204_000],
            &[10.0, 10.01],
            &[100.0, 120.0],
            &[10.02, 10.03],
            &[100.0, 90.0],
            &ofi_cfg,
        )
        .unwrap();
    assert_eq!(raw_ofi.axis.n_bars(), n_bars);

    let ti = id_lab
        .compute_trade_imbalance(
            &[34_201_000, 34_204_000],
            &[10.01, 10.02],
            &[50.0, 20.0],
            &[TradeSide::Buy, TradeSide::Sell],
            3_000,
            &segs,
        )
        .unwrap();
    assert_eq!(ti.n_valid_trades, 2);

    // Multi-day Cross-Impact + r2_oos
    let n_assets = 2usize;
    let mut day_feats = Vec::new();
    let mut day_targs = Vec::new();
    for d in 0..4usize {
        let mut x = vec![0.0; n_bars * n_assets * n_assets];
        let mut y = vec![0.0; n_bars * n_assets];
        for b in 0..n_bars {
            let f0 = ((d * 13 + b * 5) % 17) as f64 / 8.5 - 1.0;
            let f1 = ((d * 7 + b * 3) % 19) as f64 / 9.5 - 1.0;
            for a in 0..n_assets {
                x[(b * n_assets + a) * n_assets] = f0;
                x[(b * n_assets + a) * n_assets + 1] = f1;
            }
            if b + 1 < n_bars {
                y[(b + 1) * n_assets] = 0.5 * f0 + 0.1 * f1;
                y[(b + 1) * n_assets + 1] = -0.1 * f0 + 0.4 * f1;
            }
        }
        day_feats.push(x);
        day_targs.push(y);
    }
    let ci_panels: Vec<CrossImpactDayPanel<'_>> = (0..4)
        .map(|d| CrossImpactDayPanel {
            axis: &axis,
            features: &day_feats[d],
            targets: &day_targs[d],
            n_assets,
            n_features: n_assets,
        })
        .collect();
    let ci_cfg = CrossImpactConfig {
        train_days: 2,
        horizon_bars: 1,
        latency_bars: 0,
        ..CrossImpactConfig::default()
    };
    let ci_rep = id_lab.run_cross_impact(&ci_panels, &ci_cfg, true).unwrap();
    assert_eq!(ci_rep.walkforward.day_fits.len(), 2);
    assert!(ci_rep.pooled_r2_oos.is_some());

    // Taker + Passive Execution Skew simulations
    let sigs: Vec<f64> = (0..n_bars * n_assets)
        .map(|k| if k % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let bar_rets = vec![2.0_f64; n_bars * n_assets];
    let spread_bps = vec![1.0_f64; n_bars * n_assets];
    let taker = id_lab
        .simulate_taker(
            &axis,
            &sigs,
            &bar_rets,
            &spread_bps,
            n_assets,
            &IntradayTakerConfig::default(),
        )
        .unwrap();
    assert!(taker.n_steps > 0);

    let bid1 = vec![10.0_f64; n_bars * n_assets];
    let ask1 = vec![10.02_f64; n_bars * n_assets];
    let skew = id_lab
        .simulate_passive_skew(
            &axis,
            &sigs,
            &bid1,
            &ask1,
            n_assets,
            &PassiveExecSkewConfig::default(),
        )
        .unwrap();
    assert!(skew.n_arrival_bars > 0);
}

#[test]
fn batch_orthogonal_ic_exact_fwl_neutralization_and_fdr() {
    let dates = synthetic_business_dates(NaiveDate::from_ymd_opt(2024, 1, 2).unwrap(), 40);
    let (mut lab, _table, _opts) = build_synthetic_lab(&dates, 12);

    let f_map = eval_lagged_factors_batch(
        &mut lab,
        &[
            ("basis_cap".into(), "cs_zscore(mkt_cap)".into()),
            (
                "collinear".into(),
                "add(mul(cs_zscore(mkt_cap), 2.5), 1.0)".into(),
            ),
            ("pure_rev".into(), "neg(ts_delta(close, 3))".into()),
        ],
        None,
        Some(1),
    )
    .expect("eval factors");

    let req = BatchOrthIcRequest {
        horizons: vec![1, 3],
        min_obs: 6,
        min_days: 5,
        ..BatchOrthIcRequest::default()
    };
    let factors = vec![
        ("collinear".to_string(), &f_map["collinear"]),
        ("pure_rev".to_string(), &f_map["pure_rev"]),
    ];
    let basis = vec![("basis_cap".to_string(), &f_map["basis_cap"])];

    let rep_1t = evaluate_batch_orthogonal_ic(&mut lab, &factors, &basis, None, &req, Some(1))
        .expect("orth_ic 1T");
    let rep_2t = evaluate_batch_orthogonal_ic(&mut lab, &factors, &basis, None, &req, Some(2))
        .expect("orth_ic 2T");

    assert_eq!(rep_1t.rows.len(), 4);
    // Collinear factor has zero residual dispersion after FWL projection -> 0 scored days, NaN IC
    assert_eq!(rep_1t.rows[0].factor_name, "collinear");
    assert_eq!(rep_1t.rows[0].n_days, 0);
    assert!(rep_1t.rows[0].mean_ic.is_nan());

    // Independent factor has valid IC, HAC t-stat/p-value, and BH-FDR q-value
    let pure_h1 = &rep_1t.rows[2];
    assert_eq!(pure_h1.factor_name, "pure_rev");
    assert!(pure_h1.n_days >= 10);
    assert!(pure_h1.mean_ic.is_finite());
    assert!(pure_h1.t_stat_hac.is_finite());
    assert!((0.0..=1.0).contains(&pure_h1.p_value_hac));
    assert!((0.0..=1.0).contains(&pure_h1.q_value_bh));

    // Bit-for-bit 1T == 2T determinism
    for (r1, r2) in rep_1t.rows.iter().zip(&rep_2t.rows) {
        assert_eq!(r1.n_days, r2.n_days);
        assert_eq!(r1.mean_ic.to_bits(), r2.mean_ic.to_bits());
        assert_eq!(r1.t_stat_hac.to_bits(), r2.t_stat_hac.to_bits());
        assert_eq!(r1.q_value_bh.to_bits(), r2.q_value_bh.to_bits());
    }

    // PIT causality check for price_field="open" (forward_step=true):
    // Row t of lag_sessions==1 factor must correlate strictly against open[t+1]/open[t]-1,
    // NOT open[t]/open[t-1]-1 (zero day t-1 intraday overlap).
    let open_req = BatchOrthIcRequest {
        horizons: vec![1],
        min_obs: 6,
        min_days: 5,
        include_intercept: true,
        price_field: "open".to_string(),
        ..BatchOrthIcRequest::default()
    };
    let open_rep = evaluate_batch_orthogonal_ic(
        &mut lab,
        &[("pure_rev".to_string(), &f_map["pure_rev"])],
        &[],
        None,
        &open_req,
        Some(1),
    )
    .expect("orth_ic price_field=open");
    let raw_open = alfars_lab::factors::matrix::eval_raw_factor_matrix(
        &mut lab,
        "open",
        "long",
        None,
        None,
        "CN",
        256 * 1024 * 1024,
        Some(1),
    )
    .unwrap();
    let rec = &f_map["pure_rev"];
    let n_d = rec.dates().len();
    let n_a = rec.instruments().len();
    let mut ref_ics = Vec::new();
    for t in 0..(n_d - 1) {
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for a in 0..n_a {
            let idx = t * n_a + a;
            if rec.panel().missing[idx].is_none()
                && let Some(fv) = rec.panel().values[idx]
            {
                let p0 = raw_open.values[t * n_a + a];
                let p1 = raw_open.values[(t + 1) * n_a + a];
                if fv.is_finite() && p0.is_finite() && p0 > 0.0 && p1.is_finite() && p1 > 0.0 {
                    xs.push(fv);
                    ys.push(p1 / p0 - 1.0);
                }
            }
        }
        if xs.len() >= 6
            && let Some(ic) = alfars_diag::rank_ic(&xs, &ys)
        {
            ref_ics.push(ic);
        }
    }
    let ref_mean = ref_ics.iter().sum::<f64>() / (ref_ics.len() as f64);
    assert_eq!(open_rep.rows[0].n_days, ref_ics.len());
    assert!(
        (open_rep.rows[0].mean_ic - ref_mean).abs() < 1e-12,
        "price_field='open' must match open[t+1]/open[t]-1 exactly: got {} vs ref {}",
        open_rep.rows[0].mean_ic,
        ref_mean
    );
}

#[test]
fn weighted_benchmark_normalizes_and_rejects_negative_weights() {
    // 1. Direct normalization & negative-weight rejection
    let norm = normalize_weighted_benchmark_matrix(&[1.0, 3.0, 0.0, 2.0, 2.0, 4.0], None, 2, 3)
        .expect("valid weights normalize");
    assert!((norm[0] - 0.25).abs() < 1e-12);
    assert!((norm[1] - 0.75).abs() < 1e-12);
    assert_eq!(norm[2], 0.0);
    assert!((norm[3] - 0.25).abs() < 1e-12);
    assert!((norm[4] - 0.25).abs() < 1e-12);
    assert!((norm[5] - 0.50).abs() < 1e-12);

    assert!(normalize_weighted_benchmark_matrix(&[-0.1, 1.0], None, 1, 2).is_err());

    // 2. End-to-end frictionless weighted benchmark execution
    let dates = synthetic_business_dates(NaiveDate::from_ymd_opt(2024, 1, 2).unwrap(), 15);
    let (mut lab, _table, _opts) = build_synthetic_lab(&dates, 4);
    let f_map =
        eval_lagged_factors_batch(&mut lab, &[("cap".into(), "mkt_cap".into())], None, Some(1))
            .expect("eval mkt_cap");
    let rec = &f_map["cap"];
    let syms = alfars_lab::execution::t2_weights::resolve_symbols(&lab, rec.instruments()).unwrap();
    let raw_w: Vec<f64> = rec
        .panel()
        .values
        .iter()
        .map(|v| v.unwrap_or(f64::NAN))
        .collect();
    let cutoff = cutoff_date_to_timestamp(*dates.last().unwrap());
    let base_req = ExplicitWeightsRequest {
        dates: Vec::new(),
        instruments: Vec::new(),
        symbols: Vec::new(),
        weights: Vec::new(),
        research_cutoff: cutoff,
        booksize: 1_000_000.0,
        cost: MatrixCostDecl {
            buy_fee: 0.01, // overridden to 0.0 (frictionless) by run_weighted_benchmark
            sell_fee: 0.01,
            buy_slippage: 0.01,
            sell_slippage: 0.01,
        },
        fee_schedule: FeeSchedule::Constant,
        max_task_allocation_bytes: 256 * 1024 * 1024,
        max_threads: Some(1),
        cache_dir: None,
        ignore_tradability: true,
        tier: ExplicitTier::T2,
        mode: ExplicitMode::LongOnly,
        execution: ExplicitExecution::Open,
        rebalance: ExplicitRebalance::Daily,
        allow_cash: true,
        outside_participation: None,
        sizing: ExplicitSizing::Nav,
        limit_rule: LimitRule::Auto,
        lot_size: None,
        lot_rounding: LotRoundingPolicy::Floor,
        extra_lag_sessions: 0,
        slippage_model: NavSlippageModel::Flat,
        adv_field: None,
        pre_lagged: true,
        skip_rebalance: None,
        contract_multipliers: None,
        min_commission: 0.0,
        buy_commission_rate: None,
        sell_commission_rate: None,
    };
    let report = run_weighted_benchmark(
        &mut lab,
        rec.dates().to_vec(),
        rec.instruments().to_vec(),
        syms,
        &raw_w,
        None,
        base_req,
    )
    .expect("weighted benchmark runs");
    assert_eq!(report.dates.len(), dates.len());
    assert!(report.nav.last().unwrap().is_finite());
    assert!(
        report
            .cost
            .as_ref()
            .is_none_or(|c| c.iter().all(|&x| x == 0.0))
    );
}
