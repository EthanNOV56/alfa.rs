//! Pure-Rust end-to-end integration tests for `alfars_lab::pipeline::runner::PipelineRunner`
//! (`run`, `predict_live`, `run_pseudo_prod`, and `audit_truncation_table` with `tol = 0.0`)
//! — ZERO PyO3, ZERO Python runtime.
//!
//! All fixtures in this file are explicitly labeled **synthetic mathematical/PIT verification
//! panels** (deterministic geometric/sinusoidal OHLCV paths). They are not live market data.

use std::collections::{BTreeMap, HashMap};

use arrow::array::StringArray;
use chrono::{Datelike, Duration, NaiveDate};

use alfars_book::PortfolioMode;
use alfars_data::panel::dataspec::{ColumnData, DataTable, InMemoryEnvOptions};
use alfars_lab::AlfarsLab;
use alfars_lab::data::{DirectLabOptions, cutoff_date_to_timestamp};
use alfars_lab::execution::reports::ExecutionSpec;
use alfars_lab::execution::t2_weights::format_ymd;
use alfars_lab::modeling::research_opt::{ResearchCovModel, ResearchOptSolver, ResearchOptSpec};
use alfars_lab::pipeline::live_predict::UnknownInitialPolicy;
use alfars_lab::pipeline::runner::{
    PipelineBookConfig, PipelineLiveOptions, PipelineRunOptions, PipelineRunner, PseudoProdRequest,
    RawMatrix, TruncationTableAuditOptions, naive_window_to_date_range,
};
use alfars_lab::pipeline::{LinearSpec, ModelSpec, PipelineSpec, UniverseSpecDto};
use alfars_strat::LiveRefitMode;

/// Build a deterministic synthetic business-day calendar.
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

/// Build an explicitly synthetic multi-asset daily OHLCV panel for pure-Rust pipeline
/// verification (no live market data).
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

    let date_strs: Vec<String> = dates
        .iter()
        .map(|d| d.format("%Y%m%d").to_string())
        .collect();

    for (si, sym) in syms.iter().enumerate() {
        let mut px = 12.0 + (si as f64) * 3.5;
        let phase = (si as f64 + 1.0) * 0.43;
        let freq = 0.17 + (si as f64) * 0.023;
        for (di, d_str) in date_strs.iter().enumerate() {
            let t = di as f64;
            let ret = 0.0015 * ((t * freq + phase).sin())
                + 0.0008 * (((t * 0.31) + phase * 1.7).cos())
                + ((si as f64) - (n_syms as f64) * 0.5) * 0.00015;
            let o = px * (1.0 + 0.35 * ret);
            let c = (px * (1.0 + ret)).max(1.0);
            let h = o.max(c) * 1.008;
            let l = o.min(c) * 0.992;
            let v = 150_000.0 + ((si + 1) as f64) * 25_000.0 + (di as f64) * 400.0;
            let a = v * c;

            td.push(d_str.as_str());
            ts.push(sym.as_str());
            open.push(o);
            high.push(h);
            low.push(l);
            close.push(c);
            vwap.push(0.5 * (o + c));
            vol.push(v);
            amt.push(a);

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
    ])
    .expect("synthetic DataTable builds");

    let mut env_opts = InMemoryEnvOptions::default();
    env_opts.calendar_dates = Some(dates.to_vec());
    (table, env_opts)
}

fn make_demo_pipeline_spec() -> (PipelineSpec, PipelineBookConfig) {
    let spec = PipelineSpec {
        name: Some("pure_rust_wave4b_demo".into()),
        mask: Some("U_liq".into()),
        universes: vec![UniverseSpecDto {
            name: "U_liq".into(),
            expr: "gt(close, 1.0)".into(),
            parent: None,
            description: Some("Synthetic liquidity mask".into()),
        }],
        factors: vec![
            ("rev5".into(), "neg(ts_delta(close, 5))".into()),
            (
                "mom3".into(),
                "ts_mean(div(close, delay(close, 1)), 3)".into(),
            ),
        ],
        external_factor_hashes: BTreeMap::new(),
        learned_features: None,
        models: Some(vec![(
            "ridge".into(),
            ModelSpec::Linear(LinearSpec {
                model: "ridge".into(),
                cadence_days: 5,
                alpha: Some(1.0),
                post_zscore: true,
                ..LinearSpec::default()
            }),
        )]),
        blend: None,
        optimizer_json: None,
        direct_weights_guardrail: None,
        execution: Some(ExecutionSpec {
            tier: "t2".into(),
            sizing: Some("nav".into()),
            execution: "open".into(),
            booksize: 1_000_000.0,
            fee: Some(0.0005),
            slippage: Some(0.0),
            tradable: false,
            ..ExecutionSpec::default()
        }),
    };

    let opt_spec = ResearchOptSpec {
        mode: PortfolioMode::LongOnly,
        solver: ResearchOptSolver::Kkt,
        covariance: ResearchCovModel::None,
        rebalance_every: 1,
        max_weight: 0.35,
        target_sum: Some(1.0),
        ..ResearchOptSpec::default()
    };

    (spec, PipelineBookConfig::new(opt_spec))
}

fn build_lab(table: DataTable, env_opts: InMemoryEnvOptions, dates: &[NaiveDate]) -> AlfarsLab {
    let mut built = AlfarsLab::from_data_table(
        table,
        DirectLabOptions {
            env_opts,
            data_range: None,
        },
    )
    .expect("from_data_table succeeds");
    let first = *dates.first().expect("non-empty dates");
    let last = *dates.last().expect("non-empty dates");
    built
        .lab
        .set_cutoff(cutoff_date_to_timestamp(last))
        .expect("set_cutoff succeeds");
    built
        .lab
        .set_data_range(naive_window_to_date_range((first, last), "data_range").expect("range"))
        .expect("set_data_range succeeds");
    built.lab
}

#[test]
fn pipeline_runner_end_to_end_run_predict_live_and_pseudo_prod_parity() {
    let dates = synthetic_business_dates(NaiveDate::from_ymd_opt(2024, 1, 2).unwrap(), 55);
    let (table, env_opts) = make_synthetic_panel(&dates, 10);
    let mut lab = build_lab(table, env_opts, &dates);

    let (spec, book_cfg) = make_demo_pipeline_spec();
    let fit_window = (dates[5], dates[29]);
    let inf_window = (dates[30], dates[54]);

    // 1. Pure-Rust `PipelineRunner::run` (Universe -> Factors -> Linear Model -> Opt -> Backtest).
    let run_opts = PipelineRunOptions {
        fit_window: Some(fit_window),
        inference_window: Some(inf_window),
        optimizer: Some(book_cfg.clone()),
        max_threads: Some(2),
        run_backtest: true,
        ..PipelineRunOptions::default()
    };
    let outcome = PipelineRunner::run(&mut lab, &spec, &run_opts)
        .expect("PipelineRunner::run succeeds without PyO3");

    assert_eq!(outcome.factors.len(), 2);
    assert_eq!(outcome.models.len(), 1);
    assert_eq!(outcome.signal_record.lag_sessions(), 1);
    let opt = outcome.opt.as_ref().expect("optimizer result produced");
    assert_eq!(opt.lag_sessions, 1);
    assert!(!opt.dates.is_empty());
    let bt = outcome.backtest.as_ref().expect("backtest report produced");
    assert!(!bt.dates.is_empty());
    assert!(bt.summary.total_return.is_finite());
    assert_eq!(outcome.funnel.len(), 1);

    // 2. Pure-Rust `PipelineRunner::predict_live` (`lag_sessions == 0`, next-open execution).
    let live_opts = PipelineLiveOptions {
        as_of: Some(dates[45]),
        fit_window: Some(fit_window),
        current_weights_by_symbol: Some(BTreeMap::from([
            ("SYN0000.SZ".to_string(), 0.25),
            ("UNKNOWN_TICKER".to_string(), 0.05),
        ])),
        optimizer: Some(book_cfg.clone()),
        refit_mode: LiveRefitMode::AnchoredCadence,
        unknown_initial_policy: UnknownInitialPolicy::Warn,
        max_threads: Some(2),
        ..PipelineLiveOptions::default()
    };
    let (live_pred, warnings) = PipelineRunner::predict_live(&mut lab, &spec, &live_opts)
        .expect("PipelineRunner::predict_live succeeds without PyO3");

    assert_eq!(live_pred.lag_sessions, 0);
    assert_eq!(live_pred.for_execution_session, "next_open");
    assert_eq!(
        live_pred.as_of_date,
        dates[45].format("%Y-%m-%d").to_string()
    );
    assert_eq!(live_pred.symbols.len(), 10);
    assert_eq!(warnings.len(), 1, "expected warning for UNKNOWN_TICKER");
    assert!(warnings[0].contains("UNKNOWN_TICKER"));
    let tw = live_pred
        .target_weights
        .as_ref()
        .expect("optimizer target weights present");
    let w_sum: f64 = tw.iter().filter(|v| v.is_finite()).sum();
    assert!(
        (w_sum - 1.0).abs() <= 1e-6,
        "long-only target weights should sum to 1.0 (got {w_sum})"
    );

    // 3. Pure-Rust `PipelineRunner::run_pseudo_prod` + Matrix-vs-Pseudo-Prod parity verification.
    let pp_req = PseudoProdRequest {
        fit_window: Some(fit_window),
        window: Some(inf_window),
        initial_cash: 1_000_000.0,
        matching: "bar".into(),
        refit_mode: LiveRefitMode::AnchoredCadence,
        optimizer: Some(book_cfg),
        max_threads: Some(2),
        ..PseudoProdRequest::default()
    };
    let pp_out = PipelineRunner::run_pseudo_prod(&mut lab, &spec, &pp_req)
        .expect("PipelineRunner::run_pseudo_prod succeeds without PyO3");

    assert!(!pp_out.dates.is_empty());
    assert!(pp_out.summary_data.final_nav.is_finite());
    let batch = pp_out
        .build_record_batch()
        .expect("PseudoProdOutcome Arrow batch builds");
    assert_eq!(batch.num_columns(), 9);
    assert_eq!(batch.num_rows(), pp_out.dates.len());

    let mat_sig = outcome
        .signal
        .to_raw_matrix(&lab, &outcome.models)
        .expect("signal matrix extraction succeeds");
    let mat_opt = RawMatrix::from_opt_result(opt);
    let mat_status: HashMap<String, String> = opt
        .diagnostics
        .dates
        .iter()
        .cloned()
        .zip(opt.diagnostics.solver_status.iter().cloned())
        .collect();
    let mat_rets: HashMap<String, f64> = bt
        .dates
        .iter()
        .map(|d| format_ymd(alfars_core::time::Date::try_from(*d).unwrap()))
        .zip(bt.returns.iter().copied())
        .collect();

    let parity = pp_out
        .compare_matrix_raw(
            Some(&mat_sig),
            Some(&mat_opt),
            &mat_status,
            &mat_rets,
            1e-6,
            1e-3,
            0.05,
        )
        .expect("compare_matrix_raw succeeds");
    assert!(
        parity.passed,
        "Matrix vs Pseudo-Prod parity failed: sig_diff={:.3e}, w_diff={:.3e}, status_rate={:.3}, te={:.4}, nav_diff={:.4}",
        parity.signal_max_abs_diff,
        parity.weight_max_abs_diff,
        parity.solver_status_match_rate,
        parity.nav_tracking_error,
        parity.final_nav_diff,
    );
}

#[test]
fn pipeline_runner_audit_truncation_table_zero_tol_passes() {
    let dates = synthetic_business_dates(NaiveDate::from_ymd_opt(2024, 1, 2).unwrap(), 55);
    let (table, env_opts) = make_synthetic_panel(&dates, 10);
    let (spec, book_cfg) = make_demo_pipeline_spec();

    let fit_window = (dates[5], dates[29]);
    let inf_window = (dates[30], dates[54]);
    let cutoffs = vec![dates[38], dates[48]];

    let audit_opts = TruncationTableAuditOptions {
        fit_window: Some(fit_window),
        inference_window: Some(inf_window),
        optimizer: Some(book_cfg),
        max_threads: Some(2),
        ..TruncationTableAuditOptions::default()
    };

    let outcome = PipelineRunner::audit_truncation_table(
        &table,
        &env_opts,
        &spec,
        &cutoffs,
        0.0,
        &audit_opts,
    )
    .expect("audit_truncation_table succeeds without PyO3");

    assert!(
        outcome.report.passed,
        "expected tol=0.0 truncation audit pass, got max_abs_diff={}, first_violation={:?}",
        outcome.report.max_abs_diff, outcome.first_violation
    );
    assert_eq!(outcome.report.max_abs_diff, 0.0);
    assert_eq!(outcome.report.universe_mismatch_cells, 0);
    assert!(outcome.first_violation.is_none());
    assert_eq!(outcome.report.per_date.len(), 2);
}
