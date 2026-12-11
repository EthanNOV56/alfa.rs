//! Complete genuine three-method boundary witness for CR-167.
use super::*;

#[test]
#[ignore = "requires genuine full-period replay source and export directory"]
fn strat_research_full_period_real() {
    use alfars_audit::{AuditEngine, SignerHandle};
    use alfars_core::ids::StorageHandle;
    use alfars_core::time::{Date, SystemClock, Timestamp};
    use alfars_persistence::PersistenceStore;

    let root = std::path::PathBuf::from(std::env::var_os("ALFARS_TEST_FULL_REPLAY_DIR").unwrap());
    let config = root.join("factor-warehouse.toml");
    let plan: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("plan.json")).unwrap()).unwrap();
    let clock = Box::new(SystemClock::new());
    let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle(0));
    let mut lab = AlfarsLab::new(
        clock,
        PersistenceStore::new(StorageHandle(0), "full-replay-real".into()),
        audit,
    );
    let env = alfars_data::from_config(&config).unwrap();
    lab.bind_profile(&env.scope, None);
    lab.bind_data_env(env);
    let (warehouse, profile) = crate::load_factor_warehouse_config(&config)
        .unwrap()
        .unwrap();
    lab.bind_factor_warehouse(warehouse, profile).unwrap();
    let cutoff = chrono::DateTime::parse_from_rfc3339("2026-10-04T03:22:30Z")
        .unwrap()
        .timestamp_micros();
    lab.set_cutoff(Timestamp::from_micros(cutoff.try_into().unwrap()))
        .unwrap();
    let cap = 8 * 1024 * 1024 * 1024;
    let id = plan["plan_id"].as_str().unwrap();
    let selection = lab.select_lgbm_catalog(id, 0.70, cap).unwrap();
    assert_eq!(selection.summary().pool.len(), 3);
    assert!(selection.summary().selected.len() >= 2);
    let fit = DateRange::new(
        Date::from_civil(2019, 10, 8).unwrap(),
        Date::from_civil(2019, 12, 31).unwrap(),
    )
    .unwrap();
    let inference = DateRange::new(
        Date::from_civil(2020, 1, 2).unwrap(),
        Date::from_civil(2020, 1, 17).unwrap(),
    )
    .unwrap();
    let model = lab
        // Use the existing 64-tree experiment preset. The retained eight-tree
        // fitted case below correctly rejects because genuine ties empty a bin.
        .research_lgbm_catalog(&selection, fit, inference, 6, 64, cap)
        .unwrap();
    strat_research_full_period_boundaries(&model);
    check_fitted_allocation(
        &model.fitted,
        model.baseline.signal.instruments.len(),
        selection.summary().selected.len(),
    );
    assert!(lab.backtest_lgbm_research(&model, 1).is_err());
    let first = model
        .baseline
        .signal
        .rows
        .iter()
        .position(|d| d.date() == fit.start)
        .unwrap();
    let full = lab.backtest_lgbm_research(&model, cap).unwrap();
    let old = lab
        .backtest_lgbm_research_interval(&model, cap, false)
        .unwrap();
    check(
        &full,
        &old,
        first,
        &model.baseline.signal,
        &root,
        "lightgbm",
    );
    let ids = selection
        .summary()
        .selected
        .iter()
        .map(|entry| entry.definition_id.clone())
        .collect::<Vec<_>>();
    let pair = lab
        .research_factor_benchmarks(id, &ids, fit, inference, 6, cap)
        .unwrap();
    let equal = pair.equal_weight();
    let ic = pair.ic_weighted();
    let fitted_bound = check_fitted_allocation(
        &equal.fitted,
        equal.baseline.signal.instruments.len(),
        ids.len(),
    );
    check_fitted_allocation(&ic.fitted, ic.baseline.signal.instruments.len(), ids.len());
    let metadata = alfars_core::codec::canonical_json::canonical_json_exact_len(&(
        &equal.summary,
        &ic.summary,
        equal.origin.selection.inputs(),
        equal.origin.selection.summary_json().unwrap(),
        &equal.origin.coverage,
        &equal.origin.required_fields,
        &equal.label.source_input_version,
    ))
    .unwrap()
        * 32
        + equal.summary["windows"].as_array().unwrap().len() * ids.len() * 4096;
    let (_, pair_bound) = super::allocation_real::caller_envelope(
        equal.baseline.signal.rows.len(),
        equal.baseline.signal.instruments.len(),
        fitted_bound,
        metadata,
        0,
    );
    assert!(equal.retained_allocation_bytes <= pair_bound);
    println!(
        "CALLER_PAIR_BOUND actual={} bound={pair_bound}",
        equal.retained_allocation_bytes
    );
    for (method, score) in [
        ("equal_zscore", pair.equal_weight()),
        ("positive_pearson_ic", pair.ic_weighted()),
    ] {
        let full = lab.backtest_factor_benchmark(score, cap).unwrap();
        let old = lab
            .backtest_factor_benchmark_interval(score, cap, false)
            .unwrap();
        check(&full, &old, first, &score.baseline.signal, &root, method);
    }
    println!(
        "FULL_PERIOD_REAL methods=3 continuous_IS_OOS=true native_empty_start_lower_bound=true"
    );
}

fn check_fitted_allocation(
    scores: &super::super::fitted::FittedScores,
    assets: usize,
    features: usize,
) -> usize {
    let cells = scores.dates.len() * assets;
    assert_eq!(scores.values.capacity(), cells);
    assert_eq!(scores.missing.capacity(), cells);
    assert_eq!(scores.dates.capacity(), scores.dates.len());
    let bound =
        super::super::fitted::FittedScores::allocation_bound(scores.dates.len(), assets, features)
            .unwrap();
    let actual = scores.retained_bytes().unwrap();
    assert!(actual <= bound);
    println!("FITTED_CALLER_BOUND cells={cells} actual={actual} bound={bound}");
    bound
}

fn check(
    full: &StratResearchBacktest,
    old: &StratResearchBacktest,
    first: usize,
    signal: &alfars_contracts::alpha::signal::SignalValues,
    root: &std::path::Path,
    method: &str,
) {
    assert_eq!(full.dates, signal.rows[first - 1..]);
    assert!(full.dates.len() > old.dates.len());
    assert!(old.summary["carry_at_split"].is_null());
    let periods = full.summary["evaluation_periods"].as_array().unwrap();
    assert_eq!(periods.len(), 2);
    assert_eq!(periods[1]["start"], full.summary["inference_start"]);
    let carry = &full.summary["carry_at_split"];
    assert_eq!(carry["date"], periods[0]["end"]);
    assert!(!carry["positions"].as_array().unwrap().is_empty());
    let book = full.summary["booksize"].as_f64().unwrap();
    let period_pnl = periods
        .iter()
        .map(|p| p["net_return"].as_f64().unwrap())
        .sum::<f64>();
    assert!((period_pnl - full.net_pnl.iter().sum::<f64>() / book).abs() < 1e-12);
    let result = |value: &StratResearchBacktest| {
        serde_json::json!({
            "dates":value.dates.iter().map(|d|d.days()).collect::<Vec<_>>(),
            "net_pnl":value.net_pnl,"gross_pnl":value.gross_pnl,"commission":value.commission,
            "slippage":value.slippage,"turnover":value.turnover,"nav":value.nav,
            "benchmark_nav":value.benchmark_nav,"excess":value.excess,"summary":value.summary,
        })
    };
    serde_json::to_writer(
        std::fs::File::create(root.join(format!("{method}-result.json"))).unwrap(),
        &serde_json::json!({"full":result(full),"old_oos":result(old)}),
    )
    .unwrap();
}

fn strat_research_full_period_boundaries(model: &StratLgbmResearch) {
    // Alter only genuine native metadata to test gaps, overlap and wrong shape.
    let mut scores = super::super::fitted::FittedScores {
        dates: model.fitted.dates.clone(),
        values: model.fitted.values.clone(),
        missing: model.fitted.missing.clone(),
        summary: model.fitted.summary.clone(),
    };
    let initial = &model.windows[0];
    let validate = |scores: &super::super::fitted::FittedScores| {
        FittedScoreSpan::new(
            scores,
            &model.baseline.signal,
            model.origin.as_ref().unwrap(),
            initial.training_start,
            initial.training_end,
        )
        .is_ok()
    };
    assert!(validate(&scores));
    let width = model.baseline.signal.instruments.len();
    scores.dates.remove(0);
    scores.values.drain(..width);
    scores.missing.drain(..width);
    assert!(!validate(&scores));
    scores.dates.clone_from(&model.fitted.dates);
    scores.values.clone_from(&model.fitted.values);
    scores.missing.clone_from(&model.fitted.missing);
    scores.dates.swap(0, 1);
    assert!(!validate(&scores));
    scores.dates.swap(0, 1);
    scores.dates.pop();
    assert!(!validate(&scores));
    scores.dates.clone_from(&model.fitted.dates);
    scores.values.pop();
    assert!(!validate(&scores));
}

#[test]
fn strat_research_full_period_pending_claim_real() {
    let (dates, symbols, kernel) = alfars_executor::legacy::serial_matrix::hongyuan_carry_fixture();
    assert_eq!(kernel.resolutions.len(), 1);
    let resolution = &kernel.resolutions[0];
    assert_eq!(resolution.terms.event_id, "hongyuan-2015");
    let split = resolution.conversion_row + 1;
    let carry = research_carry(&dates, &kernel, &symbols, split);
    let claims = carry["pending_claims"].as_array().unwrap();
    assert_eq!(claims.len(), 1);
    let mark = kernel
        .pending_marks
        .iter()
        .find(|mark| mark.row == split - 1)
        .unwrap();
    assert_eq!(claims[0]["event_id"], resolution.terms.event_id);
    assert_eq!(claims[0]["revision"], resolution.terms.revision);
    assert_eq!(claims[0]["raw_quantity"], resolution.raw_entitlement);
    assert_eq!(claims[0]["value"], mark.value);
    assert_eq!(claims[0]["mark_date"], dates[mark.source_row].days());
    assert_eq!(carry["date"], dates[resolution.conversion_row].days());
    assert_eq!(carry["next_decision"], dates[split].days());
    assert_eq!(claims[0]["source"], kernel.source_fingerprint);
    let released = resolution.release_row.unwrap();
    assert!(
        research_carry(&dates, &kernel, &symbols, released + 1)["pending_claims"]
            .as_array()
            .unwrap()
            .is_empty()
    );
}

#[test]
#[ignore = "requires the retained genuine CR-156 eight-tree score export"]
fn strat_research_full_period_tied_scores_real() {
    let root =
        std::path::PathBuf::from(std::env::var_os("ALFARS_TEST_FITTED_REFERENCE_DIR").unwrap());
    let native: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("native-model.json")).unwrap()).unwrap();
    let metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("metadata.json")).unwrap()).unwrap();
    assert_eq!(
        native["selection"]["source_identity"],
        metadata["source_identity"]
    );
    assert_eq!(
        native["windows"][0]["model_text"]
            .as_str()
            .unwrap()
            .matches("\nTree=")
            .count(),
        8
    );
    let dates = native["fitted_dates"].as_array().unwrap();
    let row = dates.iter().position(|day| *day == 18180).unwrap();
    let assets = metadata["instruments"].as_array().unwrap().len();
    let values = native["fitted_values"].as_array().unwrap();
    let reasons = native["fitted_missing"].as_array().unwrap();
    let scores = values[row * assets..(row + 1) * assets]
        .iter()
        .zip(&reasons[row * assets..(row + 1) * assets])
        .map(|(value, reason)| {
            assert_eq!(value.is_null(), !reason.is_null());
            value.as_f64()
        })
        .collect::<Vec<_>>();
    let labels_res = alfars_expr::kernels::cs::cs_qcut(&scores, 5);
    assert!(labels_res.is_ok(), "cs_qcut failed: {labels_res:?}");
    let Ok(labels) = labels_res else {
        return;
    };
    let counts: Vec<_> = (0..5)
        .map(|bin| labels.iter().filter(|label| **label == Some(bin)).count())
        .collect();
    assert_eq!(counts, [35, 149, 0, 43, 73]);
    assert!(!(0..5).all(|bin| labels.contains(&Some(bin))));
    println!(
        "FULL_PERIOD_TIED_REAL date=2019-10-11 bins={counts:?}; original missing-bin rejection retained"
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn capture(
    research: &ResearchScoreView<'_>,
    first: usize,
    dates: &[TradingDate],
    columns: &[Option<usize>],
    weights: &[f64],
    rows: &[WeightRowState],
    close: &[f64],
    vwap: &[f64],
    states: &[TradableState],
    kernel: &alfars_executor::legacy::serial_matrix::ShareExchangeKernelOutput,
    cost: &alfars_executor::MatrixCostDecl,
    book: f64,
    symbols: &[String],
) {
    let Some(root) = std::env::var_os("ALFARS_TEST_FULL_REPLAY_DIR") else {
        return;
    };
    let scores = (first - 1..first - 1 + dates.len())
        .flat_map(|row| {
            let (values, missing) = research.score_row(row);
            columns
                .iter()
                .map(move |column| column.and_then(|i| missing[i].is_none().then_some(values[i])))
        })
        .collect::<Vec<_>>();
    let method = research
        .benchmark_summary
        .and_then(|v| v["method"].as_str())
        .unwrap_or("lightgbm");
    let mode = if research.fitted.is_some() {
        "full"
    } else {
        "old-oos"
    };
    let out = serde_json::json!({
        "dates":dates.iter().map(|d|d.days()).collect::<Vec<_>>(),"symbols":symbols,
        "scores":scores,"weights":weights,"row_states":rows.iter().map(|v|format!("{v:?}")).collect::<Vec<_>>(),
        "close":close,"vwap":vwap,"states":states.iter().map(|v|format!("{v:?}")).collect::<Vec<_>>(),
        "cost":cost,"booksize":book,"ending_position":kernel.ordinary.ending_position,
        "executed_delta":kernel.ordinary.executed_delta,"gross_pnl":kernel.ordinary.gross_pnl,
        "net_pnl":kernel.ordinary.net_pnl,"commission":kernel.ordinary.commission,
        "slippage":kernel.ordinary.slippage,"turnover":kernel.ordinary.executed_turnover,
        "pending_marks":kernel.pending_marks,"resolutions":kernel.resolutions,
    });
    serde_json::to_writer(
        std::fs::File::create(
            std::path::PathBuf::from(root).join(format!("{method}-{mode}-inputs.json")),
        )
        .unwrap(),
        &out,
    )
    .unwrap();
}
