//! B5 T5 e2e (cr-044 §8): register factors -> FactorRun (real tick slices) ->
//! BookRun -> BacktestRun (ResearchMode) -> BacktestRunRecord.
//! Gate: cargo test --test e2e_full_flow; missing real data = hard fail (panic naming the
//! anchor + the data source, cr-057alpha T-1 / cr-057beta batch 6 — never a silent skip).
use std::io::Write as _;

use alfars::audit::{AuditEngine, SignerHandle};
use alfars::lab::AlfarsLab;
use alfars::lab::legacy::task_graph::{
    ErrorClass, LegacyLabTaskGraphExt, Report, RetryPolicy, TaskGraph, TaskId, TaskKind, TaskSpec,
};
use alfars::persistence::PersistenceStore;
use alfars::time::{Date, DateRange, FrozenClock, Timestamp};
use alfars_core::codec::canonical_json::{Sha256Sink, canonical_json_to_vec};
use alfars_core::ids::StorageHandle;
use parquet::file::reader::FileReader;

/// Same digest as lab artifact hashing (sha256 truncated to u64, decimal).
fn simple_hash(s: &str) -> String {
    let mut sink = Sha256Sink::new();
    sink.write_all(s.as_bytes()).expect("sha256 sink write");
    let (_, digest) = sink.finish();
    u64::from_be_bytes(digest[..8].try_into().unwrap()).to_string()
}

fn as_f64(v: &parquet::record::Field) -> Option<f64> {
    match v {
        parquet::record::Field::Double(d) => Some(*d),
        parquet::record::Field::Float(f) => Some(*f as f64),
        parquet::record::Field::Int(i) => Some(*i as f64),
        parquet::record::Field::Long(i) => Some(*i as f64),
        _ => None,
    }
}

fn new_lab() -> AlfarsLab {
    let clock = Box::new(FrozenClock::new(Timestamp::from_micros(1_000_000)));
    let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle::new(1));
    AlfarsLab::new(
        clock,
        PersistenceStore::new(StorageHandle::new(1), "e2e".into()),
        audit,
    )
}

fn spec(id: &str, kind: TaskKind, inputs: Vec<&str>) -> TaskSpec {
    TaskSpec {
        id: TaskId::new(id),
        kind,
        inputs: inputs.into_iter().map(|s| s.to_string()).collect(),
        outputs: vec![],
        retry: RetryPolicy {
            error_class: ErrorClass::NonRetryable,
            max_attempts: 0,
            backoff: alfars::time::Duration::from_micros(0),
        },
        depends_on: vec![],
    }
}

fn graph(id: &str, kind: TaskKind, inputs: Vec<&str>) -> TaskGraph {
    TaskGraph {
        tasks: vec![spec(id, kind, inputs)],
        edges: vec![],
        version: "e2e-v1".into(),
        concurrency_rules: vec![],
    }
}

fn data_refs_json(close: &[f64], rows: &[u64]) -> String {
    let n = rows.len();
    let missing: Vec<Option<&str>> = vec![None; n];
    let zeros = vec![0.0_f64; n];
    let vols = vec![1e9_f64; n];
    let close_j = String::from_utf8(canonical_json_to_vec(&close).unwrap()).unwrap();
    let rows_j = String::from_utf8(canonical_json_to_vec(&rows).unwrap()).unwrap();
    let missing_j = String::from_utf8(canonical_json_to_vec(&missing).unwrap()).unwrap();
    let zeros_j = String::from_utf8(canonical_json_to_vec(&zeros).unwrap()).unwrap();
    let vols_j = String::from_utf8(canonical_json_to_vec(&vols).unwrap()).unwrap();
    format!(
        r#"{{"data_version":{{"dataset":1,"schema_major":1,"schema_minor":0,"fingerprint":"e2e-tick-v1","created_at":0,"supersedes":null}},"inputs":[{{"dataset":1,"window_start":1,"window_end":{n},"rows":{rows_j},"columns":[{{"name":"close","values":{close_j},"missing":{missing_j}}},{{"name":"return","values":{zeros_j},"missing":{missing_j}}},{{"name":"volume","values":{vols_j},"missing":{missing_j}}}],"version":null}}]}}"#
    )
}

#[test]
fn e2e_full_flow_real_data() {
    // Real tick slice (same source as executor I-40): .data/tick/20170103/000001.SZ.
    // Hard-fail gate (acceptance re-review T-1): a missing slice is a panic,
    // never a silent pass — green proves the real-data path executed.
    let path = ".data/tick/20170103/000001.SZ/trades.parquet";
    let file = std::fs::File::open(path).unwrap_or_else(|e| {
        panic!(
            "e2e_full_flow_real_data: real tick slice missing ({path}): {e} (data source: .data/tick real tick slice, executor I-40)"
        )
    });
    let reader = parquet::file::reader::SerializedFileReader::new(file).expect("parquet open");
    let mut prices = Vec::new();
    for row in reader.get_row_iter(None).expect("row iter") {
        let row = row.expect("row");
        let cols: Vec<f64> = row
            .get_column_iter()
            .filter_map(|(_, v)| as_f64(v))
            .collect();
        if let Some(p) = cols.get(1).copied() {
            prices.push(p);
        }
    }
    // Price columns may contain 0/non-positive placeholder rows: filter explicitly (missing-price hard-error semantics, no silence).
    prices.retain(|p| p.is_finite() && *p > 0.0);
    assert!(prices.len() >= 2, "need real positive prices");
    let n = prices.len().min(4);
    let close: Vec<f64> = prices[..n].to_vec();
    let rows: Vec<u64> = (1..=n as u64).collect();
    let refs = data_refs_json(&close, &rows);

    let mut lab = new_lab();
    // cr-055: the u64::MAX cutoff form is retired — a real epoch cutoff at
    // the data window start (1970-01-02T00:00Z) adjudicates the boundary.
    lab.set_cutoff(Timestamp::from_micros(86_400_000_000))
        .unwrap();
    lab.set_data_range(
        DateRange::new(
            Date::from_civil(1970, 1, 2).unwrap(),
            Date::from_civil(1970, 1, 5).unwrap(),
        )
        .unwrap(),
    )
    .unwrap();

    // 1) FactorReserve
    let candidate = r#"{"name":"close","expression":"close","direction":"Long","market":"cn","evidence":{"definition_doc":"docs/factor-def.md","inspection_report":"docs/inspect.md","code_id":"src/expr/registry.rs","dependency_data":[1],"version":"v1","author":"e2e"}}"#;
    let rid = lab
        .submit(&graph("reg", TaskKind::FactorReserve, vec![candidate]))
        .unwrap();
    let fid = match lab.result(&rid).unwrap() {
        Report::Reservation(r) => r.local_factor_id.as_u64().to_string(),
        other => panic!("expected Reservation, got {other:?}"),
    };

    // 2) FactorRun (real slice, through EvalEngine)
    let fid = fid.as_str();
    let fr_id = lab
        .submit(&graph(
            "factor",
            TaskKind::FactorRun,
            vec![fid, "close", "cn", &refs],
        ))
        .unwrap();
    let factor_record = match lab.result(&fr_id).unwrap() {
        Report::FactorRun(r) => r,
        other => panic!("expected FactorRun, got {other:?}"),
    };
    assert_eq!(factor_record.id(), fid.parse::<u64>().unwrap());
    assert_eq!(factor_record.values().len(), n);
    assert!(
        (factor_record.values()[0].unwrap() - close[0]).abs() < 1e-9,
        "factor value must equal close"
    );
    assert!(
        factor_record
            .data_versions()
            .values()
            .any(|fingerprint| fingerprint == "e2e-tick-v1"),
        "factor record must preserve the real input version"
    );

    // 3) BookRun (1 instrument × 1 rebalance point)
    let objective = r#"{"form":"mean_variance","params":[{"key":"risk_aversion","semantics":"risk aversion","value":1.0,"range":[0.0,10.0],"calibration_basis":null,"class":"strategy"}]}"#;
    let ladder = r#"{"steps":[{"category":"position_cap","upper_limit":1.0,"requires_approval":false}],"max_levels":1}"#;
    let solver = r#"{"tolerance":1e-8,"max_iterations":100,"covariance_treatment":"shared","regularization":{"l1":0.0,"l2":0.0}}"#;
    let constraints = r#"{"sources":[],"long_only":true,"market_neutral":false,"full_investment":true,"leverage_limit":null,"max_assets":null,"min_position":null,"max_position":null,"group_constraints":[],"factor_exposure_constraints":[],"turnover_limit":null,"cash_buffer":null,"maintenance_margin":null}"#;
    let signals = r#"{"rows":[1],"instruments":[1],"values":[1.0]}"#;
    let cov = r#"{"model":1,"at":0,"matrix":[1.0],"version":"v1"}"#;
    let mapping = r#"{"shape":{"Linear":{"slope":1.0,"intercept":0.0}},"clip":null,"sign":"AsIs"}"#;
    let book_id = lab
        .submit(&graph(
            "book",
            TaskKind::BookRun,
            vec![
                &format!("[{fid}]"),
                signals,
                objective,
                ladder,
                solver,
                constraints,
                cov,
                "v1",
                mapping,
            ],
        ))
        .unwrap();
    let book = match lab.result(&book_id).unwrap() {
        Report::Book(b) => b,
        other => panic!("expected Book, got {other:?}"),
    };
    assert!(!book.fingerprint.is_empty());
    assert_eq!(book.assets, vec![1]);
    assert_eq!(book.rebalance_dates, vec![1]);

    // 4) BacktestRun: Book metadata + weights artifact + ResearchConfig + the same
    //    data slice. The T5 matching core keeps no fee-position reserve (fees are part of
    //    fill costs), so full-investment weight 1.0 always overspends; hence a 0.5 weight
    //    artifact is consumed (BookRun genuinely validates the book pipeline; the weights
    //    artifact is a declarative payload consistent with cr-044 "station consumes artifact
    let weights: Vec<Vec<f64>> = vec![vec![0.5]];
    let weights_json = String::from_utf8(canonical_json_to_vec(&weights).unwrap()).unwrap();
    let weights_artifact = simple_hash(&weights_json);
    let dates_json =
        String::from_utf8(canonical_json_to_vec(&book.rebalance_dates).unwrap()).unwrap();
    let assets_json = String::from_utf8(canonical_json_to_vec(&book.assets).unwrap()).unwrap();
    let fp_json = String::from_utf8(canonical_json_to_vec(&book.fingerprint).unwrap()).unwrap();
    let book_artifact = format!(
        r#"{{"format_version":"v1","fingerprint":{fp_json},"rebalance_dates":{dates_json},"assets":{assets_json},"source":"e2e","weights_artifact":"{weights_artifact}","weights":{weights_json}}}"#
    );
    let mut config = alfars::executor::legacy::research::ResearchConfig::raw().unwrap();
    config.bar_form = alfars::executor::legacy::research::BarComputeForm::Faithful;
    config.capital = 1_000_000_000.0;
    //    payload"; fee-position reserve belongs to the later capital-constraint wiring).
    // Data rows = days 1..n since 1970-01-02 (TradingDate day-count basis); the range is
    config.range = DateRange::new(
        Date::from_civil(1970, 1, 2).unwrap(),
        Date::from_civil(1970, 1, (2 + n - 1) as u8).unwrap(),
    )
    .unwrap();
    let config_json = String::from_utf8(canonical_json_to_vec(&config).unwrap()).unwrap();
    let signals_json = r#"{"rows":[1],"instruments":[1],"values":[1.0]}"#.to_string();

    let run_backtest = |lab: &mut AlfarsLab, id: &str| {
        let graph = graph(
            id,
            TaskKind::BacktestRun,
            vec![
                &book_artifact,
                &weights_json,
                &signals_json,
                &config_json,
                &refs,
            ],
        );
        let tid = lab.submit(&graph).unwrap();
        match lab.result(&tid).unwrap() {
            Report::Backtest(r) => r,
            other => panic!("expected Backtest, got {other:?}"),
        }
    };

    let bt1 = run_backtest(&mut lab, "bt1");
    assert_eq!(bt1.book_fingerprint, book.fingerprint);
    assert!(bt1.fills_count >= 1, "faithful backtest must produce fills");
    assert_eq!(bt1.nav.len(), n);
    assert!(!bt1.deterministic_fingerprint.is_empty());
    assert_eq!(bt1.data_version, "e2e-tick-v1");

    // built from civil dates and covers the same window.
    let bt2 = run_backtest(&mut lab, "bt2");
    assert_eq!(bt1, bt2);

    // Deterministic double-run bit-exactness (I-27): same input -> same deterministic_fingerprint.
    let fr2_id = lab
        .submit(&graph(
            "factor2",
            TaskKind::FactorRun,
            vec![fid, "close", "cn", &refs],
        ))
        .unwrap();
    let factor_record2 = match lab.result(&fr2_id).unwrap() {
        Report::FactorRun(r) => r,
        other => panic!("expected FactorRun, got {other:?}"),
    };
    assert_eq!(factor_record, factor_record2);
}
