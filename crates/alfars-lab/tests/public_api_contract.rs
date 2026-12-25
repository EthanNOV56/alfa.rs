//! Public API contract tests for `alfars-lab` (`ADR-020` Stage 1b).
//!
//! Exercises the core public surface 100% offline against explicitly synthetic
//! fixtures (no external market data, no PyO3, no network):
//! 1. Session open, monotonic `set_cutoff` generation stain chain, `set_data_range`,
//!    `watchdog`, and `close()`.
//! 2. `DataSpec` / `DataTable` direct in-memory session construction & dynamic PIT universe.
//! 3. Curated `FactorCatalog` loading & definition lookup.
//! 4. `TrialLedger` multi-instance L1 `ExclusiveFileLock` RMW, BH/BY FDR, DSR,
//!    and `Test` split OOS firewall (`LabError::Lookahead`).
//! 5. `FactorBoardServer` RFC 9112 HTTP/1.1 security (allowed `Host` `200`,
//!    DNS-rebinding `403`, missing `Host` `400`, premature EOF `400`, `POST` `405`)
//!    and clean worker join on `stop()`.
//! 6. `ml_bundle` desensitized export/verify/import round-trip, owner-only `0o600`
//!    `private_key.json`, symlink rejection on Unix, and `key_path`-inside-`bundle_dir`
//!    rejection.
//! 7. `PipelineSpec` order-independent canonical JSON/SHA-256 fingerprint and
//!    end-to-end synthetic `PipelineRunner::run`.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Duration;

use arrow::array::StringArray;
use chrono::{Datelike, Duration as ChronoDuration, NaiveDate};

use alfars_audit::{AuditEngine, SignerHandle};
use alfars_book::PortfolioMode;
use alfars_core::ids::StorageHandle;
use alfars_core::time::{Clock, Date, DateRange, Frequency, FrozenClock, Timestamp, TradingDate};
use alfars_data::panel::dataspec::{ColumnData, DataTable, InMemoryEnvOptions};
use alfars_lab::data::{DirectLabOptions, cutoff_date_to_timestamp};
use alfars_lab::execution::reports::ExecutionSpec;
use alfars_lab::factors::library::DefinitionReadiness;
use alfars_lab::factors::matrix::FactorMatrixCandidate;
use alfars_lab::modeling::research_opt::{ResearchCovModel, ResearchOptSolver, ResearchOptSpec};
use alfars_lab::pipeline::runner::{
    ParityAuditOptions, PipelineBatchEntry, PipelineBatchOptions, PipelineBookConfig,
    PipelineRunOptions, PipelineRunner, TruncationTableAuditOptions, naive_window_to_date_range,
};
use alfars_lab::pipeline::{LinearSpec, ModelSpec, PipelineSpec, UniverseSpecDto};
use alfars_lab::{
    AlfarsLab, BundleTransform, ChunkedFactorEvalOptions, ContractMultiplierSpec,
    DeclarativeCandidateInput, DeclarativeFactorWarehouse, DeclarativeWarehouseConfig,
    DesensitizedExportRequest, FactorBoardConfig, FactorBoardServer, FactorTrialRecord,
    LabDesensitizedBundleRequest, LabError, StrategyTrialRecord, TestUnsealRecord, TrialLedger,
    TrialLedgerConfig, TrialLedgerMode, TrialScopeKey, TrialSplitRole, export_desensitized_bundle,
    import_desensitized_predictions_npy_bytes, verify_desensitized_bundle_dir,
};
use alfars_persistence::PersistenceStore;
use alfars_portfolio::LotRoundingPolicy;

fn synthetic_business_dates(start: NaiveDate, count: usize) -> Vec<NaiveDate> {
    let mut out = Vec::with_capacity(count);
    let mut cur = start;
    while out.len() < count {
        if cur.weekday().num_days_from_monday() < 5 {
            out.push(cur);
        }
        cur += ChronoDuration::days(1);
    }
    out
}

fn synthetic_ohlcv_table(dates: &[NaiveDate], n_syms: usize) -> (DataTable, InMemoryEnvOptions) {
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
        let mut px = 10.0 + (si as f64) * 2.5;
        let phase = (si as f64 + 1.0) * 0.37;
        for (di, d_str) in date_strs.iter().enumerate() {
            let t = di as f64;
            let ret = 0.002 * (t * 0.21 + phase).sin() + 0.0005 * (t * 0.13 + phase).cos();
            let o = px * (1.0 + 0.3 * ret);
            let c = (px * (1.0 + ret)).max(1.0);
            let h = o.max(c) * 1.01;
            let l = o.min(c) * 0.99;
            let v = 100_000.0 + (si as f64) * 15_000.0 + (di as f64) * 250.0;
            td.push(d_str.as_str());
            ts.push(sym.as_str());
            open.push(o);
            high.push(h);
            low.push(l);
            close.push(c);
            vwap.push(0.5 * (o + c));
            vol.push(v);
            amt.push(v * c);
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
    .expect("synthetic OHLCV DataTable");

    let env_opts = InMemoryEnvOptions {
        calendar_dates: Some(dates.to_vec()),
        ..InMemoryEnvOptions::default()
    };
    (table, env_opts)
}

#[test]
fn session_open_cutoff_generation_stain_and_close_contract() {
    let clock: Box<dyn Clock> = Box::new(FrozenClock::new(Timestamp::from_micros(1_000_000)));
    let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle::new(1));
    let store = PersistenceStore::new(StorageHandle::new(1), "contract-session".into());
    let mut lab = AlfarsLab::new(clock, store, audit);

    let c0 = Timestamp::from_civil_utc(2024, 6, 30, 0, 0, 0, 0).expect("valid utc");
    let ctx0 = lab.set_cutoff(c0).expect("initial set_cutoff");
    assert_eq!(ctx0.generation(), 0);
    assert_eq!(lab.research_ctx().expect("ctx0").generation(), 0);

    let range = DateRange::new(
        Date::from_civil(2024, 1, 2).expect("start"),
        Date::from_civil(2024, 6, 28).expect("end"),
    )
    .expect("ordered date range");
    lab.set_data_range(range).expect("set_data_range");

    // Re-setting cutoff increments the monotonic generation stain counter.
    let c1 = Timestamp::from_civil_utc(2024, 9, 30, 0, 0, 0, 0).expect("valid utc");
    let ctx1 = lab.set_cutoff(c1).expect("second set_cutoff");
    assert_eq!(ctx1.generation(), 1);

    let wd = lab.watchdog();
    assert!(wd.self_ok);

    lab.close().expect("first close succeeds");
    assert!(matches!(
        lab.set_cutoff(c1),
        Err(LabError::Internal(ref msg)) if msg.contains("closed")
    ));
}

#[test]
fn dataspec_and_dynamic_universe_contract() {
    let dates = synthetic_business_dates(NaiveDate::from_ymd_opt(2024, 1, 2).unwrap(), 10);
    let (table, mut env_opts) = synthetic_ohlcv_table(&dates, 6);
    env_opts.cutoff = Some(*dates.last().unwrap());

    let built = AlfarsLab::from_data_table(
        table,
        DirectLabOptions {
            env_opts,
            data_range: Some((*dates.first().unwrap(), *dates.last().unwrap())),
        },
    )
    .expect("from_data_table builds session");
    let mut lab = built.lab;

    lab.define_field_universe("U_all", "gt(close, 0.0)")
        .expect("dynamic universe registration");
    lab.define_universe_spec("U_liquid", "gt(amount, 100000.0)", Some("U_all"))
        .expect("child dynamic universe registration");
    assert!(lab.field_universe_def("U_all").is_some());
    let child = lab
        .field_universe_def("U_liquid")
        .expect("child dynamic universe lookup");
    assert_eq!(child.parent.as_deref(), Some("U_all"));
    let chain = lab
        .field_universe_chain("U_liquid")
        .expect("universe ancestry chain");
    assert_eq!(chain.len(), 2);
}

#[test]
fn factor_catalog_contract() {
    let dates = synthetic_business_dates(NaiveDate::from_ymd_opt(2024, 1, 2).unwrap(), 3);
    let (table, mut env_opts) = synthetic_ohlcv_table(&dates, 2);
    env_opts.cutoff = Some(*dates.last().unwrap());
    let built = AlfarsLab::from_data_table(
        table,
        DirectLabOptions {
            env_opts,
            data_range: Some((*dates.first().unwrap(), *dates.last().unwrap())),
        },
    )
    .expect("from_data_table");

    let catalog = built.lab.factor_catalog(None).expect("factor_catalog");
    assert_eq!(catalog.library_version, "daily-public-curated-v1");
    assert!(catalog.counts.unique_definitions >= 40);
    let ready = catalog
        .sources
        .iter()
        .find(|s| s.readiness == DefinitionReadiness::Ready)
        .expect("at least one Ready source");
    let def_id = ready.definition_ids.first().expect("non-empty def ids");
    let def = built
        .lab
        .factor_definition(def_id)
        .expect("definition lookup");
    assert!(!def.expression.trim().is_empty());
}

#[test]
fn trial_ledger_exclusive_lock_fdr_dsr_and_oos_firewall_contract() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let store_dir = tmp.path().to_path_buf();

    // 1. Concurrent multi-instance RMW across 4 threads must lose zero factor trials.
    let barrier = Arc::new(Barrier::new(4));
    let mut handles = Vec::new();
    for tid in 0..4usize {
        let dir = store_dir.clone();
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            let ledger = TrialLedger::new(TrialLedgerConfig {
                store_dir: dir,
                mode: TrialLedgerMode::Record,
                asset_class: "cn_equity".into(),
                is_val_max_date: Some("2024-06-30".into()),
            })
            .expect("ledger init");
            b.wait();
            for j in 0..5usize {
                let rec = FactorTrialRecord {
                    dataset_fingerprint: "ds-contract".into(),
                    eval_window: ("2024-01-02".into(), "2024-03-31".into()),
                    label_spec: "fwd_ret_1d".into(),
                    canonical_expr_ast_hash: format!("hash-{tid}-{j}"),
                    factor_name: format!("f_{tid}_{j}"),
                    mean_ic: 0.03 + 0.002 * (j as f64),
                    hac_t: 2.5 + 0.2 * (j as f64),
                    p_value: (0.002 * ((tid * 5 + j + 1) as f64)).min(0.99),
                    recorded_at: "2024-07-01T00:00:00Z".into(),
                };
                ledger
                    .record_factor_trial(rec)
                    .expect("concurrent factor write");
            }
        }));
    }
    for h in handles {
        h.join().expect("worker joined");
    }

    let ledger = TrialLedger::new(TrialLedgerConfig {
        store_dir,
        mode: TrialLedgerMode::Record,
        asset_class: "cn_equity".into(),
        is_val_max_date: Some("2024-06-30".into()),
    })
    .expect("reopen ledger");

    let train_scope = TrialScopeKey {
        asset_class: "cn_equity".into(),
        split_role: TrialSplitRole::Train,
        window_start: "2024-01-02".into(),
        window_end: "2024-03-31".into(),
    };
    let f_summary = ledger
        .query_factor_ledger(&train_scope)
        .expect("query factors");
    assert_eq!(f_summary.m_cum, 20);
    assert!(
        f_summary
            .entries
            .iter()
            .all(|e| e.bh_q.is_finite() && e.by_q.is_finite() && e.bh_q <= e.by_q + 1e-12)
    );

    // 2. OOS firewall rejects Test split queries and Train writes past is_val_max_date.
    let forbidden_test_scope = TrialScopeKey {
        asset_class: "cn_equity".into(),
        split_role: TrialSplitRole::Test,
        window_start: "2024-07-01".into(),
        window_end: "2024-12-31".into(),
    };
    assert!(matches!(
        ledger.query_factor_ledger(&forbidden_test_scope),
        Err(LabError::Lookahead { .. })
    ));

    let future_window_write = FactorTrialRecord {
        dataset_fingerprint: "ds-contract".into(),
        eval_window: ("2024-01-02".into(), "2024-07-15".into()),
        label_spec: "fwd_ret_1d".into(),
        canonical_expr_ast_hash: "future".into(),
        factor_name: "f_future".into(),
        mean_ic: 0.05,
        hac_t: 3.0,
        p_value: 0.001,
        recorded_at: "2024-07-16T00:00:00Z".into(),
    };
    assert!(matches!(
        ledger.record_factor_trial(future_window_write),
        Err(LabError::Lookahead { .. })
    ));

    // 3. Strategy Val DSR + audit-only Test unseal counter.
    let strat_rec = StrategyTrialRecord {
        dataset_fingerprint: "ds-contract".into(),
        eval_window: ("2024-04-01".into(), "2024-06-28".into()),
        pipeline_fingerprint: "pipe-1".into(),
        exec_fingerprint: "exec-1".into(),
        strategy_name: "strat_1".into(),
        sharpe_ann: 1.8,
        skewness: -0.1,
        excess_kurtosis: 0.4,
        n_obs: 60,
        daily_dates: (0..10).map(|i| format!("2024-04-{:02}", i + 1)).collect(),
        daily_returns: vec![
            0.003, -0.001, 0.004, 0.002, -0.002, 0.005, 0.001, 0.003, -0.001, 0.002,
        ],
        recorded_at: "2024-07-01T00:00:00Z".into(),
    };
    ledger
        .record_strategy_trial(strat_rec)
        .expect("record strategy trial");
    let val_scope = TrialScopeKey {
        asset_class: "cn_equity".into(),
        split_role: TrialSplitRole::Val,
        window_start: "2024-04-01".into(),
        window_end: "2024-06-28".into(),
    };
    let s_summary = ledger
        .query_strategy_ledger(&val_scope)
        .expect("query strategies");
    assert_eq!(s_summary.n_strategies, 1);
    assert!(s_summary.entries[0].cumulative_dsr.is_finite());

    ledger
        .record_test_unseal(TestUnsealRecord {
            strategy_fingerprint: "pipe-1".into(),
            eval_window: ("2024-07-01".into(), "2024-12-31".into()),
            pre_registered_gate_meta: "dsr>=0.95".into(),
            recorded_at: "2025-01-01T00:00:00Z".into(),
        })
        .expect("record test unseal");
    let u_summary = ledger
        .query_test_unseals("cn_equity")
        .expect("query unseals");
    assert_eq!(u_summary.n_test_unseals, 1);
}

fn raw_http_exchange(port: u16, payload: &[u8]) -> String {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect factor board");
    stream
        .set_read_timeout(Some(Duration::from_secs(3)))
        .expect("read timeout");
    stream
        .set_write_timeout(Some(Duration::from_secs(3)))
        .expect("write timeout");
    stream.write_all(payload).expect("write request");
    let _ = stream.shutdown(std::net::Shutdown::Write);
    let mut buf = Vec::new();
    let _ = stream.read_to_end(&mut buf);
    String::from_utf8_lossy(&buf).into_owned()
}

#[test]
fn factor_board_http_security_and_clean_shutdown_contract() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let cfg = DeclarativeWarehouseConfig {
        store_dir: tmp.path().join("wh"),
        asset_class: "cn_equity".into(),
        ..DeclarativeWarehouseConfig::default()
    };
    let wh = DeclarativeFactorWarehouse::new(cfg).expect("new warehouse");
    let cand: DeclarativeCandidateInput = serde_json::from_value(serde_json::json!({
        "name": "rev5",
        "expression": "neg(ts_delta(close, 5))",
        "universe": null,
        "direction": "long",
        "role": "alpha",
        "pillar": "reversion",
        "hypothesis": "Synthetic contract factor",
        "tags": ["synthetic"],
        "market": "CN",
        "supersedes": null,
        "revision_reason": null,
        "truncation_max_diff": null,
        "paper_vs_live_gap": null,
        "max_peer_corr": null,
    }))
    .expect("valid DeclarativeCandidateInput");
    wh.reserve(&cand).expect("reserve factor");

    let server = FactorBoardServer::start(FactorBoardConfig {
        store_dir: tmp.path().join("wh"),
        host: "127.0.0.1".into(),
        port: 0,
        default_asset_class: Some("cn_equity".into()),
    })
    .expect("start factor board");
    let port = server.port();

    // 1. Allowed Host -> 200 OK JSON.
    let ok = raw_http_exchange(
        port,
        format!("GET /api/assets HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n")
            .as_bytes(),
    );
    assert!(ok.starts_with("HTTP/1.1 200 OK"), "unexpected ok: {ok}");
    assert!(ok.contains("cn_equity"));

    // 2. DNS-rebinding Host -> 403 Forbidden.
    let rebind = raw_http_exchange(
        port,
        b"GET /api/assets HTTP/1.1\r\nHost: evil.example:80\r\nConnection: close\r\n\r\n",
    );
    assert!(
        rebind.starts_with("HTTP/1.1 403 Forbidden"),
        "expected 403 on DNS-rebinding Host, got: {rebind}"
    );

    // 3. Missing Host in HTTP/1.1 -> 400 Bad Request.
    let no_host = raw_http_exchange(port, b"GET /api/assets HTTP/1.1\r\n\r\n");
    assert!(
        no_host.starts_with("HTTP/1.1 400 Bad Request"),
        "expected 400 on missing Host, got: {no_host}"
    );

    // 4. Premature EOF before CRLFCRLF -> 400 Bad Request.
    let eof = raw_http_exchange(port, b"GET /api/assets HTTP/1.1\r\nHost: 127.0.0.1");
    assert!(
        eof.starts_with("HTTP/1.1 400 Bad Request"),
        "expected 400 on premature EOF, got: {eof}"
    );

    // 5. Write verb POST -> 405 Method Not Allowed.
    let post = raw_http_exchange(
        port,
        format!("POST /api/assets HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n").as_bytes(),
    );
    assert!(
        post.starts_with("HTTP/1.1 405 Method Not Allowed"),
        "expected 405 on POST, got: {post}"
    );

    server.stop();
    assert!(!server.is_running());
}

fn encode_f64_npy_2d(rows: usize, cols: usize, data: &[f64]) -> Vec<u8> {
    assert_eq!(data.len(), rows * cols);
    let mut header =
        format!("{{'descr': '<f8', 'fortran_order': False, 'shape': ({rows}, {cols}), }}");
    let preamble = 10usize;
    let pad = (64 - ((preamble + header.len() + 1) % 64)) % 64;
    for _ in 0..pad {
        header.push(' ');
    }
    header.push('\n');
    let mut out = Vec::with_capacity(preamble + header.len() + data.len() * 8);
    out.extend_from_slice(b"\x93NUMPY");
    out.push(1);
    out.push(0);
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[test]
fn ml_bundle_roundtrip_0o600_and_symlink_rejection_contract() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let bundle_dir = tmp.path().join("bundle");
    let key_path = tmp.path().join("private_key.json");

    let t_len = 4usize;
    let n_assets = 3usize;
    let n_feats = 2usize;
    let features: Vec<f64> = (0..(t_len * n_assets * n_feats))
        .map(|i| 1.0 + (i as f64) * 0.25)
        .collect();
    let labels: Vec<f64> = (0..(t_len * n_assets))
        .map(|i| 0.01 * ((i as f64) - 5.0))
        .collect();
    let dates: Vec<String> = (0..t_len).map(|i| format!("2024-01-0{}", i + 2)).collect();
    let codes: Vec<String> = vec!["SYN000.SZ".into(), "SYN001.SZ".into(), "SYN002.SZ".into()];
    let feat_names: Vec<String> = vec!["f_alpha".into(), "f_beta".into()];

    // 1. Key path inside bundle_dir must be rejected fail-closed.
    let bad_key = bundle_dir.join("private_key.json");
    assert!(
        export_desensitized_bundle(&DesensitizedExportRequest {
            features: &features,
            labels: Some(&labels),
            mask: None,
            dates: &dates,
            codes: &codes,
            feature_names: &feat_names,
            cutoff: "2024-01-05",
            purge_gap: 1,
            transform: BundleTransform::CsRank,
            seed: 42,
            bundle_dir: &bundle_dir,
            key_path: &bad_key,
        })
        .is_err()
    );

    // 2. Valid export + verify + prediction import round-trip.
    let exported = export_desensitized_bundle(&DesensitizedExportRequest {
        features: &features,
        labels: Some(&labels),
        mask: None,
        dates: &dates,
        codes: &codes,
        feature_names: &feat_names,
        cutoff: "2024-01-05",
        purge_gap: 1,
        transform: BundleTransform::CsRank,
        seed: 42,
        bundle_dir: &bundle_dir,
        key_path: &key_path,
    })
    .expect("export succeeds");

    let (verified_id, _) = verify_desensitized_bundle_dir(&bundle_dir, Some(&exported.bundle_id))
        .expect("verify succeeds");
    assert_eq!(verified_id, exported.bundle_id);

    // Zero-PII check: manifest must not leak tickers, dates, or feature names.
    let manifest_text = std::fs::read_to_string(bundle_dir.join("manifest.json")).unwrap();
    for forbidden in ["SYN000.SZ", "2024-01-02", "f_alpha", "f_beta"] {
        assert!(!manifest_text.contains(forbidden));
    }

    let preds: Vec<f64> = (0..(t_len * n_assets)).map(|i| (i as f64) * 0.1).collect();
    let npy_bytes = encode_f64_npy_2d(t_len, n_assets, &preds);
    let imported =
        import_desensitized_predictions_npy_bytes(&npy_bytes, &exported.bundle_id, &key_path)
            .expect("import succeeds");
    assert_eq!(imported.codes, codes);
    assert_eq!(imported.dates, dates);
    assert_eq!(imported.values.len(), t_len * n_assets);

    // 3. Unix 0o600 permission check and symlink rejection.
    #[cfg(unix)]
    {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let mode = std::fs::metadata(&key_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "private_key.json must have 0o600 permissions");

        let link_dir = tmp.path().join("bundle_symlink");
        symlink(&bundle_dir, &link_dir).expect("create symlink");
        assert!(
            verify_desensitized_bundle_dir(&link_dir, None).is_err(),
            "symlinked bundle_dir must be rejected fail-closed"
        );

        let link_key = tmp.path().join("key_symlink.json");
        symlink(&key_path, &link_key).expect("create key symlink");
        assert!(
            import_desensitized_predictions_npy_bytes(&npy_bytes, &exported.bundle_id, &link_key)
                .is_err(),
            "symlinked private_key.json must be rejected fail-closed"
        );
    }
}

#[test]
fn pipeline_spec_fingerprint_and_runner_contract() {
    let spec_a = PipelineSpec {
        name: Some("contract_pipeline".into()),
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
        external_factor_hashes: BTreeMap::from([
            ("ext_b".into(), "bbb".into()),
            ("ext_a".into(), "aaa".into()),
        ]),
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
    let mut spec_b = spec_a.clone();
    spec_b.external_factor_hashes = BTreeMap::from([
        ("ext_a".into(), "aaa".into()),
        ("ext_b".into(), "bbb".into()),
    ]);
    assert_eq!(spec_a.fingerprint(), spec_b.fingerprint());
    assert_eq!(spec_a.fingerprint().len(), 16);
    assert!(spec_a.fingerprint().bytes().all(|b| b.is_ascii_hexdigit()));

    let dates = synthetic_business_dates(NaiveDate::from_ymd_opt(2024, 1, 2).unwrap(), 45);
    let (table, env_opts) = synthetic_ohlcv_table(&dates, 8);
    let mut built = AlfarsLab::from_data_table(
        table,
        DirectLabOptions {
            env_opts,
            data_range: None,
        },
    )
    .expect("from_data_table");
    let first = *dates.first().unwrap();
    let last = *dates.last().unwrap();
    built
        .lab
        .set_cutoff(cutoff_date_to_timestamp(last))
        .expect("set_cutoff");
    built
        .lab
        .set_data_range(naive_window_to_date_range((first, last), "data_range").expect("range"))
        .expect("set_data_range");

    let opt_spec = ResearchOptSpec {
        mode: PortfolioMode::LongOnly,
        solver: ResearchOptSolver::Kkt,
        covariance: ResearchCovModel::None,
        rebalance_every: 1,
        max_weight: 0.35,
        target_sum: Some(1.0),
        ..ResearchOptSpec::default()
    };
    let outcome = PipelineRunner::run(
        &mut built.lab,
        &spec_a,
        &PipelineRunOptions {
            fit_window: Some((dates[5], dates[24])),
            inference_window: Some((dates[25], dates[44])),
            optimizer: Some(PipelineBookConfig::new(opt_spec)),
            max_threads: Some(2),
            run_backtest: true,
            ..PipelineRunOptions::default()
        },
    )
    .expect("PipelineRunner::run succeeds");
    assert_eq!(outcome.factors.len(), 2);
    assert_eq!(outcome.models.len(), 1);
    assert_eq!(outcome.signal_record.lag_sessions(), 1);
    let bt = outcome.backtest.as_ref().expect("backtest report");
    assert!(bt.summary.total_return.is_finite());
}

#[test]
fn in_memory_sidecar_attach_and_zero_disk_truncation_clone_contract() {
    let dates = synthetic_business_dates(NaiveDate::from_ymd_opt(2024, 1, 2).unwrap(), 15);
    let (mut table, mut env_opts) = synthetic_ohlcv_table(&dates, 4);
    env_opts.cutoff = Some(*dates.last().unwrap());

    // Add a late-IPO symbol appearing strictly after t_star = dates[9] to verify zero future-symbol leakage.
    let t_star = dates[9];
    let late_dates: Vec<String> = dates[11..]
        .iter()
        .map(|d| d.format("%Y%m%d").to_string())
        .collect();
    let late_rows = late_dates.len();
    let late_tbl = DataTable::try_new(vec![
        (
            "trade_date".into(),
            ColumnData::Str(StringArray::from(
                late_dates.iter().map(String::as_str).collect::<Vec<_>>(),
            )),
        ),
        (
            "ts_code".into(),
            ColumnData::Str(StringArray::from(vec!["LATE99.SZ"; late_rows])),
        ),
        (
            "open".into(),
            ColumnData::f64_non_null(vec![20.0; late_rows]),
        ),
        (
            "high".into(),
            ColumnData::f64_non_null(vec![20.5; late_rows]),
        ),
        (
            "low".into(),
            ColumnData::f64_non_null(vec![19.5; late_rows]),
        ),
        (
            "close".into(),
            ColumnData::f64_non_null(vec![20.2; late_rows]),
        ),
        (
            "vwap".into(),
            ColumnData::f64_non_null(vec![20.1; late_rows]),
        ),
        (
            "volume".into(),
            ColumnData::f64_non_null(vec![50_000.0; late_rows]),
        ),
        (
            "amount".into(),
            ColumnData::f64_non_null(vec![1_005_000.0; late_rows]),
        ),
    ])
    .expect("late IPO DataTable");
    table = DataTable::concat_tables(vec![table, late_tbl]).expect("concat base + late IPO");

    let mut built = AlfarsLab::from_data_table(
        table,
        DirectLabOptions {
            env_opts,
            data_range: None,
        },
    )
    .expect("from_data_table");
    assert!(built.lab.in_memory_state().is_some());
    assert_eq!(built.lab.in_memory_state().unwrap().table_generation, 0);

    // Attach a sidecar column in-memory and confirm table_generation increments and field is evaluable.
    let n_side = dates.len() * 4;
    let mut s_dates = Vec::with_capacity(n_side);
    let mut s_syms = Vec::with_capacity(n_side);
    let mut s_sig = Vec::with_capacity(n_side);
    for si in 0..4usize {
        let sym = format!("SYN{si:04}.SZ");
        for (di, d) in dates.iter().enumerate() {
            s_dates.push(d.format("%Y%m%d").to_string());
            s_syms.push(sym.clone());
            s_sig.push((si + 1) as f64 * 10.0 + (di as f64));
        }
    }
    let side_table = DataTable::try_new(vec![
        (
            "trade_date".into(),
            ColumnData::Str(StringArray::from(
                s_dates.iter().map(String::as_str).collect::<Vec<_>>(),
            )),
        ),
        (
            "ts_code".into(),
            ColumnData::Str(StringArray::from(
                s_syms.iter().map(String::as_str).collect::<Vec<_>>(),
            )),
        ),
        ("raw_alpha".into(), ColumnData::f64_non_null(s_sig)),
    ])
    .expect("sidecar DataTable");
    let aliases = BTreeMap::from([("raw_alpha".to_string(), "attached_alpha".to_string())]);
    let attached = built
        .lab
        .attach_sidecar_table(
            &side_table,
            &["ts_code".to_string(), "trade_date".to_string()],
            Some(&["raw_alpha".to_string()]),
            Some(&aliases),
        )
        .expect("attach_sidecar_table succeeds");
    assert_eq!(attached, vec!["attached_alpha".to_string()]);
    assert_eq!(built.lab.in_memory_state().unwrap().table_generation, 1);

    // Evaluate an expression referencing the newly attached sidecar column.
    let cand = FactorMatrixCandidate {
        key: "side".into(),
        aliases: Vec::new(),
        name: "side".into(),
        expression: "cs_rank(attached_alpha)".into(),
        direction: "long".into(),
        class: None,
        factor_id: None,
    };
    let opts = ChunkedFactorEvalOptions {
        universe: None,
        mask: None,
        market: "CN",
        frequency: Frequency::D1,
        max_bytes: 256 << 20,
        max_threads: Some(2),
        cache_dir: None,
        batch_size: Some(4),
        strict: true,
    };
    let mut side_records = Vec::new();
    let eval_out = built
        .lab
        .eval_factors_chunked(&[cand], &opts, &mut |k, rec, syms| {
            let b = rec.estimated_heap_bytes();
            side_records.push((k, rec, syms));
            Ok(b)
        })
        .expect("attached sidecar column evaluates cleanly");
    assert_eq!(eval_out.succeeded, 1);
    assert!(
        side_records[0]
            .2
            .as_ref()
            .unwrap()
            .contains(&"LATE99.SZ".to_string())
    );

    // Physically clone truncated at t_star in-memory: LATE99.SZ must vanish and full_calendar_days preserved.
    let full_cal_len = built
        .lab
        .full_trading_calendar_days()
        .expect("full cal")
        .len();
    let (trunc_lab, eff_range) = built
        .lab
        .clone_truncated_in_memory(t_star)
        .expect("clone_truncated_in_memory succeeds");
    assert_eq!(eff_range, Some((dates[0], t_star)));
    let trunc_syms = trunc_lab
        .data_env()
        .expect("trunc data_env")
        .env
        .symbols_ordered();
    assert!(
        !trunc_syms.contains(&"LATE99.SZ".to_string()),
        "future IPO symbol must never leak into truncated lab"
    );
    assert_eq!(trunc_syms.len(), 4);
    assert_eq!(
        trunc_lab
            .full_trading_calendar_days()
            .expect("retained full cal")
            .len(),
        full_cal_len
    );

    // Truncating before the earliest data date fails closed.
    let before_start = NaiveDate::from_ymd_opt(2020, 1, 1).unwrap();
    assert!(built.lab.clone_truncated_in_memory(before_start).is_err());
}

#[test]
fn eval_factors_chunked_budget_and_fault_isolation_contract() {
    let dates = synthetic_business_dates(NaiveDate::from_ymd_opt(2024, 1, 2).unwrap(), 20);
    let (table, mut env_opts) = synthetic_ohlcv_table(&dates, 6);
    env_opts.cutoff = Some(*dates.last().unwrap());
    let mut built = AlfarsLab::from_data_table(
        table,
        DirectLabOptions {
            env_opts,
            data_range: Some((dates[0], *dates.last().unwrap())),
        },
    )
    .expect("from_data_table");

    let mk = |key: &str, expr: &str| FactorMatrixCandidate {
        key: key.into(),
        aliases: Vec::new(),
        name: key.into(),
        expression: expr.into(),
        direction: "long".into(),
        class: None,
        factor_id: None,
    };
    let candidates = vec![
        mk("f1", "cs_rank(close)"),
        mk("f2", "neg(ts_delta(close, 3))"),
        mk("f3", "div(sub(high, low), close)"),
        mk("bad_syntax", "nonexistent_op_xyz(close)"),
    ];
    let chunks = built
        .lab
        .plan_budgeted_factor_chunks(&candidates, 256 << 20, Some(2));
    assert_eq!(chunks.len(), 2);

    let non_strict_opts = ChunkedFactorEvalOptions {
        universe: None,
        mask: None,
        market: "CN",
        frequency: Frequency::D1,
        max_bytes: 256 << 20,
        max_threads: Some(2),
        cache_dir: None,
        batch_size: Some(2),
        strict: false,
    };
    let mut produced_keys = Vec::new();
    let out = built
        .lab
        .eval_factors_chunked(&candidates, &non_strict_opts, &mut |key, rec, syms| {
            assert_eq!(syms.as_ref().map(Vec::len), Some(6));
            let b = rec.estimated_heap_bytes();
            assert!(b > 0);
            produced_keys.push(key);
            Ok(b)
        })
        .expect("non-strict eval_factors_chunked isolates bad candidate");
    assert_eq!(out.n_batches, 2);
    assert_eq!(out.succeeded, 3);
    assert_eq!(out.failures.len(), 1);
    assert_eq!(out.failures[0].0, "bad_syntax");
    assert_eq!(produced_keys.len(), 3);

    // Strict mode fails closed on the bad candidate.
    let strict_opts = ChunkedFactorEvalOptions {
        strict: true,
        ..non_strict_opts
    };
    let strict_err = built
        .lab
        .eval_factors_chunked(&candidates, &strict_opts, &mut |_, _, _| Ok(0))
        .expect_err("strict=true must fail closed");
    assert!(strict_err.to_string().contains("bad_syntax"));

    // Label-only operators are rejected up front even in non-strict mode.
    let label_cand = vec![mk("leaky", "fwd_ret(close, 1)")];
    assert!(
        built
            .lab
            .eval_factors_chunked(&label_cand, &non_strict_opts, &mut |_, _, _| Ok(0))
            .is_err()
    );
}

#[test]
fn session_export_desensitized_bundle_contract() {
    let dates = synthetic_business_dates(NaiveDate::from_ymd_opt(2024, 1, 2).unwrap(), 20);
    let (table, mut env_opts) = synthetic_ohlcv_table(&dates, 6);
    env_opts.cutoff = Some(*dates.last().unwrap());
    let mut built = AlfarsLab::from_data_table(
        table,
        DirectLabOptions {
            env_opts,
            data_range: Some((dates[0], *dates.last().unwrap())),
        },
    )
    .expect("from_data_table");

    let cands = vec![
        FactorMatrixCandidate {
            key: "f1".into(),
            aliases: Vec::new(),
            name: "f1".into(),
            expression: "cs_rank(close)".into(),
            direction: "long".into(),
            class: None,
            factor_id: None,
        },
        FactorMatrixCandidate {
            key: "f2".into(),
            aliases: Vec::new(),
            name: "f2".into(),
            expression: "div(sub(high, low), close)".into(),
            direction: "long".into(),
            class: None,
            factor_id: None,
        },
    ];
    let eval_opts = ChunkedFactorEvalOptions {
        universe: None,
        mask: None,
        market: "CN",
        frequency: Frequency::D1,
        max_bytes: 256 << 20,
        max_threads: Some(2),
        cache_dir: None,
        batch_size: Some(4),
        strict: true,
    };
    let mut records = Vec::new();
    built
        .lab
        .eval_factors_chunked(&cands, &eval_opts, &mut |_, rec, _| {
            let b = rec.estimated_heap_bytes();
            records.push(rec);
            Ok(b)
        })
        .expect("factor eval");
    let refs: Vec<&_> = records.iter().collect();
    let names = vec!["f1".to_string(), "f2".to_string()];

    let tmp = tempfile::tempdir().expect("tempdir");
    let bundle_dir = tmp.path().join("session_bundle");
    let key_path = tmp.path().join("session_key.json");

    // Explicit purge_gap < label_horizon + 1 fails closed with LabError::Lookahead.
    let bad_purge_req = LabDesensitizedBundleRequest {
        factors: &refs,
        feature_names: &names,
        mask_expr: None,
        mask_factor: None,
        label_expr: Some("fwd_ret(close, 2)"),
        purge_gap: Some(2),
        transform: BundleTransform::CsRankGauss,
        seed: 7,
        bundle_dir: &bundle_dir,
        key_path: &key_path,
    };
    assert!(matches!(
        built.lab.export_desensitized_bundle(&bad_purge_req),
        Err(LabError::Lookahead { .. })
    ));

    // Omitting purge_gap derives required_purge_sessions + 1 = 3 and verifies cleanly.
    let ok_req = LabDesensitizedBundleRequest {
        purge_gap: None,
        ..bad_purge_req
    };
    let exported = built
        .lab
        .export_desensitized_bundle(&ok_req)
        .expect("session export_desensitized_bundle succeeds");
    assert_eq!(exported.n_dates, dates.len());
    assert_eq!(exported.n_assets, 6);
    assert_eq!(exported.n_features, 2);
    assert_eq!(exported.purge_gap, 3);
    verify_desensitized_bundle_dir(&bundle_dir, Some(&exported.bundle_id))
        .expect("exported session bundle verifies");

    // Setting cutoff earlier than factor's max date fails closed with LabError::Lookahead.
    built
        .lab
        .set_cutoff(cutoff_date_to_timestamp(dates[10]))
        .expect("move cutoff earlier");
    let bundle_dir_2 = tmp.path().join("session_bundle_2");
    let key_path_2 = tmp.path().join("session_key_2.json");
    let lookahead_req = LabDesensitizedBundleRequest {
        bundle_dir: &bundle_dir_2,
        key_path: &key_path_2,
        ..ok_req
    };
    assert!(matches!(
        built.lab.export_desensitized_bundle(&lookahead_req),
        Err(LabError::Lookahead { .. })
    ));
}

#[test]
fn resolve_contract_multipliers_for_request_contract() {
    let dates = synthetic_business_dates(NaiveDate::from_ymd_opt(2024, 1, 2).unwrap(), 10);
    let (base_table, mut env_opts) = synthetic_ohlcv_table(&dates, 3);
    env_opts.cutoff = Some(*dates.last().unwrap());

    // Add a synthetic numeric multiplier column via attach_sidecar_table.
    let mut built = AlfarsLab::from_data_table(
        base_table,
        DirectLabOptions {
            env_opts,
            data_range: Some((dates[0], *dates.last().unwrap())),
        },
    )
    .expect("from_data_table");
    let mut s_dates = Vec::new();
    let mut s_syms = Vec::new();
    let mut s_mult = Vec::new();
    for (si, mult) in [5.0_f64, 10.0, 20.0].into_iter().enumerate() {
        let sym = format!("SYN{si:04}.SZ");
        for d in &dates {
            s_dates.push(d.format("%Y%m%d").to_string());
            s_syms.push(sym.clone());
            s_mult.push(mult);
        }
    }
    let side = DataTable::try_new(vec![
        (
            "trade_date".into(),
            ColumnData::Str(StringArray::from(
                s_dates.iter().map(String::as_str).collect::<Vec<_>>(),
            )),
        ),
        (
            "ts_code".into(),
            ColumnData::Str(StringArray::from(
                s_syms.iter().map(String::as_str).collect::<Vec<_>>(),
            )),
        ),
        ("mult_field".into(), ColumnData::f64_non_null(s_mult)),
    ])
    .expect("multiplier sidecar");
    built
        .lab
        .attach_sidecar_table(
            &side,
            &["ts_code".to_string(), "trade_date".to_string()],
            None,
            None,
        )
        .expect("attach multiplier field");

    let syms = vec![
        "SYN0000.SZ".to_string(),
        "SYN0001.SZ".to_string(),
        "SYN0002.SZ".to_string(),
    ];
    let tds: Vec<TradingDate> = dates
        .iter()
        .map(|d| TradingDate::from(Date::try_from(*d).expect("date")))
        .collect();
    let cutoff = cutoff_date_to_timestamp(*dates.last().unwrap());

    assert_eq!(
        built
            .lab
            .resolve_contract_multipliers_for_request(
                &None,
                &tds,
                &syms,
                cutoff,
                128 << 20,
                Some(2)
            )
            .expect("None spec"),
        None
    );
    assert_eq!(
        built
            .lab
            .resolve_contract_multipliers_for_request(
                &Some(ContractMultiplierSpec::Scalar(5.0)),
                &tds,
                &syms,
                cutoff,
                128 << 20,
                Some(2),
            )
            .expect("Scalar spec"),
        Some(vec![5.0, 5.0, 5.0])
    );
    let map_spec = Some(ContractMultiplierSpec::Map(BTreeMap::from([
        ("SYN0000.SZ".to_string(), 2.0),
        ("SYN0001.SZ".to_string(), 4.0),
        ("SYN0002.SZ".to_string(), 8.0),
    ])));
    assert_eq!(
        built
            .lab
            .resolve_contract_multipliers_for_request(
                &map_spec,
                &tds,
                &syms,
                cutoff,
                128 << 20,
                Some(2),
            )
            .expect("Map spec"),
        Some(vec![2.0, 4.0, 8.0])
    );
    assert_eq!(
        built
            .lab
            .resolve_contract_multipliers_for_request(
                &Some(ContractMultiplierSpec::Field("mult_field".into())),
                &tds,
                &syms,
                cutoff,
                128 << 20,
                Some(2),
            )
            .expect("Field spec resolves unadjusted panel values"),
        Some(vec![5.0, 10.0, 20.0])
    );
    assert!(
        built
            .lab
            .resolve_contract_multipliers_for_request(
                &Some(ContractMultiplierSpec::Scalar(0.0)),
                &tds,
                &syms,
                cutoff,
                128 << 20,
                Some(2),
            )
            .is_err()
    );
}

#[test]
fn pipeline_batch_parity_and_truncation_for_lab_contract() {
    let dates = synthetic_business_dates(NaiveDate::from_ymd_opt(2024, 1, 2).unwrap(), 45);
    let (table, env_opts) = synthetic_ohlcv_table(&dates, 6);
    let mut built = AlfarsLab::from_data_table(
        table,
        DirectLabOptions {
            env_opts,
            data_range: None,
        },
    )
    .expect("from_data_table");
    let first = *dates.first().unwrap();
    let last = *dates.last().unwrap();
    built
        .lab
        .set_cutoff(cutoff_date_to_timestamp(last))
        .expect("set_cutoff");
    built
        .lab
        .set_data_range(naive_window_to_date_range((first, last), "data_range").expect("range"))
        .expect("set_data_range");
    built
        .lab
        .define_field_universe("U_open", "gt(close, 1.0)")
        .expect("define_field_universe");

    let tmp_ledger = tempfile::tempdir().expect("ledger tempdir");
    built
        .lab
        .set_trial_ledger(TrialLedgerConfig {
            store_dir: tmp_ledger.path().to_path_buf(),
            mode: TrialLedgerMode::Record,
            asset_class: "cn_equity".into(),
            is_val_max_date: Some(last.format("%Y-%m-%d").to_string()),
        })
        .expect("set_trial_ledger");

    let exec_spec = ExecutionSpec {
        tier: "t2".into(),
        sizing: Some("nav".into()),
        execution: "open".into(),
        booksize: 1_000_000.0,
        fee: Some(0.0005),
        slippage: Some(0.0),
        tradable: false,
        ..ExecutionSpec::default()
    };
    let spec_a = PipelineSpec {
        name: Some("pipe_a".into()),
        mask: Some("U_open".into()),
        universes: Vec::new(),
        factors: vec![("rev5".into(), "neg(ts_delta(close, 5))".into())],
        external_factor_hashes: BTreeMap::new(),
        learned_features: None,
        models: None,
        blend: None,
        optimizer_json: None,
        direct_weights_guardrail: None,
        execution: Some(exec_spec.clone()),
    };
    let spec_b = PipelineSpec {
        name: Some("pipe_b".into()),
        mask: Some("U_open".into()),
        universes: Vec::new(),
        factors: vec![
            ("rev5".into(), "neg(ts_delta(close, 5))".into()),
            ("hl".into(), "div(sub(high, low), close)".into()),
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
        execution: Some(exec_spec),
    };

    // 1. Multi-pipeline shared-factor deduplication + TrialLedger accounting.
    let batch = PipelineRunner::run_pipelines_batch(
        &mut built.lab,
        &[
            PipelineBatchEntry {
                name: "pipe_a".into(),
                spec: &spec_a,
                optimizer: None,
                external_factors: BTreeMap::new(),
                fingerprint_override: None,
            },
            PipelineBatchEntry {
                name: "pipe_b".into(),
                spec: &spec_b,
                optimizer: None,
                external_factors: BTreeMap::new(),
                fingerprint_override: None,
            },
        ],
        &PipelineBatchOptions {
            fit_window: Some((dates[5], dates[24])),
            inference_window: Some((dates[25], dates[44])),
            default_mask: None,
            max_threads: Some(2),
            run_backtest: true,
            record_trial_ledger: true,
        },
    )
    .expect("run_pipelines_batch succeeds");
    assert_eq!(batch.runs.len(), 2);
    assert!(batch.n_eff.is_some());
    assert!(batch.dsr_cum.contains_key("pipe_a"));
    assert!(batch.dsr_cum.contains_key("pipe_b"));

    // 2. Matrix-vs-Pseudo-Prod parity audit directly on AlfarsLab.
    let opt_spec = ResearchOptSpec {
        mode: PortfolioMode::LongOnly,
        solver: ResearchOptSolver::Kkt,
        covariance: ResearchCovModel::None,
        rebalance_every: 1,
        max_weight: 0.35,
        target_sum: Some(1.0),
        ..ResearchOptSpec::default()
    };
    let parity_out = PipelineRunner::audit_parity_for_lab(
        &mut built.lab,
        &spec_b,
        &ParityAuditOptions {
            fit_window: Some((dates[5], dates[24])),
            window: Some((dates[25], dates[44])),
            initial_cash: 1_000_000.0,
            lot_rounding: Some(LotRoundingPolicy::Floor),
            sell_before_buy: true,
            optimizer: Some(PipelineBookConfig::new(opt_spec.clone())),
            max_threads: Some(2),
            ..ParityAuditOptions::default()
        },
    )
    .expect("audit_parity_for_lab succeeds");
    assert!(
        parity_out.parity.passed,
        "matrix-vs-pseudo-prod parity failed: {:?}",
        parity_out.parity
    );
    assert!(parity_out.parity.n_days > 0);
    assert!(parity_out.parity.signal_max_abs_diff <= 1e-6);

    // 3. Direct in-memory physical future-truncation audit on AlfarsLab (tol = 0.0).
    let trunc_out = PipelineRunner::audit_truncation_for_lab(
        &mut built.lab,
        &spec_b,
        &[dates[30], dates[38]],
        0.0,
        &TruncationTableAuditOptions {
            fit_window: Some((dates[5], dates[24])),
            inference_window: Some((dates[25], dates[44])),
            optimizer: Some(PipelineBookConfig::new(opt_spec)),
            extra_universes: vec!["U_open".into()],
            max_threads: Some(2),
            ..TruncationTableAuditOptions::default()
        },
    )
    .expect("audit_truncation_for_lab succeeds");
    assert!(
        trunc_out.report.passed,
        "audit_truncation_for_lab failed: {:?}",
        trunc_out.first_violation
    );
    assert_eq!(trunc_out.report.per_date.len(), 2);
    assert!(
        trunc_out
            .report
            .per_date
            .iter()
            .all(|r| r.passed && r.universe_mismatch_cells == 0)
    );
}
