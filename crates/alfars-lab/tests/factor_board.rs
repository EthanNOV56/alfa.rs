//! Integration tests for AF-113: Built-in read-only interactive Factor Board HTTP/1.1 server
//! with Train-only OOS firewall, anti-leaderboard ordering, live reload, and path-traversal defense.
//!
//! All panels in this file are explicitly labeled synthetic mathematical fixtures.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

use arrow::array::StringArray;
use chrono::{Datelike, Duration as ChronoDuration, NaiveDate};
use serde_json::Value;
use tempfile::TempDir;

use alfars_data::panel::dataspec::{ColumnData, DataTable, InMemoryEnvOptions};
use alfars_lab::AlfarsLab;
use alfars_lab::data::DirectLabOptions;
use alfars_lab::governance::declarative_warehouse::{
    DeclarativeBatchOptions, DeclarativeCandidateInput, DeclarativeWarehouseConfig,
    run_declarative_test_batch,
};
use alfars_lab::governance::factor_board::{FactorBoardConfig, FactorBoardServer};

fn business_dates(start: NaiveDate, count: usize) -> Vec<NaiveDate> {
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
    let mut rng = Lcg(0xAF11_3001);

    let mut sig_val = vec![0.0_f64; n_days * n_syms];
    let mut sig_carry = vec![0.0_f64; n_days * n_syms];
    let mut noise = vec![0.0_f64; n_days * n_syms];
    let mut regime = vec![0.0_f64; n_days * n_syms];
    let mut liq = vec![0.0_f64; n_days * n_syms];
    let mut prices = vec![100.0_f64; n_days * n_syms];

    for t in 0..n_days {
        for i in 0..n_syms {
            let v = rng.next_f64();
            let c = rng.next_f64();
            let n = rng.next_f64();
            sig_val[t * n_syms + i] = v;
            sig_carry[t * n_syms + i] = c;
            noise[t * n_syms + i] = n;
            regime[t * n_syms + i] = v.abs() + 0.30;
            liq[t * n_syms + i] = c.abs() + 0.50;
            if t >= 2 {
                // Strictly causal 1-session lag: stronger weight on `sig_val` ("value" pillar)
                // than `sig_carry` ("carry" pillar) so pillar-grouped alphabetical ordering
                // ("carry" before "value") diverges from IC-descending leaderboard ordering.
                let v_lag2 = sig_val[(t - 2) * n_syms + i];
                let c_lag2 = sig_carry[(t - 2) * n_syms + i];
                let ret = 0.016 * v_lag2 + 0.011 * c_lag2 + 0.003 * rng.next_f64();
                prices[t * n_syms + i] = prices[(t - 1) * n_syms + i] * ret.exp();
            } else if t == 1 {
                let ret = 0.003 * rng.next_f64();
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
    let mut v_col = Vec::with_capacity(total);
    let mut c_col = Vec::with_capacity(total);
    let mut n_col = Vec::with_capacity(total);
    let mut r_col = Vec::with_capacity(total);
    let mut l_col = Vec::with_capacity(total);

    for (t, &d) in dates.iter().enumerate() {
        let d_str = d.format("%Y-%m-%d").to_string();
        for (i, sym) in syms.iter().enumerate() {
            let px = prices[t * n_syms + i];
            td.push(d_str.clone());
            ts.push(sym.as_str());
            open.push(px);
            high.push(px * 1.01);
            low.push(px * 0.99);
            close.push(px);
            vwap.push(px);
            volume.push(100_000.0);
            amount.push(100_000.0 * px);
            v_col.push(sig_val[t * n_syms + i]);
            c_col.push(sig_carry[t * n_syms + i]);
            n_col.push(noise[t * n_syms + i]);
            r_col.push(regime[t * n_syms + i]);
            l_col.push(liq[t * n_syms + i]);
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
        ("sig_val".into(), ColumnData::f64_non_null(v_col)),
        ("sig_carry".into(), ColumnData::f64_non_null(c_col)),
        ("noise_alpha".into(), ColumnData::f64_non_null(n_col)),
        ("regime_ctx".into(), ColumnData::f64_non_null(r_col)),
        ("liq_ctx".into(), ColumnData::f64_non_null(l_col)),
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
            scope: "syn_board_test".into(),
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
    role: &str,
    pillar: Option<&str>,
    hypothesis: Option<&str>,
    tags: &[&str],
    market: &str,
) -> DeclarativeCandidateInput {
    serde_json::from_value(serde_json::json!({
        "name": name,
        "expression": expression,
        "universe": null,
        "direction": "long",
        "role": role,
        "pillar": pillar,
        "hypothesis": hypothesis,
        "tags": tags,
        "market": market,
        "supersedes": null,
        "revision_reason": null,
        "truncation_max_diff": null,
        "paper_vs_live_gap": null,
        "max_peer_corr": null,
    }))
    .expect("valid DeclarativeCandidateInput fixture")
}

struct RawHttpResponse {
    status: u16,
    headers: BTreeMap<String, String>,
    body: String,
}

fn send_http(host: &str, port: u16, method: &str, target: &str) -> RawHttpResponse {
    let mut stream = TcpStream::connect((host, port)).expect("connect to FactorBoardServer");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let req =
        format!("{method} {target} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).unwrap();
    stream.flush().unwrap();

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).unwrap();
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP response must contain header separator");
    let head_str = std::str::from_utf8(&raw[..split]).unwrap();
    let body = String::from_utf8(raw[split + 4..].to_vec()).unwrap();

    let mut lines = head_str.split("\r\n");
    let status_line = lines.next().unwrap();
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();

    let mut headers = BTreeMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    RawHttpResponse {
        status,
        headers,
        body,
    }
}

#[test]
fn af113_factor_board_end_to_end_readonly_firewall_live_reload_and_security() {
    let dir = TempDir::new().unwrap();
    let store_dir = dir.path().join("warehouse_store");
    std::fs::create_dir_all(&store_dir).unwrap();

    // 1. Populate primary asset class ("syn") with admitted alphas across two pillars,
    //    a synonym alias, a context feature, and a rejected graveyard alpha.
    let (mut lab, dates) = build_fixture_lab(84, 16, 83);
    let win_start = dates[4].format("%Y-%m-%d").to_string();
    let win_end = dates[83].format("%Y-%m-%d").to_string();

    let syn_cfg = DeclarativeWarehouseConfig {
        store_dir: store_dir.clone(),
        asset_class: "syn".into(),
        is_val_max_date: Some(win_end.clone()),
        fdr_method: "bh".into(),
        fdr_alpha: 0.10,
        minimum_effect: 0.04,
        desired_power: 0.50,
        min_monotonicity: 0.40,
        min_coverage: 0.50,
        min_finite_ratio: 0.80,
        require_truncation_audit: true,
        actor: "qr_board_test".into(),
        family: "syn_family".into(),
        groups: 4,
        ic_horizon: 1,
        execution: "open".into(),
        ..Default::default()
    };
    lab.set_declarative_factor_warehouse(syn_cfg).unwrap();

    let c_val = make_candidate(
        "value_alpha",
        "cs_rank(sig_val)",
        "alpha",
        Some("value"),
        Some("Planted synthetic value signal predicts 1d forward return"),
        &["val", "core"],
        "syn",
    );
    let c_val_alias = make_candidate(
        "value_alpha_synonym",
        "cs_rank( (sig_val) )",
        "alpha",
        Some("value"),
        Some("AST synonym of value_alpha"),
        &["val"],
        "syn",
    );
    let c_carry = make_candidate(
        "carry_alpha",
        "cs_rank(sig_carry)",
        "alpha",
        Some("carry"),
        Some("Planted synthetic carry signal predicts 1d forward return"),
        &["carry", "core"],
        "syn",
    );
    let c_noise = make_candidate(
        "noise_graveyard",
        "cs_rank(noise_alpha)",
        "alpha",
        Some("momentum"),
        Some("Pure white noise falsified on Train"),
        &["noise"],
        "syn",
    );
    let c_ctx = make_candidate(
        "regime_state_ctx",
        "regime_ctx",
        "context",
        Some("regime"),
        Some("PIT volatility/regime state context"),
        &["regime"],
        "syn",
    );

    let batch_opts = DeclarativeBatchOptions {
        window: Some((win_start.clone(), win_end.clone())),
        train_end: Some(win_end.clone()),
        ..Default::default()
    };
    let batch = run_declarative_test_batch(
        &mut lab,
        &[c_val, c_val_alias, c_carry, c_noise, c_ctx],
        &batch_opts,
    )
    .unwrap();
    assert_eq!(batch.m_cum, 3);

    // 2. Populate a second asset class ("syn_alt") in the same store_dir to verify multi-asset discovery.
    let (mut lab_alt, dates_alt) = build_fixture_lab(40, 10, 39);
    let alt_start = dates_alt[4].format("%Y-%m-%d").to_string();
    let alt_end = dates_alt[39].format("%Y-%m-%d").to_string();
    let alt_cfg = DeclarativeWarehouseConfig {
        store_dir: store_dir.clone(),
        asset_class: "syn_alt".into(),
        is_val_max_date: Some(alt_end.clone()),
        groups: 4,
        ic_horizon: 1,
        ..Default::default()
    };
    lab_alt.set_declarative_factor_warehouse(alt_cfg).unwrap();
    let alt_ctx = make_candidate(
        "alt_regime_ctx",
        "regime_ctx",
        "context",
        Some("regime"),
        Some("Secondary asset context feature"),
        &["regime"],
        "syn_alt",
    );
    run_declarative_test_batch(
        &mut lab_alt,
        &[alt_ctx],
        &DeclarativeBatchOptions {
            window: Some((alt_start, alt_end)),
            ..Default::default()
        },
    )
    .unwrap();

    // 3. Fail-fast startup validation checks.
    assert!(
        FactorBoardServer::start(FactorBoardConfig::new(dir.path().join("missing_dir"))).is_err()
    );
    assert!(
        FactorBoardServer::start(FactorBoardConfig {
            store_dir: store_dir.clone(),
            host: "127.0.0.1".into(),
            port: 0,
            default_asset_class: Some("nonexistent_asset".into()),
        })
        .is_err()
    );

    // 4. Launch FactorBoardServer on ephemeral free port.
    let server = FactorBoardServer::start(FactorBoardConfig {
        store_dir: store_dir.clone(),
        host: "127.0.0.1".into(),
        port: 0,
        default_asset_class: Some("syn".into()),
    })
    .unwrap();
    assert!(server.is_running());
    assert!(server.port() > 0);
    assert_eq!(server.host(), "127.0.0.1");
    assert_eq!(server.store_dir(), store_dir.as_path());
    assert_eq!(server.url(), format!("http://127.0.0.1:{}/", server.port()));

    let host = server.host();
    let port = server.port();

    // 5. GET / and HEAD / — zero-CDN self-contained UI + security headers + Train-only firewall markers.
    let home = send_http(host, port, "GET", "/");
    assert_eq!(home.status, 200);
    assert!(
        home.headers
            .get("content-type")
            .unwrap()
            .contains("text/html")
    );
    assert_eq!(
        home.headers.get("x-content-type-options").unwrap(),
        "nosniff"
    );
    assert_eq!(home.headers.get("x-frame-options").unwrap(), "DENY");
    assert_eq!(home.headers.get("cache-control").unwrap(), "no-store");
    let csp = home.headers.get("content-security-policy").unwrap();
    assert!(csp.contains("default-src 'self'"));
    assert!(csp.contains("connect-src 'self'"));

    // Zero external CDN fetches anywhere in the embedded HTML/CSS/JS.
    assert!(
        !home.body.contains("http://") && !home.body.contains("https://"),
        "Factor Board HTML must not reference external http/https URLs"
    );
    assert!(home.body.contains("TRAIN-ONLY FIREWALL"));
    assert!(home.body.contains("Falsified Graveyard"));
    assert!(home.body.contains("Orthogonality"));
    assert!(home.body.contains("Anti-leaderboard"));
    assert!(home.body.contains("bh_q_cum"));
    assert!(home.body.contains("trunc_diff==0"));
    // Zero OOS date-range inputs.
    assert!(!home.body.contains(r#"type="date""#));

    let head = send_http(host, port, "HEAD", "/");
    assert_eq!(head.status, 200);
    assert!(head.body.is_empty());
    let head_len: usize = head.headers.get("content-length").unwrap().parse().unwrap();
    assert_eq!(head_len, home.body.len());

    // 6. GET /api/health and /api/assets.
    let health = send_http(host, port, "GET", "/api/health");
    assert_eq!(health.status, 200);
    let health_json: Value = serde_json::from_str(&health.body).unwrap();
    assert_eq!(health_json["status"], "ok");
    assert_eq!(health_json["read_only"], true);
    assert_eq!(health_json["store_dir_exists"], true);

    let assets = send_http(host, port, "GET", "/api/assets");
    assert_eq!(assets.status, 200);
    let assets_json: Value = serde_json::from_str(&assets.body).unwrap();
    assert_eq!(assets_json["default_asset"], "syn");
    let asset_list: Vec<&str> = assets_json["assets"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(asset_list, vec!["syn", "syn_alt"]);

    // 7. GET /api/assets/syn/summary.
    let summary = send_http(host, port, "GET", "/api/assets/syn/summary");
    assert_eq!(summary.status, 200);
    let summary_json: Value = serde_json::from_str(&summary.body).unwrap();
    assert_eq!(summary_json["asset_class"], "syn");
    assert_eq!(summary_json["is_val_max_date"], win_end);
    assert_eq!(summary_json["m_cum"], 3);
    assert_eq!(summary_json["admitted_alpha_count"], 2);
    assert_eq!(summary_json["admitted_context_count"], 1);
    assert_eq!(summary_json["graveyard_count"], 1);

    // 8. GET /api/assets/syn/factors — verify anti-leaderboard pillar-grouped ordering + filters.
    let factors = send_http(host, port, "GET", "/api/assets/syn/factors");
    assert_eq!(factors.status, 200);
    let factors_json: Value = serde_json::from_str(&factors.body).unwrap();
    assert_eq!(factors_json["asset_class"], "syn");
    assert_eq!(factors_json["m_cum"], 3);
    let records = factors_json["records"].as_array().unwrap();
    assert_eq!(records.len(), 3);
    let ordered_names: Vec<&str> = records
        .iter()
        .map(|r| r["display_name"].as_str().unwrap())
        .collect();
    // Deterministic `(pillar, display_name, release_id)` order:
    // carry ("carry_alpha") -> regime ("regime_state_ctx") -> value ("value_alpha"),
    // NOT sorted by mean_ic (where value_alpha > carry_alpha).
    assert_eq!(
        ordered_names,
        vec!["carry_alpha", "regime_state_ctx", "value_alpha"]
    );

    // Role filter
    let only_alpha = send_http(host, port, "GET", "/api/assets/syn/factors?role=alpha");
    assert_eq!(only_alpha.status, 200);
    let only_alpha_json: Value = serde_json::from_str(&only_alpha.body).unwrap();
    assert_eq!(only_alpha_json["records"].as_array().unwrap().len(), 2);

    let only_ctx = send_http(host, port, "GET", "/api/assets/syn/factors?role=context");
    assert_eq!(only_ctx.status, 200);
    let only_ctx_json: Value = serde_json::from_str(&only_ctx.body).unwrap();
    assert_eq!(only_ctx_json["records"].as_array().unwrap().len(), 1);
    assert_eq!(
        only_ctx_json["records"][0]["display_name"],
        "regime_state_ctx"
    );

    // Pillar filter
    let only_val_pillar = send_http(host, port, "GET", "/api/assets/syn/factors?pillar=value");
    assert_eq!(only_val_pillar.status, 200);
    let only_val_json: Value = serde_json::from_str(&only_val_pillar.body).unwrap();
    assert_eq!(only_val_json["records"].as_array().unwrap().len(), 1);
    assert_eq!(only_val_json["records"][0]["display_name"], "value_alpha");

    // Search filter
    let searched = send_http(host, port, "GET", "/api/assets/syn/factors?search=carry");
    assert_eq!(searched.status, 200);
    let searched_json: Value = serde_json::from_str(&searched.body).unwrap();
    assert_eq!(searched_json["records"].as_array().unwrap().len(), 1);
    assert_eq!(searched_json["records"][0]["display_name"], "carry_alpha");

    // Falsified Graveyard (`status=rejected`)
    let graveyard = send_http(host, port, "GET", "/api/assets/syn/factors?status=rejected");
    assert_eq!(graveyard.status, 200);
    let graveyard_json: Value = serde_json::from_str(&graveyard.body).unwrap();
    let grave_records = graveyard_json["records"].as_array().unwrap();
    assert_eq!(grave_records.len(), 1);
    assert_eq!(grave_records[0]["display_name"], "noise_graveyard");
    assert!(
        !grave_records[0]["admission_rejections"]
            .as_array()
            .unwrap()
            .is_empty()
    );

    // 9. GET /api/assets/syn/factors/{release_id} — detail bundle + aliases + history.
    let val_release_id = only_val_json["records"][0]["release_id"]
        .as_str()
        .unwrap()
        .to_string();
    let detail = send_http(
        host,
        port,
        "GET",
        &format!("/api/assets/syn/factors/{val_release_id}"),
    );
    assert_eq!(detail.status, 200);
    let detail_json: Value = serde_json::from_str(&detail.body).unwrap();
    assert_eq!(detail_json["record"]["display_name"], "value_alpha");
    assert!(
        !detail_json["history"]["records"]
            .as_array()
            .unwrap()
            .is_empty()
    );
    assert_eq!(detail_json["aliases"].as_array().unwrap().len(), 2);

    let missing_detail = send_http(host, port, "GET", "/api/assets/syn/factors/no_such_release");
    assert_eq!(missing_detail.status, 404);

    // 10. GET /api/assets/syn/corr-matrix.
    let corr = send_http(host, port, "GET", "/api/assets/syn/corr-matrix?role=alpha");
    assert_eq!(corr.status, 200);
    let corr_json: Value = serde_json::from_str(&corr.body).unwrap();
    assert!(corr_json.get("matrix").is_some());
    if !corr_json["matrix"].is_null() {
        assert_eq!(corr_json["release_ids"].as_array().unwrap().len(), 2);
        assert_eq!(corr_json["matrix"].as_array().unwrap().len(), 2);
    }

    // 11. Strict read-only method enforcement: POST / PUT / DELETE / PATCH / OPTIONS -> 405.
    for (method, path) in [
        ("POST", "/api/assets"),
        ("PUT", "/"),
        ("DELETE", "/api/assets/syn/factors"),
        ("PATCH", "/api/assets/syn/summary"),
        ("OPTIONS", "/api/assets"),
    ] {
        let resp = send_http(host, port, method, path);
        assert_eq!(resp.status, 405, "{method} {path} must return 405");
        assert_eq!(resp.headers.get("allow").unwrap(), "GET, HEAD");
        let err_json: Value = serde_json::from_str(&resp.body).unwrap();
        assert!(err_json["error"].as_str().unwrap().contains("read-only"));
    }

    // 12. Path traversal and malformed percent-encoding hardening.
    let trav1 = send_http(host, port, "GET", "/api/assets/..%2F..%2Fetc/summary");
    assert!(matches!(trav1.status, 400 | 404));

    let trav2 = send_http(host, port, "GET", "/api/assets/../../etc/summary");
    assert!(matches!(trav2.status, 400 | 404));

    let trav3 = send_http(host, port, "GET", "/api/assets/syn/factors/..%2Fsecret");
    assert_eq!(trav3.status, 400);

    let bad_pct = send_http(host, port, "GET", "/api/assets/%ZZ/summary");
    assert_eq!(bad_pct.status, 400);

    let unknown_asset = send_http(host, port, "GET", "/api/assets/unknown_asset/summary");
    assert_eq!(unknown_asset.status, 404);

    // 13. Live reload: mutate the warehouse on disk while server is running and verify
    //     the next GET immediately reflects the new factor without restarting.
    let c_live_ctx = make_candidate(
        "live_reload_ctx",
        "liq_ctx",
        "context",
        Some("liquidity"),
        Some("Live-reloaded PIT liquidity context"),
        &["liquidity"],
        "syn",
    );
    run_declarative_test_batch(&mut lab, &[c_live_ctx], &batch_opts).unwrap();

    let reloaded = send_http(host, port, "GET", "/api/assets/syn/factors?role=context");
    assert_eq!(reloaded.status, 200);
    let reloaded_json: Value = serde_json::from_str(&reloaded.body).unwrap();
    let ctx_names: Vec<&str> = reloaded_json["records"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["display_name"].as_str().unwrap())
        .collect();
    assert_eq!(ctx_names, vec!["live_reload_ctx", "regime_state_ctx"]);

    // 14. Clean idempotent shutdown releases the listener.
    server.stop();
    server.stop();
    assert!(!server.is_running());
    assert!(TcpStream::connect((host, port)).is_err());
}
