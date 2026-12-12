//! Target resolution, top-level tracked dispatch, raw-only backfill, and
//! sample diagnostics (Depth 4 of `fetch/`).

use super::index_weight::{fetch_index_weight, run_index_weight};
use super::pit::{
    ensure_checkpoint_pit_baseline, ensure_pit_baseline, full_or_flat_path, read_str_col, run_full,
    trade_dates_static, universe_codes_static,
};
use super::report_rc::{run_report_rc, run_report_rc_raw, run_report_rc_sample};
use super::runners::{
    classification_rows, classification_source, fetch_classification, run_classify, run_date,
    run_index, run_stock,
};
use super::state::{RunOptions, finish_tracked_table, pending_run_options, prepare_pending_runs};
use crate::ingest::tushare::client::{DEFAULT_SLEEP, TableData, TushareClient};
use crate::ingest::tushare::config::TushareConfig;
use crate::ingest::tushare::hive_migrate::{migrate_table, verify_table};
use crate::ingest::tushare::hive_write::rows_to_batch;
use crate::ingest::tushare::state::{self as tstate, WritableFetchState, set_bool, set_str};
use crate::ingest::tushare::table::{
    AssetTarget, Group, TABLES, TableKind, TableSpec, full_calls, lookup,
};
use alfars_data::storage::sources::tushare::hive::{
    read_parquet, validate_date_component, validate_path_component,
};
use anyhow::{Context, Result, bail};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
struct RawOnlyContext {
    tables: BTreeMap<&'static str, TableData>,
}

/// Resolve target (`table | asset | group | all`) to table names.
pub fn resolve_names(target: &str) -> Result<Vec<&'static str>> {
    if target == "all" {
        return Ok(TABLES.iter().map(|t| t.name).collect());
    }
    if let Some(asset) = AssetTarget::parse(target) {
        return Ok(asset.tables());
    }
    if let Some(g) = Group::parse(target) {
        return Ok(TABLES
            .iter()
            .filter(|t| t.group == g)
            .map(|t| t.name)
            .collect());
    }
    if let Some(t) = lookup(target) {
        return Ok(vec![t.name]);
    }
    bail!(
        "unknown target {target:?}; table|asset(stock,etf,commodity,option,cb)|group(universe,market,fina,events,tradability,margin,index,sellside,macro,etf,commodity,option,cb)|all"
    )
}

pub fn run_target(
    cfg: &TushareConfig,
    client: &TushareClient,
    target: &str,
    opts: &RunOptions,
    state: &mut WritableFetchState,
) -> Result<()> {
    let names = resolve_names(target)?;
    run_resolved_targets(cfg, client, names, opts, state)
}

fn run_resolved_targets(
    cfg: &TushareConfig,
    client: &TushareClient,
    names: Vec<&'static str>,
    opts: &RunOptions,
    state: &mut WritableFetchState,
) -> Result<()> {
    let tracked = opts.sample.is_none() && !opts.raw_only && !opts.migrate;
    let (preexisting_pending, registered) = if tracked {
        prepare_pending_runs(&names, state, opts)
    } else {
        (BTreeSet::new(), false)
    };
    if tracked && registered {
        state.save(&cfg.state_path())?;
    }
    let mut raw_context = RawOnlyContext::default();
    for name in names {
        let mut table_opts = opts.clone();
        if tracked && let Some(pending) = pending_run_options(state.entry(name), opts) {
            if preexisting_pending.contains(name) {
                tracing::warn!("[{name}] resuming durable pending run");
            }
            table_opts = pending;
        }
        run_table_with_context(cfg, client, name, &table_opts, state, &mut raw_context)?;
        if tracked {
            finish_tracked_table(cfg, state, name)?;
        } else if opts.sample.is_none() && !opts.raw_only {
            set_str(state.entry(name), "last_run", &tstate::now_iso());
            state.save(&cfg.state_path())?;
        }
    }
    Ok(())
}

#[cfg(test)]
fn run_table(
    cfg: &TushareConfig,
    client: &TushareClient,
    name: &str,
    opts: &RunOptions,
    state: &mut WritableFetchState,
) -> Result<()> {
    let mut raw_context = RawOnlyContext::default();
    run_table_with_context(cfg, client, name, opts, state, &mut raw_context)
}

fn run_table_with_context(
    cfg: &TushareConfig,
    client: &TushareClient,
    name: &str,
    opts: &RunOptions,
    state: &mut WritableFetchState,
    raw_context: &mut RawOnlyContext,
) -> Result<()> {
    let spec = lookup(name).with_context(|| format!("unknown table {name}"))?;
    client.set_min_interval(spec.min_interval.unwrap_or(DEFAULT_SLEEP))?;
    tracing::info!(
        "\n===== {name} (group={}, kind={:?}) =====",
        spec.group.as_str(),
        spec.kind
    );
    if opts.migrate {
        migrate_table(cfg, name, state)?;
        verify_table(cfg, name, state)?;
        ensure_checkpoint_pit_baseline(cfg, spec, state)?;
        return Ok(());
    }
    if opts.raw_only {
        run_raw_only(client, spec, raw_context)?;
        return Ok(());
    }
    if let Some(n) = opts.sample {
        run_sample(cfg, client, spec, n, false)?;
        return Ok(());
    }
    ensure_pit_baseline(cfg, spec, state)?;
    ensure_checkpoint_pit_baseline(cfg, spec, state)?;
    let complete = match spec.kind {
        TableKind::Full => run_full(cfg, client, spec, opts, state),
        TableKind::Date | TableKind::Sellside => {
            if spec.name == "report_rc" {
                run_report_rc(cfg, client, spec, opts, state)
            } else {
                run_date(cfg, client, spec, opts, state)
            }
        }
        TableKind::Index => run_index(cfg, client, spec, opts, state),
        TableKind::Stock => run_stock(cfg, client, spec, opts, state),
        TableKind::IndexWeight => run_index_weight(cfg, client, spec, opts, state),
        TableKind::Classify => run_classify(cfg, client, spec, opts, state),
    }?;
    set_bool(state.entry(name), "last_run_complete", complete);
    Ok(())
}

fn fetch_full_raw(client: &TushareClient, spec: &TableSpec) -> Result<TableData> {
    let today = tstate::today_yyyymmdd();
    let mut frames = Vec::new();
    for (params, fields) in full_calls(spec, &today) {
        let frame = client.call(spec.api_name(), params.clone(), fields, spec.page)?;
        let request = serde_json::to_string(&params).unwrap_or_default();
        tracing::info!("[{}] raw-only {request}: {} rows", spec.name, frame.len());
        frames.push(frame);
    }
    Ok(TableData::concat(frames))
}

impl RawOnlyContext {
    fn full_table(&mut self, client: &TushareClient, name: &'static str) -> Result<&TableData> {
        if !self.tables.contains_key(name) {
            let spec = lookup(name).with_context(|| format!("unknown raw prerequisite {name}"))?;
            if spec.kind != TableKind::Full {
                bail!("raw prerequisite {name} is not a full table")
            }
            let table = fetch_full_raw(client, spec)?;
            if table.is_empty() {
                bail!("raw prerequisite {name} is empty; dependent raw backfill is incomplete")
            }
            self.tables.insert(name, table);
        }
        self.tables.get(name).context("raw prerequisite inserted")
    }
}

fn raw_str_col(table: &TableData, column: &str) -> Result<Vec<String>> {
    let index = table
        .fields
        .iter()
        .position(|field| field == column)
        .with_context(|| format!("raw prerequisite column {column} missing"))?;
    let values: Vec<String> = table
        .rows
        .iter()
        .filter_map(|row| row.get(index).and_then(Value::as_str).map(str::to_string))
        .collect();
    for value in &values {
        validate_path_component(column, value)?;
    }
    Ok(values)
}

fn raw_trade_dates(table: &TableData, start: &str, end: &str) -> Result<Vec<String>> {
    let date_index = table
        .fields
        .iter()
        .position(|field| field == "cal_date")
        .context("raw trade_cal column cal_date missing")?;
    let open_index = table
        .fields
        .iter()
        .position(|field| field == "is_open")
        .context("raw trade_cal column is_open missing")?;
    for row in &table.rows {
        if let Some(date) = row.get(date_index).and_then(Value::as_str) {
            validate_date_component("raw trade calendar", date)?;
        }
    }
    let mut dates: Vec<String> = table
        .rows
        .iter()
        .filter_map(|row| {
            let date = row.get(date_index)?.as_str()?;
            let open = row
                .get(open_index)
                .is_some_and(|value| value.as_i64() == Some(1) || value.as_str() == Some("1"));
            (open && date >= start && date <= end).then(|| date.to_string())
        })
        .collect();
    dates.sort();
    dates.dedup();
    Ok(dates)
}

fn run_raw_only(
    client: &TushareClient,
    spec: &TableSpec,
    context: &mut RawOnlyContext,
) -> Result<()> {
    tracing::info!(
        "[{}] raw-only mode: raw archived, hive/pit/state untouched",
        spec.name,
    );
    match spec.kind {
        TableKind::Full => {
            let table = fetch_full_raw(client, spec)?;
            if table.is_empty() {
                bail!("[{}] raw-only full response is empty", spec.name)
            }
            if matches!(
                spec.name,
                "stock_basic"
                    | "trade_cal"
                    | "index_basic"
                    | "index_classify"
                    | "index_classify_sw2014"
            ) {
                context.tables.insert(spec.name, table);
            }
        }
        TableKind::Stock => {
            let codes = raw_str_col(context.full_table(client, "stock_basic")?, "ts_code")?;
            if codes.is_empty() {
                bail!("[{}] stock_basic yielded no stock codes", spec.name)
            }
            for code in codes {
                let mut params = Map::new();
                params.insert("ts_code".to_string(), Value::String(code.clone()));
                let frame = client.call(spec.name, params, None, spec.page)?;
                tracing::info!("[{}] raw-only {code}: {} rows", spec.name, frame.len());
            }
        }
        TableKind::Date | TableKind::Sellside => {
            let today = tstate::today_yyyymmdd();
            let end = spec.end.unwrap_or(&today);
            let dates = raw_trade_dates(
                context.full_table(client, "trade_cal")?,
                spec.start.unwrap_or("19700101"),
                end,
            )?;
            if dates.is_empty() {
                bail!("[{}] trade_cal yielded no open dates", spec.name)
            }
            if spec.kind == TableKind::Sellside {
                run_report_rc_raw(client, dates)?;
            } else {
                for date in dates {
                    let mut params = Map::new();
                    params.insert(
                        spec.date_param.unwrap_or("trade_date").to_string(),
                        Value::String(date.clone()),
                    );
                    let frame = client.call(spec.name, params, None, spec.page)?;
                    tracing::info!("[{}] raw-only {date}: {} rows", spec.name, frame.len());
                }
            }
        }
        TableKind::Index => {
            for code in spec.codes.unwrap_or_default() {
                let mut params = Map::new();
                params.insert("ts_code".to_string(), Value::String((*code).to_string()));
                let frame = client.call(spec.name, params, None, spec.page)?;
                tracing::info!("[{}] raw-only {code}: {} rows", spec.name, frame.len());
            }
        }
        TableKind::IndexWeight => {
            let codes = raw_str_col(context.full_table(client, "index_basic")?, "ts_code")?;
            if codes.is_empty() {
                bail!("[{}] index_basic yielded no index codes", spec.name)
            }
            for code in codes {
                let frame = fetch_index_weight(client, &code)?;
                tracing::info!("[{}] raw-only {code}: {} rows", spec.name, frame.len());
            }
        }
        TableKind::Classify => {
            let table = context.full_table(client, classification_source(spec))?;
            let batch = rows_to_batch(table.fields.clone(), table.rows.clone(), None)?;
            for (level, code) in classification_rows(spec, &batch)? {
                for is_new in ["Y", "N"] {
                    let frame = fetch_classification(client, spec, &level, &code, is_new)?;
                    tracing::info!(
                        "[{}] raw-only {level}/{code}/{is_new}: {} rows",
                        spec.name,
                        frame.len()
                    );
                }
            }
        }
    }
    Ok(())
}

fn run_sample(
    cfg: &TushareConfig,
    client: &TushareClient,
    spec: &TableSpec,
    n: usize,
    raw_only: bool,
) -> Result<()> {
    let mode = if raw_only { "raw-only" } else { "sample" };
    tracing::info!(
        "[{}] {mode} mode: raw archived, hive/pit/state untouched",
        spec.name,
    );
    match spec.kind {
        TableKind::Full => {
            let today = tstate::today_yyyymmdd();
            let calls = full_calls(spec, &today);
            for (params, fields) in calls.iter().take(n) {
                let df = client.call(spec.api_name(), params.clone(), *fields, spec.page)?;
                let pj = serde_json::to_string(params).unwrap_or_default();
                tracing::info!("[{}] {mode} {pj}: {} rows", spec.name, df.len());
            }
        }
        TableKind::Stock => {
            let codes = universe_codes_static(cfg)?;
            for code in codes.iter().take(n) {
                let mut params = Map::new();
                params.insert("ts_code".to_string(), Value::String(code.clone()));
                let df = client.call(spec.name, params, None, spec.page)?;
                tracing::info!("[{}] {mode} {code}: {} rows", spec.name, df.len());
            }
        }
        TableKind::Date => {
            let today = tstate::today_yyyymmdd();
            let end: String = spec
                .end
                .map(str::to_string)
                .unwrap_or_else(|| today.clone());
            let mut days = trade_dates_static(cfg, spec.start.unwrap_or("19700101"), &end)?;
            days.reverse();
            for u in days.iter().take(n) {
                let mut params = Map::new();
                params.insert(
                    spec.date_param.unwrap_or("trade_date").to_string(),
                    Value::String(u.clone()),
                );
                let df = client.call(spec.name, params, None, spec.page)?;
                tracing::info!("[{}] {mode} {u}: {} rows", spec.name, df.len());
            }
        }
        TableKind::Index => {
            for code in spec.codes.unwrap_or_default().iter().take(n) {
                let mut params = Map::new();
                params.insert("ts_code".to_string(), Value::String((*code).to_string()));
                let df = client.call(spec.name, params, None, spec.page)?;
                tracing::info!("[{}] {mode} {code}: {} rows", spec.name, df.len());
            }
        }
        TableKind::Sellside => run_report_rc_sample(cfg, client, n, mode)?,
        TableKind::IndexWeight => {
            let codes = read_str_col(&full_or_flat_path(cfg, "index_basic")?, "ts_code")?;
            for code in codes.iter().take(n) {
                let df = fetch_index_weight(client, code)?;
                tracing::info!("[{}] {mode} {code}: {} rows", spec.name, df.len());
            }
        }
        TableKind::Classify => {
            let path = full_or_flat_path(cfg, classification_source(spec))?;
            for (level, code) in classification_rows(spec, &read_parquet(&path)?)?
                .iter()
                .take(n)
            {
                for is_new in ["Y", "N"] {
                    let df = fetch_classification(client, spec, level, code, is_new)?;
                    tracing::info!(
                        "[{}] {mode} {level}/{code}/{is_new}: {} rows",
                        spec.name,
                        df.len()
                    );
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ingest::tushare::client::TushareError;
    use crate::ingest::tushare::fetch::state::{begin_pending_run, pending_marker};
    use crate::ingest::tushare::hive_write::walkdir_parquet;
    use crate::ingest::tushare::state::{FetchState, get_str_list, get_u64, instances};
    use crate::ingest::tushare::table::partition_key;
    use alfars_data::storage::sources::tushare::hive::{full_product, write_parquet};
    use arrow::array::StringArray;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::path::Path;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread::JoinHandle;

    fn legacy_fixture_names(target: &str) -> Vec<&'static str> {
        resolve_names(target)
            .unwrap()
            .into_iter()
            .filter(|name| {
                let Some(spec) = lookup(name) else {
                    return false;
                };
                !matches!(
                    spec.group,
                    Group::Etf | Group::Commodity | Group::Option | Group::Cb
                ) && !matches!(
                    *name,
                    "index_classify_sw2014" | "index_member" | "moneyflow"
                )
            })
            .collect()
    }

    fn spawn_tushare_server(responses: Vec<String>) -> (String, Arc<AtomicUsize>, JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let thread_calls = Arc::clone(&calls);
        let handle = std::thread::spawn(move || {
            for response in responses {
                let (stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream);
                let mut content_length = 0usize;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" || line.is_empty() {
                        break;
                    }
                    if let Some((name, value)) = line.split_once(':')
                        && name.eq_ignore_ascii_case("content-length")
                    {
                        content_length = value.trim().parse().unwrap();
                    }
                }
                let mut body = vec![0u8; content_length];
                reader.read_exact(&mut body).unwrap();
                assert!(
                    String::from_utf8(body)
                        .unwrap()
                        .contains("\"api_name\":\"shibor\"")
                );
                let reply = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    response.len(),
                    response
                );
                reader.get_mut().write_all(reply.as_bytes()).unwrap();
                reader.get_mut().flush().unwrap();
                thread_calls.fetch_add(1, Ordering::SeqCst);
            }
        });
        (format!("http://{address}"), calls, handle)
    }

    fn spawn_all_tables_server(
        expected_calls: usize,
        derived_contract: bool,
        echo_token_on_call: Option<usize>,
        empty_api: Option<&'static str>,
    ) -> (String, JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let handle = std::thread::spawn(move || {
            for call_number in 1..=expected_calls {
                let (stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream);
                let mut content_length = 0usize;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" || line.is_empty() {
                        break;
                    }
                    if let Some((name, value)) = line.split_once(':')
                        && name.eq_ignore_ascii_case("content-length")
                    {
                        content_length = value.trim().parse().unwrap();
                    }
                }
                let mut body = vec![0u8; content_length];
                reader.read_exact(&mut body).unwrap();
                let request: Value = serde_json::from_slice(&body).unwrap();
                let api = request["api_name"].as_str().unwrap();
                let (fields, mut items) = match api {
                    "stock_basic" => (
                        serde_json::json!(["ts_code"]),
                        if request["params"]["list_status"] == "L" {
                            serde_json::json!([["000001.SZ"]])
                        } else {
                            serde_json::json!([])
                        },
                    ),
                    "trade_cal" => (
                        serde_json::json!(["cal_date", "is_open"]),
                        serde_json::json!([["20240820", 1]]),
                    ),
                    "index_basic" => (
                        serde_json::json!(["ts_code"]),
                        serde_json::json!([["000001.SH"]]),
                    ),
                    "index_classify" => (
                        serde_json::json!(["level", "index_code"]),
                        serde_json::json!([["L1", "801010.SI"]]),
                    ),
                    _ if derived_contract => {
                        if let Some(key) = partition_key(api) {
                            let value = request["params"]
                                .get(key)
                                .and_then(Value::as_str)
                                .unwrap_or("20240820");
                            (
                                serde_json::json!([key, "source_value"]),
                                serde_json::json!([[value, api]]),
                            )
                        } else {
                            (
                                serde_json::json!(["source_value"]),
                                serde_json::json!([[api]]),
                            )
                        }
                    }
                    _ => (
                        serde_json::json!(["source_value"]),
                        serde_json::json!([[api]]),
                    ),
                };
                if empty_api == Some(api) {
                    items = serde_json::json!([]);
                }
                let mut response = serde_json::json!({
                    "code": 0,
                    "msg": null,
                    "data": {"fields": fields, "items": items},
                });
                if echo_token_on_call == Some(call_number) {
                    response["code"] = Value::from(-1);
                    response["msg"] =
                        Value::String("upstream proxy echoed credential test-token".to_string());
                }
                let response = response.to_string();
                let reply = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    response.len(),
                    response
                );
                reader.get_mut().write_all(reply.as_bytes()).unwrap();
                reader.get_mut().flush().unwrap();
            }
        });
        (format!("http://{address}"), handle)
    }

    fn shibor_response(on: &str) -> String {
        format!(
            "{{\"code\":0,\"msg\":null,\"data\":{{\"fields\":[\"date\",\"on\",\"1w\"],\"items\":[[\"20260815\",{on},1.5000]]}}}}"
        )
    }

    fn shibor_two_row_response() -> String {
        r#"{"code":0,"msg":null,"data":{"fields":["date","on"],"items":[["20260815",2.3400],["20260814",2.3300]]}}"#.to_string()
    }

    fn test_config(root: &Path, endpoint: &str) -> TushareConfig {
        TushareConfig {
            endpoint: endpoint.to_string(),
            token: Some(alfars_persistence::fs::credential::SecretBytes::from_bytes(
                b"test-token".to_vec(),
            )),
            save_dir: root.join("data"),
            config_path: None,
        }
    }

    fn file_count(root: &Path) -> usize {
        let Ok(entries) = std::fs::read_dir(root) else {
            return 0;
        };
        entries
            .flatten()
            .map(|entry| {
                let path = entry.path();
                if path.is_dir() { file_count(&path) } else { 1 }
            })
            .sum()
    }

    #[test]
    fn tushare_stock_pending_checkpoint_reentry_retries_only_pending_unit() {
        let dir = tempfile::tempdir().unwrap();
        let (endpoint, server) = spawn_all_tables_server(5, true, None, Some("income"));
        let cfg = test_config(dir.path(), &endpoint);
        write_parquet(
            &full_product(&cfg.hive_dir(), "stock_basic").unwrap(),
            &rows_to_batch(
                vec!["ts_code".into()],
                vec![
                    vec![Value::String("000001.SZ".into())],
                    vec![Value::String("000002.SZ".into())],
                ],
                None,
            )
            .unwrap(),
        )
        .unwrap();
        let checkpoint_root = cfg.save_dir.join("income");
        let pending = checkpoint_root.join("000001.SZ.parquet");
        let complete = checkpoint_root.join("000002.SZ.parquet");
        let checkpoint = rows_to_batch(
            vec!["end_date".into(), "source_value".into()],
            vec![vec![
                Value::String("20241231".into()),
                Value::String("prior".into()),
            ]],
            None,
        )
        .unwrap();
        write_parquet(&pending, &checkpoint).unwrap();
        write_parquet(&complete, &checkpoint).unwrap();
        std::fs::write(pending_marker(&pending), "").unwrap();

        let client = TushareClient::new(&endpoint, "test-token").unwrap();
        client.set_min_interval(0.0).unwrap();
        client.set_raw_dir(cfg.raw_dir()).unwrap();
        let mut state = WritableFetchState::default();
        set_str(
            state.entry("stock_basic"),
            "last_observed_at",
            "20260801T000000000000000Z",
        );

        run_target(&cfg, &client, "income", &RunOptions::default(), &mut state).unwrap();
        assert_eq!(client.real_calls(), 5);
        server.join().unwrap();
        assert!(!pending.exists());
        assert!(!pending_marker(&pending).exists());
        assert!(checkpoint_root.join("000001.SZ.empty").exists());
        assert!(complete.exists());
        assert!(cfg.hive_dir().join("income").exists());
        assert!(!state.tables["income"].contains_key("pending_run"));
        let snapshot = alfars_data::storage::sources::tushare::PitQuery::checkpoint(
            "income",
            "000001.SZ",
            "20990101T000000000000000Z",
        )
        .unwrap()
        .run(&cfg.save_dir)
        .unwrap()
        .unwrap();
        assert!(snapshot.is_deleted);
    }

    #[test]
    fn tushare_stock_pending_checkpoint_nonempty_reentry_restores_shard() {
        let dir = tempfile::tempdir().unwrap();
        let (endpoint, server) = spawn_all_tables_server(5, true, None, None);
        let cfg = test_config(dir.path(), &endpoint);
        write_parquet(
            &full_product(&cfg.hive_dir(), "stock_basic").unwrap(),
            &rows_to_batch(
                vec!["ts_code".into()],
                vec![vec![Value::String("000001.SZ".into())]],
                None,
            )
            .unwrap(),
        )
        .unwrap();
        let shard = cfg.save_dir.join("income/000001.SZ.parquet");
        write_parquet(
            &shard,
            &rows_to_batch(
                vec!["end_date".into(), "source_value".into()],
                vec![vec![
                    Value::String("20231231".into()),
                    Value::String("prior".into()),
                ]],
                None,
            )
            .unwrap(),
        )
        .unwrap();
        std::fs::write(pending_marker(&shard), "").unwrap();

        let client = TushareClient::new(&endpoint, "test-token").unwrap();
        client.set_min_interval(0.0).unwrap();
        client.set_raw_dir(cfg.raw_dir()).unwrap();
        let mut state = WritableFetchState::default();
        set_str(
            state.entry("stock_basic"),
            "last_observed_at",
            "20260801T000000000000000Z",
        );

        run_target(&cfg, &client, "income", &RunOptions::default(), &mut state).unwrap();
        assert_eq!(client.real_calls(), 5);
        server.join().unwrap();
        assert!(shard.exists());
        assert_eq!(read_parquet(&shard).unwrap().num_rows(), 5);
        assert_eq!(file_count(&cfg.raw_dir().join("income")), 5);
        assert!(!pending_marker(&shard).exists());
        assert!(!cfg.save_dir.join("income/000001.SZ.empty").exists());
        assert!(cfg.hive_dir().join("income").exists());
        assert!(!state.tables["income"].contains_key("pending_run"));
        let restored = read_parquet(&shard).unwrap();
        let source = restored
            .column_by_name("source_value")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!(source.value(0), "income");
        let snapshot = alfars_data::storage::sources::tushare::PitQuery::checkpoint(
            "income",
            "000001.SZ",
            "20990101T000000000000000Z",
        )
        .unwrap()
        .run(&cfg.save_dir)
        .unwrap()
        .unwrap();
        assert!(!snapshot.is_deleted);
    }

    #[test]
    fn tushare_index_weight_pending_reentry_bypasses_unsupported_and_probe() {
        let dir = tempfile::tempdir().unwrap();
        let (endpoint, server) = spawn_all_tables_server(1, true, None, Some("index_weight"));
        let cfg = test_config(dir.path(), &endpoint);
        write_parquet(
            &full_product(&cfg.hive_dir(), "index_basic").unwrap(),
            &rows_to_batch(
                vec!["ts_code".into()],
                vec![
                    vec![Value::String("000001.SH".into())],
                    vec![Value::String("000002.SH".into())],
                ],
                None,
            )
            .unwrap(),
        )
        .unwrap();
        let checkpoint_root = cfg.save_dir.join("index_weight");
        let pending = checkpoint_root.join("000001.SH.parquet");
        let complete = checkpoint_root.join("000002.SH.parquet");
        let checkpoint = rows_to_batch(
            vec!["index_code".into(), "trade_date".into(), "weight".into()],
            vec![vec![
                Value::String("000001.SH".into()),
                Value::String("20260814".into()),
                Value::from(1.0),
            ]],
            None,
        )
        .unwrap();
        write_parquet(&pending, &checkpoint).unwrap();
        write_parquet(
            &complete,
            &rows_to_batch(
                vec!["index_code".into(), "trade_date".into(), "weight".into()],
                vec![vec![
                    Value::String("000002.SH".into()),
                    Value::String("20260814".into()),
                    Value::from(1.0),
                ]],
                None,
            )
            .unwrap(),
        )
        .unwrap();
        std::fs::write(pending_marker(&pending), "").unwrap();
        let unsupported = checkpoint_root.join("000001.SH.unsupported");
        std::fs::write(&unsupported, "").unwrap();

        let client = TushareClient::new(&endpoint, "test-token").unwrap();
        client.set_min_interval(0.0).unwrap();
        client.set_raw_dir(cfg.raw_dir()).unwrap();
        let mut state = WritableFetchState::default();
        set_str(
            state.entry("index_basic"),
            "last_observed_at",
            "20260801T000000000000000Z",
        );

        run_target(
            &cfg,
            &client,
            "index_weight",
            &RunOptions::default(),
            &mut state,
        )
        .unwrap();
        assert_eq!(client.real_calls(), 1);
        server.join().unwrap();
        assert!(!pending.exists());
        assert!(!pending_marker(&pending).exists());
        assert!(checkpoint_root.join("000001.SH.empty").exists());
        assert!(!unsupported.exists());
        assert!(complete.exists());
        assert!(!full_product(&cfg.hive_dir(), "trade_cal").unwrap().exists());
        assert!(cfg.hive_dir().join("index_weight").exists());
        assert!(!state.tables["index_weight"].contains_key("pending_run"));
    }

    #[test]
    fn tushare_classify_pending_checkpoint_reentry_retries_only_pending_unit() {
        let dir = tempfile::tempdir().unwrap();
        let (endpoint, server) = spawn_all_tables_server(1, true, None, Some("index_member_all"));
        let cfg = test_config(dir.path(), &endpoint);
        write_parquet(
            &full_product(&cfg.hive_dir(), "index_classify").unwrap(),
            &rows_to_batch(
                vec!["level".into(), "index_code".into()],
                vec![vec![
                    Value::String("L1".into()),
                    Value::String("801010.SI".into()),
                ]],
                None,
            )
            .unwrap(),
        )
        .unwrap();
        let checkpoint_root = cfg.save_dir.join("index_member_all");
        let pending = checkpoint_root.join("l1_801010.SI_Y.parquet");
        let complete = checkpoint_root.join("l1_801010.SI_N.parquet");
        let checkpoint = rows_to_batch(
            vec!["index_code".into(), "is_new".into()],
            vec![vec![
                Value::String("801010.SI".into()),
                Value::String("Y".into()),
            ]],
            None,
        )
        .unwrap();
        write_parquet(&pending, &checkpoint).unwrap();
        write_parquet(
            &complete,
            &rows_to_batch(
                vec!["index_code".into(), "is_new".into()],
                vec![vec![
                    Value::String("801010.SI".into()),
                    Value::String("N".into()),
                ]],
                None,
            )
            .unwrap(),
        )
        .unwrap();
        std::fs::write(pending_marker(&pending), "").unwrap();

        let client = TushareClient::new(&endpoint, "test-token").unwrap();
        client.set_min_interval(0.0).unwrap();
        client.set_raw_dir(cfg.raw_dir()).unwrap();
        let mut state = WritableFetchState::default();
        set_str(
            state.entry("index_classify"),
            "last_observed_at",
            "20260801T000000000000000Z",
        );

        run_target(
            &cfg,
            &client,
            "index_member_all",
            &RunOptions::default(),
            &mut state,
        )
        .unwrap();
        assert_eq!(client.real_calls(), 1);
        server.join().unwrap();
        assert!(!pending.exists());
        assert!(!pending_marker(&pending).exists());
        assert!(checkpoint_root.join("l1_801010.SI_Y.empty").exists());
        assert!(complete.exists());
        assert!(!state.tables["index_member_all"].contains_key("pending_run"));
        let snapshot = alfars_data::storage::sources::tushare::PitQuery::checkpoint(
            "index_member_all",
            "l1_801010.SI_Y",
            "20990101T000000000000000Z",
        )
        .unwrap()
        .run(&cfg.save_dir)
        .unwrap()
        .unwrap();
        assert!(snapshot.is_deleted);
    }

    #[test]
    fn tushare_stock_stale_confirmation_refreshes_source_before_pruning() {
        let dir = tempfile::tempdir().unwrap();
        let (endpoint, server) = spawn_all_tables_server(8, true, None, None);
        let cfg = test_config(dir.path(), &endpoint);
        let client = TushareClient::new(&endpoint, "test-token").unwrap();
        client.set_raw_dir(cfg.raw_dir()).unwrap();

        write_parquet(
            &full_product(&cfg.hive_dir(), "stock_basic").unwrap(),
            &rows_to_batch(
                vec!["ts_code".into()],
                vec![vec![Value::String("000002.SZ".into())]],
                None,
            )
            .unwrap(),
        )
        .unwrap();
        let checkpoint_root = cfg.save_dir.join("income");
        let restored = checkpoint_root.join("000001.SZ.parquet");
        write_parquet(
            &restored,
            &rows_to_batch(vec!["value".into()], vec![vec![Value::from(1)]], None).unwrap(),
        )
        .unwrap();
        let source_one = "20260801T000000000000000Z";
        std::fs::write(
            checkpoint_root.join("000001.SZ.stale-pending"),
            format!("{source_one}\n"),
        )
        .unwrap();
        let mut state = WritableFetchState::default();
        set_str(state.entry("stock_basic"), "last_observed_at", source_one);

        run_target(
            &cfg,
            &client,
            "income",
            &RunOptions {
                incremental: true,
                ..Default::default()
            },
            &mut state,
        )
        .unwrap();
        server.join().unwrap();

        assert_eq!(client.real_calls(), 8);
        assert!(restored.exists());
        assert!(!checkpoint_root.join("000001.SZ.stale-pending").exists());
        assert_eq!(universe_codes_static(&cfg).unwrap(), vec!["000001.SZ"]);
        let snapshot = alfars_data::storage::sources::tushare::PitQuery::checkpoint(
            "income",
            "000001.SZ",
            "20990101T000000000000000Z",
        )
        .unwrap()
        .run(&cfg.save_dir)
        .unwrap()
        .unwrap();
        assert!(!snapshot.is_deleted);
    }

    #[test]
    fn tushare_resolve_names() {
        assert_eq!(resolve_names("all").unwrap().len(), 79);
        assert_eq!(
            resolve_names("market").unwrap(),
            vec!["daily", "adj_factor", "daily_basic", "moneyflow"]
        );
        assert_eq!(resolve_names("fina").unwrap().len(), 10);
        assert_eq!(resolve_names("macro").unwrap(), vec!["shibor"]);
        assert_eq!(resolve_names("income").unwrap(), vec!["income"]);
        assert_eq!(
            resolve_names("etf").unwrap(),
            vec![
                "trade_cal",
                "fund_basic",
                "etf_basic",
                "fund_daily",
                "fund_adj",
                "fund_share",
                "fund_nav",
                "fund_portfolio",
                "fund_div",
            ]
        );
        assert_eq!(
            resolve_names("commodity").unwrap(),
            vec![
                "trade_cal",
                "fut_basic",
                "fut_daily",
                "fut_mapping",
                "fut_settle",
                "fut_holding",
                "fut_wsr",
                "ft_limit",
                "sge_basic",
                "sge_daily",
            ]
        );
        assert_eq!(
            resolve_names("option").unwrap(),
            vec!["trade_cal", "opt_basic", "opt_daily"]
        );
        assert_eq!(
            resolve_names("cb").unwrap(),
            vec![
                "trade_cal",
                "cb_basic",
                "cb_issue",
                "cb_daily",
                "cb_call",
                "cb_price_chg",
                "cb_rate",
                "cb_share",
            ]
        );
        let stock = resolve_names("stock").unwrap();
        assert_eq!(stock.len(), 52);
        assert!(stock.contains(&"trade_cal") && stock.contains(&"daily"));
        assert!(!stock.contains(&"fund_daily") && !stock.contains(&"fut_daily"));
        assert!(resolve_names("nope").is_err());
    }

    #[test]
    fn tushare_shibor_reenters_after_publish_before_state_commit() {
        let dir = tempfile::tempdir().unwrap();
        let (endpoint, calls, server) = spawn_tushare_server(vec![shibor_response("1.2300")]);
        let cfg = test_config(dir.path(), &endpoint);
        let client = TushareClient::new(&endpoint, "test-token").unwrap();
        client.set_min_interval(0.0).unwrap();
        client.set_raw_dir(cfg.raw_dir()).unwrap();

        let mut interrupted_state = WritableFetchState::default();
        run_table(
            &cfg,
            &client,
            "shibor",
            &RunOptions::default(),
            &mut interrupted_state,
        )
        .unwrap();
        let product = full_product(&cfg.hive_dir(), "shibor").unwrap();
        assert_eq!(read_parquet(&product).unwrap().num_rows(), 1);
        assert_eq!(file_count(&cfg.raw_dir().join("shibor")), 1);

        let mut recovered_state = WritableFetchState::default();
        run_table(
            &cfg,
            &client,
            "shibor",
            &RunOptions::default(),
            &mut recovered_state,
        )
        .unwrap();
        assert_eq!(read_parquet(&product).unwrap().num_rows(), 1);
        assert_eq!(file_count(&cfg.raw_dir().join("shibor")), 1);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            get_u64(recovered_state.tables.get("shibor").unwrap(), "rows_total"),
            Some(1)
        );
        server.join().unwrap();
    }

    #[test]
    fn tushare_cold_full_empty_response_never_publishes_baseline() {
        let dir = tempfile::tempdir().unwrap();
        let response =
            r#"{"code":0,"msg":null,"data":{"fields":["date","on"],"items":[]}}"#.to_string();
        let (endpoint, calls, server) = spawn_tushare_server(vec![response]);
        let cfg = test_config(dir.path(), &endpoint);
        let client = TushareClient::new(&endpoint, "test-token").unwrap();
        client.set_raw_dir(cfg.raw_dir()).unwrap();
        let mut state = WritableFetchState::default();

        run_target(&cfg, &client, "shibor", &RunOptions::default(), &mut state).unwrap();
        assert!(!full_product(&cfg.hive_dir(), "shibor").unwrap().exists());
        assert!(!cfg.pit_dir().join("shibor").exists());
        assert!(
            FetchState::load(&cfg.state_path()).unwrap().tables["shibor"]
                .contains_key("pending_run")
        );
        assert_eq!(file_count(&cfg.raw_dir().join("shibor")), 1);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        server.join().unwrap();
    }

    #[test]
    fn tushare_full_force_interruption_with_old_state_resumes_durable_run() {
        let dir = tempfile::tempdir().unwrap();
        let revised = shibor_two_row_response();
        let (endpoint, calls, server) =
            spawn_tushare_server(vec![shibor_response("1.2300"), revised.clone(), revised]);
        let cfg = test_config(dir.path(), &endpoint);
        let client = TushareClient::new(&endpoint, "test-token").unwrap();
        client.set_raw_dir(cfg.raw_dir()).unwrap();
        let mut state = WritableFetchState::default();

        run_target(&cfg, &client, "shibor", &RunOptions::default(), &mut state).unwrap();
        assert_eq!(
            get_u64(state.tables.get("shibor").unwrap(), "rows_total"),
            Some(1)
        );

        let force = RunOptions {
            force: true,
            ..Default::default()
        };
        begin_pending_run(state.entry("shibor"), &force);
        state.save(&cfg.state_path()).unwrap();
        run_table(&cfg, &client, "shibor", &force, &mut state).unwrap();
        assert_eq!(
            read_parquet(&full_product(&cfg.hive_dir(), "shibor").unwrap())
                .unwrap()
                .num_rows(),
            2
        );

        let mut recovered = WritableFetchState::load(&cfg.state_path()).unwrap();
        assert_eq!(
            get_u64(recovered.tables.get("shibor").unwrap(), "rows_total"),
            Some(1)
        );
        assert!(recovered.tables["shibor"].contains_key("pending_run"));
        run_target(
            &cfg,
            &client,
            "shibor",
            &RunOptions::default(),
            &mut recovered,
        )
        .unwrap();

        assert_eq!(
            get_u64(recovered.tables.get("shibor").unwrap(), "rows_total"),
            Some(2)
        );
        assert!(!recovered.tables["shibor"].contains_key("pending_run"));
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        server.join().unwrap();
    }

    #[test]
    fn tushare_legacy_group_force_registers_unstarted_tables_before_first_api_call() {
        let names = legacy_fixture_names("universe");
        let baseline_calls = names
            .iter()
            .map(|name| full_calls(lookup(name).unwrap(), "20260828").len())
            .sum::<usize>();
        let stock_basic_calls = full_calls(lookup("stock_basic").unwrap(), "20260828").len();
        let interrupted_calls = stock_basic_calls + 1;
        let resume_calls = baseline_calls - stock_basic_calls;
        let dir = tempfile::tempdir().unwrap();

        let (baseline_endpoint, baseline_server) =
            spawn_all_tables_server(baseline_calls, true, None, None);
        let cfg = test_config(dir.path(), &baseline_endpoint);
        let baseline_client = TushareClient::new(&baseline_endpoint, "test-token").unwrap();
        baseline_client.set_raw_dir(cfg.raw_dir()).unwrap();
        let mut state = WritableFetchState::default();
        run_resolved_targets(
            &cfg,
            &baseline_client,
            names.clone(),
            &RunOptions::default(),
            &mut state,
        )
        .unwrap();
        baseline_server.join().unwrap();
        assert_eq!(baseline_client.real_calls(), baseline_calls as u64);

        let (failure_endpoint, failure_server) =
            spawn_all_tables_server(interrupted_calls, true, Some(interrupted_calls), None);
        let failure_client = TushareClient::new(&failure_endpoint, "test-token").unwrap();
        failure_client.set_raw_dir(cfg.raw_dir()).unwrap();
        let requested = RunOptions {
            force: true,
            incremental: true,
            lookback: 19,
            ..Default::default()
        };
        assert!(
            run_resolved_targets(&cfg, &failure_client, names.clone(), &requested, &mut state)
                .is_err()
        );
        failure_server.join().unwrap();

        let mut recovered = WritableFetchState::load(&cfg.state_path()).unwrap();
        assert!(!recovered.tables["stock_basic"].contains_key("pending_run"));
        for name in names.iter().copied().skip(1) {
            let pending =
                pending_run_options(recovered.tables.get(name).unwrap(), &RunOptions::default())
                    .unwrap();
            assert!(pending.force, "{name} lost force before it started");
            assert!(pending.incremental, "{name} lost incremental mode");
            assert_eq!(pending.lookback, 19, "{name} lost lookback");
        }

        let (resume_endpoint, resume_server) =
            spawn_all_tables_server(resume_calls, true, None, None);
        let resume_client = TushareClient::new(&resume_endpoint, "test-token").unwrap();
        resume_client.set_raw_dir(cfg.raw_dir()).unwrap();
        run_resolved_targets(
            &cfg,
            &resume_client,
            names.clone(),
            &RunOptions::default(),
            &mut recovered,
        )
        .unwrap();
        resume_server.join().unwrap();
        assert_eq!(resume_client.real_calls(), resume_calls as u64);
        for name in names {
            assert!(!recovered.tables[name].contains_key("pending_run"));
        }
    }

    #[test]
    fn tushare_shibor_force_rerun_is_current_view_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let body = shibor_response("1.2300");
        let (endpoint, calls, server) = spawn_tushare_server(vec![body.clone(), body]);
        let cfg = test_config(dir.path(), &endpoint);
        let client = TushareClient::new(&endpoint, "test-token").unwrap();
        client.set_min_interval(0.0).unwrap();
        client.set_raw_dir(cfg.raw_dir()).unwrap();
        let mut state = WritableFetchState::default();

        run_table(&cfg, &client, "shibor", &RunOptions::default(), &mut state).unwrap();
        run_table(
            &cfg,
            &client,
            "shibor",
            &RunOptions {
                force: true,
                ..Default::default()
            },
            &mut state,
        )
        .unwrap();

        let product = full_product(&cfg.hive_dir(), "shibor").unwrap();
        assert_eq!(read_parquet(&product).unwrap().num_rows(), 1);
        assert_eq!(
            get_u64(state.tables.get("shibor").unwrap(), "rows_total"),
            Some(1)
        );
        assert_eq!(file_count(&cfg.raw_dir().join("shibor")), 2);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        server.join().unwrap();
    }

    #[test]
    fn tushare_shibor_raw_only_never_mutates_current_pit_or_state() {
        let dir = tempfile::tempdir().unwrap();
        let (endpoint, calls, server) = spawn_tushare_server(vec![shibor_response("1.2300")]);
        let cfg = test_config(dir.path(), &endpoint);
        let client = TushareClient::new(&endpoint, "test-token").unwrap();
        client.set_min_interval(0.0).unwrap();
        client.set_raw_dir(cfg.raw_dir()).unwrap();
        let product = full_product(&cfg.hive_dir(), "shibor").unwrap();
        write_parquet(
            &product,
            &rows_to_batch(
                vec!["date".into(), "on".into()],
                vec![vec![Value::String("20260814".into()), Value::from(9.0)]],
                None,
            )
            .unwrap(),
        )
        .unwrap();
        let mut state = WritableFetchState::default();

        run_table(
            &cfg,
            &client,
            "shibor",
            &RunOptions {
                raw_only: true,
                ..Default::default()
            },
            &mut state,
        )
        .unwrap();

        let current = read_parquet(&product).unwrap();
        let on = current
            .column_by_name("on")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::Float64Array>()
            .unwrap();
        assert_eq!(current.num_rows(), 1);
        assert_eq!(on.value(0), 9.0);
        assert_eq!(file_count(&cfg.raw_dir().join("shibor")), 1);
        assert_eq!(file_count(&cfg.pit_dir().join("shibor")), 0);
        assert!(state.tables.is_empty());
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        server.join().unwrap();
    }

    #[test]
    fn tushare_raw_archive_failure_aborts_date_runner_before_derived_write() {
        let dir = tempfile::tempdir().unwrap();
        let (endpoint, server) = spawn_all_tables_server(1, true, None, None);
        let cfg = test_config(dir.path(), &endpoint);
        let calendar = rows_to_batch(
            vec!["cal_date".into(), "is_open".into()],
            vec![vec![Value::String("20240820".into()), Value::from(1)]],
            None,
        )
        .unwrap();
        write_parquet(
            &full_product(&cfg.hive_dir(), "trade_cal").unwrap(),
            &calendar,
        )
        .unwrap();

        let occupied = dir.path().join("raw-is-a-file");
        std::fs::write(&occupied, b"not a directory").unwrap();
        let client = TushareClient::new(&endpoint, "test-token").unwrap();
        client.set_raw_dir(occupied).unwrap();
        let mut state = WritableFetchState::default();

        let error =
            run_target(&cfg, &client, "daily", &RunOptions::default(), &mut state).unwrap_err();
        assert!(error.to_string().contains("raw archive error"));
        assert!(!cfg.hive_dir().join("daily").exists());
        assert!(!cfg.pit_dir().join("daily").exists());
        let durable = FetchState::load(&cfg.state_path()).unwrap();
        assert!(durable.tables["daily"].contains_key("pending_run"));
        assert_eq!(client.real_calls(), 1);
        server.join().unwrap();
    }

    #[test]
    fn tushare_index_weight_probe_raw_failure_aborts_before_publication() {
        let dir = tempfile::tempdir().unwrap();
        let (endpoint, server) = spawn_all_tables_server(1, true, Some(1), None);
        let cfg = test_config(dir.path(), &endpoint);
        write_parquet(
            &full_product(&cfg.hive_dir(), "index_basic").unwrap(),
            &rows_to_batch(
                vec!["ts_code".into()],
                vec![
                    vec![Value::String("000000.SH".into())],
                    vec![Value::String("000001.SH".into())],
                ],
                None,
            )
            .unwrap(),
        )
        .unwrap();
        write_parquet(
            &full_product(&cfg.hive_dir(), "trade_cal").unwrap(),
            &rows_to_batch(
                vec!["cal_date".into(), "is_open".into()],
                vec![vec![Value::String("20260814".into()), Value::from(1)]],
                None,
            )
            .unwrap(),
        )
        .unwrap();
        let checkpoint = cfg.save_dir.join("index_weight/000000.SH.parquet");
        write_parquet(
            &checkpoint,
            &rows_to_batch(
                vec!["index_code".into(), "trade_date".into(), "weight".into()],
                vec![vec![
                    Value::String("000000.SH".into()),
                    Value::String("20260814".into()),
                    Value::from(1.0),
                ]],
                None,
            )
            .unwrap(),
        )
        .unwrap();

        let client = TushareClient::new(&endpoint, "test-token").unwrap();
        client.set_raw_dir(cfg.raw_dir()).unwrap();
        let mut state = WritableFetchState::default();
        let error = run_target(
            &cfg,
            &client,
            "index_weight",
            &RunOptions::default(),
            &mut state,
        )
        .unwrap_err();
        assert!(matches!(
            error.downcast_ref::<TushareError>(),
            Some(TushareError::Raw(_))
        ));
        assert!(!error.to_string().contains("test-token"));
        assert!(!cfg.save_dir.join("index_weight/000001.SH.parquet").exists());
        assert!(!cfg.hive_dir().join("index_weight").exists());
        assert!(!cfg.raw_dir().join("index_weight").exists());
        assert!(
            FetchState::load(&cfg.state_path()).unwrap().tables["index_weight"]
                .contains_key("pending_run")
        );
        assert_eq!(client.real_calls(), 1);
        server.join().unwrap();
    }

    #[test]
    fn tushare_raw_only_legacy_manifest_bootstraps_prerequisites_in_memory() {
        const EXPECTED_CALLS: usize = 61;
        let dir = tempfile::tempdir().unwrap();
        let (endpoint, server) = spawn_all_tables_server(EXPECTED_CALLS, false, None, None);
        let cfg = test_config(dir.path(), &endpoint);
        let client = TushareClient::new(&endpoint, "test-token").unwrap();
        client.set_raw_dir(cfg.raw_dir()).unwrap();
        let mut state = WritableFetchState::default();

        run_resolved_targets(
            &cfg,
            &client,
            legacy_fixture_names("all"),
            &RunOptions {
                raw_only: true,
                ..Default::default()
            },
            &mut state,
        )
        .unwrap();

        server.join().unwrap();
        assert_eq!(client.real_calls(), EXPECTED_CALLS as u64);
        assert_eq!(
            std::fs::read_dir(cfg.raw_dir()).unwrap().count(),
            legacy_fixture_names("all")
                .iter()
                .map(|name| lookup(name).unwrap().api_name())
                .collect::<BTreeSet<_>>()
                .len()
        );
        assert!(!cfg.hive_dir().exists());
        assert!(!cfg.pit_dir().exists());
        assert!(!cfg.state_path().exists());
        assert!(state.tables.is_empty());
    }

    #[test]
    fn tushare_raw_only_all_rejects_empty_stock_prerequisite() {
        const STOCK_BASIC_CALLS: usize = 3;
        let dir = tempfile::tempdir().unwrap();
        let (endpoint, server) =
            spawn_all_tables_server(STOCK_BASIC_CALLS, false, None, Some("stock_basic"));
        let cfg = test_config(dir.path(), &endpoint);
        let client = TushareClient::new(&endpoint, "test-token").unwrap();
        client.set_raw_dir(cfg.raw_dir()).unwrap();
        let mut state = WritableFetchState::default();

        let error = run_target(
            &cfg,
            &client,
            "all",
            &RunOptions {
                raw_only: true,
                ..Default::default()
            },
            &mut state,
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("raw-only full response is empty")
        );
        server.join().unwrap();
        assert_eq!(client.real_calls(), STOCK_BASIC_CALLS as u64);
        assert_eq!(file_count(&cfg.raw_dir().join("stock_basic")), 3);
        assert!(!cfg.hive_dir().exists());
        assert!(!cfg.pit_dir().exists());
        assert!(!cfg.state_path().exists());
        assert!(state.tables.is_empty());
    }

    #[test]
    fn tushare_legacy_manifest_full_rerun_is_idempotent() {
        const EXPECTED_CALLS: usize = 73;
        let dir = tempfile::tempdir().unwrap();
        let (endpoint, server) = spawn_all_tables_server(EXPECTED_CALLS, true, None, None);
        let cfg = test_config(dir.path(), &endpoint);
        let client = TushareClient::new(&endpoint, "test-token").unwrap();
        let mut state = WritableFetchState::default();

        run_resolved_targets(
            &cfg,
            &client,
            legacy_fixture_names("all"),
            &RunOptions::default(),
            &mut state,
        )
        .unwrap();
        server.join().unwrap();
        assert_eq!(client.real_calls(), EXPECTED_CALLS as u64);
        for name in legacy_fixture_names("all") {
            assert!(
                state.tables.contains_key(name),
                "{} missing committed state",
                name
            );
            assert!(
                !state.tables[name].contains_key("pending_run"),
                "{} left a pending generation",
                name
            );
        }

        run_resolved_targets(
            &cfg,
            &client,
            legacy_fixture_names("all"),
            &RunOptions::default(),
            &mut state,
        )
        .unwrap();
        assert_eq!(client.real_calls(), EXPECTED_CALLS as u64);
        assert_eq!(
            FetchState::load(&cfg.state_path()).unwrap().tables.len(),
            50
        );
    }

    #[test]
    fn tushare_index_first_empty_observation_does_not_publish_checkpoint() {
        const INDEX_CODES: usize = 6;
        let dir = tempfile::tempdir().unwrap();
        let (endpoint, server) =
            spawn_all_tables_server(INDEX_CODES, true, None, Some("index_dailybasic"));
        let cfg = test_config(dir.path(), &endpoint);
        write_parquet(
            &full_product(&cfg.hive_dir(), "trade_cal").unwrap(),
            &rows_to_batch(
                vec!["cal_date".into(), "is_open".into()],
                vec![vec![Value::String("20260814".into()), Value::from(1)]],
                None,
            )
            .unwrap(),
        )
        .unwrap();
        let client = TushareClient::new(&endpoint, "test-token").unwrap();
        client.set_raw_dir(cfg.raw_dir()).unwrap();
        let mut state = WritableFetchState::default();

        run_target(
            &cfg,
            &client,
            "index_dailybasic",
            &RunOptions::default(),
            &mut state,
        )
        .unwrap();
        server.join().unwrap();
        assert_eq!(client.real_calls(), INDEX_CODES as u64);
        assert!(walkdir_parquet(&cfg.save_dir.join("index_dailybasic")).is_empty());
        assert_eq!(
            std::fs::read_dir(cfg.save_dir.join("index_dailybasic"))
                .unwrap()
                .count(),
            0
        );
        assert!(!cfg.hive_dir().join("index_dailybasic").exists());
        assert!(!cfg.pit_dir().join("index_dailybasic").exists());
        let durable = FetchState::load(&cfg.state_path()).unwrap();
        assert!(durable.tables["index_dailybasic"].contains_key("pending_run"));
        for instance in instances(durable.tables.get("index_dailybasic").unwrap()).values() {
            assert_eq!(
                get_str_list(instance.as_object().unwrap(), "empty_dates"),
                vec!["20260814"]
            );
        }
    }
}
