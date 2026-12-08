//! Tushare Pro HTTP client — wire format ported verbatim from the SDK
//! reference (`/tmp/tushare/tushare/pro/client.py`): `POST <endpoint>`
//! with `{api_name, token, params, fields}`, response
//! `{code, msg, data:{fields, items}}`. Reviewed guardrails preserved:
//! rate limit ~460 calls/min, retry with backoff (61s on minute-level
//! frequency caps), offset duplicate-page guard, per-call dedup.

use anyhow::Result;
use chrono::Utc;
use lz4::EncoderBuilder;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::HashSet;
use std::fmt;
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

fn lock_infallible<T>(lock: &Mutex<T>) -> MutexGuard<'_, T> {
    lock.lock().unwrap_or_else(PoisonError::into_inner) // prod-check: allow-poison-recover
}
use std::time::{Duration, Instant};

use alfars_data::storage::sources::tushare::hive::validate_path_component;

pub const RETRIES: usize = 3;
pub const DEFAULT_SLEEP: f64 = 0.13;

#[derive(Debug, Clone)]
pub enum TushareError {
    Api { code: i64, msg: String },
    DuplicatePage { api: String, params: String },
    Http(String),
    InvalidRequest(String),
    Raw(String),
}

impl fmt::Display for TushareError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TushareError::Api { code, msg } => write!(f, "API error code={code}: {msg}"),
            TushareError::DuplicatePage { api, params } => {
                write!(
                    f,
                    "offset ignored by server (duplicate page) {api} {params}"
                )
            }
            TushareError::Http(msg) => write!(f, "HTTP error: {msg}"),
            TushareError::InvalidRequest(msg) => write!(f, "invalid request: {msg}"),
            TushareError::Raw(msg) => write!(f, "raw archive error: {msg}"),
        }
    }
}

impl std::error::Error for TushareError {}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct TableData {
    pub fields: Vec<String>,
    pub rows: Vec<Vec<Value>>,
}

impl TableData {
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    pub fn dedup(self) -> TableData {
        let mut seen = HashSet::new();
        let mut rows = Vec::with_capacity(self.rows.len());
        for r in self.rows {
            if seen.insert(r.clone()) {
                rows.push(r);
            }
        }
        TableData {
            fields: self.fields,
            rows,
        }
    }

    pub fn concat(frames: Vec<TableData>) -> TableData {
        let fields = frames.first().map(|f| f.fields.clone()).unwrap_or_default();
        let mut rows = Vec::new();
        for f in frames {
            rows.extend(f.rows);
        }
        TableData { fields, rows }.dedup()
    }
}

#[derive(Serialize)]
struct Req<'a> {
    api_name: &'a str,
    token: &'a str,
    params: &'a Map<String, Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    fields: Option<&'a str>,
}

#[derive(Deserialize)]
struct Resp {
    code: i64,
    msg: Option<String>,
    data: Option<RespData>,
}

#[derive(Deserialize)]
struct RespData {
    #[serde(default)]
    fields: Vec<String>,
    #[serde(default)]
    items: Vec<Vec<Value>>,
}

#[derive(Serialize)]
struct RawEnvelope<'a> {
    schema_version: u8,
    observed_at: &'a str,
    api_name: &'a str,
    params: &'a Map<String, Value>,
    fields: Option<&'a str>,
    /// Exact successful HTTP response body, retained as text so numeric
    /// spelling, nulls, field order and source column order remain auditable.
    response_body: &'a str,
}

pub struct TushareClient {
    http: reqwest::blocking::Client,
    endpoint: String,
    token: String,
    last_call: Mutex<Instant>,
    min_interval: Mutex<f64>,
    real_calls: AtomicU64,
    fail_log: Mutex<Option<PathBuf>>,
    raw_dir: Mutex<Option<PathBuf>>,
}

impl TushareClient {
    pub fn new(endpoint: &str, token: &str) -> Result<TushareClient> {
        let http = reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(10))
            .build()
            .map_err(|e| TushareError::Http(e.to_string()))?;
        Ok(TushareClient {
            http,
            endpoint: endpoint.to_string(),
            token: token.to_string(),
            // Seed "last call was an hour ago" so the first call never waits.
            // Windows Instant starts near boot: on a freshly booted machine
            // (uptime < 1h) plain subtraction underflows and panics.
            last_call: Mutex::new(
                Instant::now()
                    .checked_sub(Duration::from_secs(3600))
                    .unwrap_or_else(Instant::now),
            ),
            min_interval: Mutex::new(DEFAULT_SLEEP),
            real_calls: AtomicU64::new(0),
            fail_log: Mutex::new(None),
            raw_dir: Mutex::new(None),
        })
    }

    pub fn set_min_interval(&self, secs: f64) {
        *lock_infallible(&self.min_interval) = secs;
    }

    pub fn min_interval(&self) -> f64 {
        *lock_infallible(&self.min_interval)
    }

    pub fn set_fail_log(&self, path: PathBuf) {
        *lock_infallible(&self.fail_log) = Some(path);
    }

    /// Enable immutable raw-response archival. The token is intentionally not
    /// part of the archived request metadata.
    pub fn set_raw_dir(&self, path: PathBuf) {
        *lock_infallible(&self.raw_dir) = Some(path);
    }

    /// Actual HTTP calls made (including retries) — quota accounting for
    /// report_rc must count retries.
    pub fn real_calls(&self) -> u64 {
        self.real_calls.load(Ordering::Relaxed)
    }

    /// Single call with rate limiting + retry/backoff. Never crashes a long
    /// run: the last attempt's error is returned to the caller, which logs
    /// it and moves on.
    pub fn query(
        &self,
        api: &str,
        params: Map<String, Value>,
        fields: Option<&str>,
    ) -> Result<TableData, TushareError> {
        validate_request(api, &params)?;
        let mut last_err: Option<TushareError> = None;
        for attempt in 0..RETRIES {
            self.rate_limit_sleep()?;
            let body = Req {
                api_name: api,
                token: &self.token,
                params: &params,
                fields,
            };
            let call_id = self.real_calls.fetch_add(1, Ordering::Relaxed) + 1;
            let res = self
                .http
                .post(&self.endpoint)
                .json(&body)
                .send()
                .and_then(|r| r.text());
            match res {
                Ok(text) => {
                    self.reject_token_echo(&text)?;
                    let response: Value = match serde_json::from_str(&text) {
                        Ok(response) => response,
                        Err(e) => {
                            let err = TushareError::Http(format!("invalid JSON response: {e}"));
                            if attempt == RETRIES - 1 {
                                return Err(err);
                            }
                            last_err = Some(err);
                            let wait = 2f64.powi((attempt + 1) as i32);
                            std::thread::sleep(Duration::from_secs_f64(wait));
                            continue;
                        }
                    };
                    let r: Resp = match serde_json::from_value(response) {
                        Ok(response) => response,
                        Err(e) => {
                            let err =
                                TushareError::Http(format!("invalid Tushare response shape: {e}"));
                            if attempt == RETRIES - 1 {
                                return Err(err);
                            }
                            last_err = Some(err);
                            let wait = 2f64.powi((attempt + 1) as i32);
                            std::thread::sleep(Duration::from_secs_f64(wait));
                            continue;
                        }
                    };
                    if r.code != 0 {
                        let msg = r.msg.unwrap_or_default();
                        let err = TushareError::Api {
                            code: r.code,
                            msg: msg.clone(),
                        };
                        if attempt == RETRIES - 1 {
                            return Err(err);
                        }
                        last_err = Some(err);
                        let wait = retry_wait(&msg, attempt);
                        let preview = message_preview(&msg, 80);
                        tracing::warn!(
                            "  [retry] {api} attempt {}: {} -> sleep {wait:.0}s",
                            attempt + 1,
                            preview
                        );
                        std::thread::sleep(Duration::from_secs_f64(wait));
                        continue;
                    }
                    self.archive_raw(api, &params, fields, &text, call_id)?;
                    let data = r.data.unwrap_or(RespData {
                        fields: Vec::new(),
                        items: Vec::new(),
                    });
                    return Ok(TableData {
                        fields: data.fields,
                        rows: data.items,
                    });
                }
                Err(e) => {
                    let message = e.to_string();
                    let err = TushareError::Http(message.clone());
                    if attempt == RETRIES - 1 {
                        return Err(err);
                    }
                    last_err = Some(err);
                    let wait = 2f64.powi((attempt + 1) as i32);
                    let preview = message_preview(&message, 80);
                    tracing::warn!(
                        "  [retry] {api} attempt {}: {} -> sleep {wait:.0}s",
                        attempt + 1,
                        preview
                    );
                    std::thread::sleep(Duration::from_secs_f64(wait));
                }
            }
        }
        Err(last_err
            .unwrap_or_else(|| TushareError::Http("retry loop ended without response".to_string())))
    }

    fn archive_raw(
        &self,
        api: &str,
        params: &Map<String, Value>,
        fields: Option<&str>,
        response_body: &str,
        call_id: u64,
    ) -> Result<(), TushareError> {
        let Some(root) = self
            .raw_dir
            .lock()
            .map_err(|_| TushareError::Raw("raw_dir lock poisoned".to_string()))?
            .clone()
        else {
            return Ok(());
        };
        if validate_path_component("API name", api).is_err()
            || api.is_empty()
            || !api
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
        {
            return Err(TushareError::Raw(format!("unsafe API name {api:?}")));
        }
        self.reject_token_echo(response_body)?;
        let now = Utc::now();
        let observed_at = now.format("%Y%m%dT%H%M%S%fZ").to_string();
        let date = now.format("%Y%m%d").to_string();
        let dir = root.join(api).join(format!("observed_date={date}"));
        std::fs::create_dir_all(&dir)
            .map_err(|e| TushareError::Raw(format!("cannot create {}: {e}", dir.display())))?;
        let file_name = format!("{observed_at}-{call_id:08}.json.lz4");
        let destination = dir.join(&file_name);
        let temporary = dir.join(format!(".{file_name}.tmp-{}", std::process::id()));
        let envelope = RawEnvelope {
            schema_version: 1,
            observed_at: &observed_at,
            api_name: api,
            params,
            fields,
            response_body,
        };
        let result = write_raw_envelope(&temporary, &destination, &envelope);
        if result.is_err() {
            let _ = std::fs::remove_file(&temporary);
        }
        result.map_err(TushareError::Raw)
    }

    fn reject_token_echo(&self, response_body: &str) -> Result<(), TushareError> {
        if !self.token.is_empty() && response_body.contains(&self.token) {
            return Err(TushareError::Raw(
                "response contains the API token; refusing to log, archive, or publish".to_string(),
            ));
        }
        Ok(())
    }

    /// Offset/limit pagination with duplicate-page guard (tushare silently
    /// ignores offset on some endpoints; a repeated first page must never be
    /// written as a complete result).
    pub fn call(
        &self,
        api: &str,
        params: Map<String, Value>,
        fields: Option<&str>,
        page: Option<usize>,
    ) -> Result<TableData, TushareError> {
        let Some(page) = page else {
            return self.query(api, params, fields).map(TableData::dedup);
        };
        let mut frames: Vec<TableData> = Vec::new();
        let mut offset = 0usize;
        loop {
            let mut ps = params.clone();
            ps.insert("limit".to_string(), Value::Number((page as u64).into()));
            ps.insert("offset".to_string(), Value::Number((offset as u64).into()));
            let df = self.query(api, ps, fields)?;
            if offset > 0 && !df.is_empty() && df == frames[0] {
                let params_json = serde_json::to_string(&params).unwrap_or_default();
                let err = TushareError::DuplicatePage {
                    api: api.to_string(),
                    params: params_json.clone(),
                };
                tracing::warn!(
                    "  [warn] {api}: offset {offset} ignored by server (duplicate page)"
                );
                let fail_log = self
                    .fail_log
                    .lock()
                    .map_err(|_| TushareError::Raw("fail_log lock poisoned".to_string()))?
                    .clone();
                if let Some(log) = fail_log {
                    let _ = alfars_data::legacy::research::lake_lock::log_fail(
                        &log,
                        api,
                        &params_json,
                        &err,
                    );
                }
                return Err(err);
            }
            let done = df.len() < page;
            frames.push(df);
            if done {
                break;
            }
            offset += page;
        }
        Ok(TableData::concat(frames))
    }

    fn rate_limit_sleep(&self) -> Result<(), TushareError> {
        let mut last = self
            .last_call
            .lock()
            .map_err(|_| TushareError::Raw("rate-limit last_call lock poisoned".to_string()))?;
        let now = Instant::now();
        let elapsed = now.duration_since(*last).as_secs_f64();
        let min = *self
            .min_interval
            .lock()
            .map_err(|_| TushareError::Raw("rate-limit min_interval lock poisoned".to_string()))?;
        if elapsed < min {
            std::thread::sleep(Duration::from_secs_f64(min - elapsed));
        }
        *last = Instant::now();
        Ok(())
    }
}

fn validate_request(api: &str, params: &Map<String, Value>) -> Result<(), TushareError> {
    if validate_path_component("API name", api).is_err()
        || api.is_empty()
        || !api
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
    {
        return Err(TushareError::InvalidRequest(format!(
            "unsafe API name {api:?}"
        )));
    }
    if contains_sensitive_key(params) {
        return Err(TushareError::InvalidRequest(
            "params must not contain token, api_key, authorization, or secret keys".to_string(),
        ));
    }
    Ok(())
}

fn contains_sensitive_key(map: &Map<String, Value>) -> bool {
    map.iter().any(|(key, value)| {
        let key = key.to_ascii_lowercase();
        matches!(
            key.as_str(),
            "token" | "api_key" | "apikey" | "authorization" | "secret"
        ) || value.as_object().is_some_and(contains_sensitive_key)
            || value.as_array().is_some_and(|values| {
                values
                    .iter()
                    .filter_map(Value::as_object)
                    .any(contains_sensitive_key)
            })
    })
}

fn write_raw_envelope(
    temporary: &Path,
    destination: &Path,
    envelope: &RawEnvelope<'_>,
) -> std::result::Result<(), String> {
    let file = File::create(temporary)
        .map_err(|e| format!("cannot create {}: {e}", temporary.display()))?;
    let mut encoder = EncoderBuilder::new()
        .level(4)
        .build(file)
        .map_err(|e| format!("cannot initialize LZ4 encoder: {e}"))?;
    serde_json::to_writer(&mut encoder, envelope)
        .map_err(|e| format!("cannot encode raw response: {e}"))?;
    encoder
        .flush()
        .map_err(|e| format!("cannot flush raw response: {e}"))?;
    let (file, finish) = encoder.finish();
    finish.map_err(|e| format!("cannot finish raw response: {e}"))?;
    file.sync_all()
        .map_err(|e| format!("cannot sync {}: {e}", temporary.display()))?;
    std::fs::rename(temporary, destination).map_err(|e| {
        format!(
            "cannot publish {} -> {}: {e}",
            temporary.display(),
            destination.display()
        )
    })?;
    sync_parent_directory(destination)
}

/// fsync the directory holding `destination` so the published rename stays
/// durable across a crash. Unix-only: Windows cannot open a directory with
/// `File::open` (`ERROR_ACCESS_DENIED`, os error 5) and has no portable
/// directory-fsync, so this is a no-op there — the archived file itself is
/// still synced before the rename on every platform.
#[cfg(unix)]
fn sync_parent_directory(destination: &Path) -> std::result::Result<(), String> {
    if let Some(parent) = destination.parent() {
        File::open(parent)
            .and_then(|directory| directory.sync_all())
            .map_err(|e| format!("cannot sync {}: {e}", parent.display()))?;
    }
    Ok(())
}

/// No directory fsync off Unix; see the Unix variant.
#[cfg(not(unix))]
fn sync_parent_directory(_destination: &Path) -> std::result::Result<(), String> {
    Ok(())
}

fn message_preview(message: &str, max_chars: usize) -> String {
    message.chars().take(max_chars).collect()
}

/// Backoff: minute-level frequency caps need the full minute window;
/// anything else uses exponential backoff (review-004 §8.3).
pub fn retry_wait(msg: &str, attempt: usize) -> f64 {
    if msg.contains("频率") || msg.contains("超限") {
        61.0
    } else {
        2f64.powi((attempt + 1) as i32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lz4::Decoder;
    use std::io::Read;

    #[test]
    fn tushare_raw_archive_api_component_is_portable() {
        assert!(validate_request("CON", &Map::new()).is_err());
        assert!(validate_request("daily", &Map::new()).is_ok());
    }

    #[test]
    fn tushare_dedup_keeps_first_occurrence() {
        let d = TableData {
            fields: vec!["a".into()],
            rows: vec![
                vec![Value::String("1".into())],
                vec![Value::String("2".into())],
                vec![Value::String("1".into())],
            ],
        };
        let d = d.dedup();
        assert_eq!(d.len(), 2);
    }

    #[test]
    fn tushare_retry_wait_minute_cap() {
        assert_eq!(retry_wait("每分钟频率超限", 0), 61.0);
        assert_eq!(retry_wait("频率过快", 2), 61.0);
        assert_eq!(retry_wait("参数校验失败", 0), 2.0);
        assert_eq!(retry_wait("参数校验失败", 1), 4.0);
    }

    #[test]
    fn tushare_error_preview_is_utf8_safe() {
        let message = "频率超限".repeat(30);
        let preview = message_preview(&message, 80);
        assert_eq!(preview.chars().count(), 80);
        assert!(message.starts_with(&preview));
    }

    #[test]
    fn tushare_request_wire_shape() {
        let mut params = Map::new();
        params.insert("list_status".to_string(), Value::String("L".into()));
        let body = Req {
            api_name: "stock_basic",
            token: "tok",
            params: &params,
            fields: Some("ts_code"),
        };
        let s = serde_json::to_value(&body).unwrap();
        assert_eq!(s["api_name"], "stock_basic");
        assert_eq!(s["token"], "tok");
        assert_eq!(s["params"]["list_status"], "L");
        assert_eq!(s["fields"], "ts_code");
    }

    #[test]
    fn tushare_concat_dedup() {
        let a = TableData {
            fields: vec!["x".into()],
            rows: vec![vec![Value::Null]],
        };
        let b = a.clone();
        let c = TableData::concat(vec![a, b]);
        assert_eq!(c.len(), 1);
    }

    #[test]
    fn tushare_raw_archive_preserves_source_format_and_excludes_token() {
        let dir = tempfile::tempdir().unwrap();
        let client = TushareClient::new("http://unused", "secret-token").unwrap();
        client.set_raw_dir(dir.path().join("raw"));
        let mut params = Map::new();
        params.insert("date".into(), Value::String("20260815".into()));
        let body = r#"{"code":0,"msg":null,"data":{"fields":["date","on"],"items":[["20260815",1.2300],["20260814",null]]}}"#;

        client
            .archive_raw("shibor", &params, None, body, 1)
            .unwrap();

        let date_dir = std::fs::read_dir(dir.path().join("raw/shibor"))
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let raw = std::fs::read_dir(date_dir)
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let mut decoder = Decoder::new(File::open(raw).unwrap()).unwrap();
        let mut text = String::new();
        decoder.read_to_string(&mut text).unwrap();
        let envelope: Value = serde_json::from_str(&text).unwrap();

        assert_eq!(envelope["schema_version"], 1);
        assert_eq!(envelope["api_name"], "shibor");
        assert_eq!(envelope["params"]["date"], "20260815");
        assert_eq!(envelope["response_body"], body);
        assert!(text.contains("1.2300"));
        assert!(!text.contains("secret-token"));
    }

    #[test]
    fn tushare_raw_archive_failure_is_not_silently_ignored() {
        let dir = tempfile::tempdir().unwrap();
        let occupied = dir.path().join("occupied");
        std::fs::write(&occupied, "not a directory").unwrap();
        let client = TushareClient::new("http://unused", "token").unwrap();
        client.set_raw_dir(occupied);
        let error = client
            .archive_raw("shibor", &Map::new(), None, r#"{"code":0}"#, 1)
            .unwrap_err();
        assert!(matches!(error, TushareError::Raw(_)));
    }

    #[test]
    fn tushare_request_rejects_sensitive_params_before_http() {
        let mut params = Map::new();
        params.insert(
            "token".to_string(),
            Value::String("must-not-archive".to_string()),
        );
        let error = validate_request("daily", &params).unwrap_err();
        assert!(matches!(error, TushareError::InvalidRequest(_)));

        let mut nested = Map::new();
        nested.insert(
            "filters".to_string(),
            serde_json::json!({"authorization": "must-not-archive"}),
        );
        assert!(matches!(
            validate_request("daily", &nested).unwrap_err(),
            TushareError::InvalidRequest(_)
        ));
    }

    #[test]
    fn tushare_raw_archive_refuses_response_that_echoes_token() {
        let dir = tempfile::tempdir().unwrap();
        let client = TushareClient::new("http://unused", "secret-token").unwrap();
        client.set_raw_dir(dir.path().join("raw"));
        let error = client
            .archive_raw(
                "daily",
                &Map::new(),
                None,
                r#"{"code":0,"data":{"echo":"secret-token"}}"#,
                1,
            )
            .unwrap_err();
        assert!(matches!(error, TushareError::Raw(_)));
        assert!(!dir.path().join("raw").exists());
    }
}
