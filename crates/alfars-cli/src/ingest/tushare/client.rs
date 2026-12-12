//! Tushare Pro HTTP client — wire format ported verbatim from the SDK
//! reference (`/tmp/tushare/tushare/pro/client.py`): `POST <endpoint>`
//! with `{api_name, token, params, fields}`, response
//! `{code, msg, data:{fields, items}}`. Reviewed guardrails preserved:
//! rate limit ~460 calls/min, retry with backoff (61s on minute-level
//! frequency caps), offset duplicate-page guard, per-call dedup.

use anyhow::Result;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::HashSet;
use std::fmt;
use std::io::{ErrorKind, Read};
use std::path::Path;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_data::storage::sources::tushare::hive::validate_path_component;
use alfars_persistence::PersistenceError;
use alfars_persistence::atomic::{AtomicWriteOptions, write_with_atomic};
use alfars_persistence::compress::{CompressionLevel, Lz4StreamEncoder};
use alfars_persistence::fs::credential::SecretBytes;

pub(crate) const RETRIES: usize = 3;
pub(crate) const DEFAULT_SLEEP: f64 = 0.13;
pub(crate) const MAX_RESPONSE_BYTES: usize = 64 * 1024 * 1024;
pub(crate) const MAX_PAGES: usize = 10_000;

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
pub(crate) struct TableData {
    pub(crate) fields: Vec<String>,
    pub(crate) rows: Vec<Vec<Value>>,
}

impl TableData {
    pub(crate) fn len(&self) -> usize {
        self.rows.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    pub(crate) fn dedup(self) -> TableData {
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

    pub(crate) fn concat(frames: Vec<TableData>) -> TableData {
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
    token: SecretBytes,
    max_response_bytes: usize,
    max_pages: usize,
    retry_sleep_scale: f64,
    last_call: Mutex<Instant>,
    min_interval: Mutex<f64>,
    real_calls: AtomicU64,
    fail_log: Mutex<Option<PathBuf>>,
    raw_dir: Mutex<Option<PathBuf>>,
}

impl fmt::Debug for TushareClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TushareClient")
            .field("endpoint", &self.endpoint)
            .field("token", &"<redacted>")
            .field("max_response_bytes", &self.max_response_bytes)
            .field("real_calls", &self.real_calls.load(Ordering::Relaxed))
            .finish()
    }
}

impl TushareClient {
    pub fn new(endpoint: &str, token: &str) -> Result<TushareClient> {
        let http = reqwest::blocking::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(10))
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|e| TushareError::Http(e.to_string()))?;
        Ok(TushareClient {
            http,
            endpoint: endpoint.to_string(),
            token: SecretBytes::from_bytes(token.as_bytes().to_vec()),
            max_response_bytes: MAX_RESPONSE_BYTES,
            max_pages: MAX_PAGES,
            retry_sleep_scale: 1.0,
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

    #[cfg(test)]
    pub(crate) fn with_max_response_bytes(mut self, limit: usize) -> Self {
        self.max_response_bytes = limit;
        self
    }

    #[cfg(test)]
    pub(crate) fn with_max_pages(mut self, max_pages: usize) -> Self {
        self.max_pages = max_pages;
        self
    }

    #[cfg(test)]
    pub(crate) fn without_retry_sleep(mut self) -> Self {
        self.retry_sleep_scale = 0.0;
        self
    }

    fn sleep_backoff(&self, secs: f64) {
        let delay = secs * self.retry_sleep_scale;
        if delay > 0.0 {
            std::thread::sleep(Duration::from_secs_f64(delay));
        }
    }

    fn token_str(&self) -> Result<&str, TushareError> {
        std::str::from_utf8(self.token.as_slice())
            .map_err(|_| TushareError::InvalidRequest("API token is not valid UTF-8".to_string()))
    }

    pub(crate) fn set_min_interval(&self, secs: f64) -> Result<(), TushareError> {
        *self.min_interval.lock().map_err(|_| {
            TushareError::Raw("rate-limit min_interval lock poisoned".to_string())
        })? = secs;
        Ok(())
    }

    pub(crate) fn min_interval(&self) -> Result<f64, TushareError> {
        Ok(*self
            .min_interval
            .lock()
            .map_err(|_| TushareError::Raw("rate-limit min_interval lock poisoned".to_string()))?)
    }

    pub fn set_fail_log(&self, path: PathBuf) -> Result<(), TushareError> {
        *self
            .fail_log
            .lock()
            .map_err(|_| TushareError::Raw("fail_log lock poisoned".to_string()))? = Some(path);
        Ok(())
    }

    /// Enable immutable raw-response archival. The token is intentionally not
    /// part of the archived request metadata.
    pub fn set_raw_dir(&self, path: PathBuf) -> Result<(), TushareError> {
        *self
            .raw_dir
            .lock()
            .map_err(|_| TushareError::Raw("raw_dir lock poisoned".to_string()))? = Some(path);
        Ok(())
    }

    /// Actual HTTP calls made (including retries) — quota accounting for
    /// report_rc must count retries.
    pub(crate) fn real_calls(&self) -> u64 {
        self.real_calls.load(Ordering::Relaxed)
    }

    /// Single call with rate limiting + retry/backoff. Never crashes a long
    /// run: the last attempt's error is returned to the caller, which logs
    /// it and moves on.
    pub(crate) fn query(
        &self,
        api: &str,
        params: Map<String, Value>,
        fields: Option<&str>,
    ) -> Result<TableData, TushareError> {
        validate_request(api, &params)?;
        let token = self.token_str()?;
        let mut last_err: Option<TushareError> = None;
        for attempt in 0..RETRIES {
            self.rate_limit_sleep()?;
            let body = Req {
                api_name: api,
                token,
                params: &params,
                fields,
            };
            let call_id = self.real_calls.fetch_add(1, Ordering::Relaxed) + 1;
            let resp = match self.http.post(&self.endpoint).json(&body).send() {
                Ok(resp) => resp,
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
                    self.sleep_backoff(wait);
                    continue;
                }
            };
            let status = resp.status();
            if status.is_redirection() || (status.is_client_error() && status.as_u16() != 429) {
                return Err(TushareError::Http(format!(
                    "HTTP status {} (redirects/client errors not retried)",
                    status.as_u16()
                )));
            }
            if !status.is_success() {
                let message = format!("HTTP status {}", status.as_u16());
                let err = TushareError::Http(message.clone());
                if attempt == RETRIES - 1 {
                    return Err(err);
                }
                last_err = Some(err);
                let wait = 2f64.powi((attempt + 1) as i32);
                tracing::warn!(
                    "  [retry] {api} attempt {}: {} -> sleep {wait:.0}s",
                    attempt + 1,
                    message
                );
                self.sleep_backoff(wait);
                continue;
            }
            let text = read_response_bounded(resp, self.max_response_bytes)?;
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
                    self.sleep_backoff(wait);
                    continue;
                }
            };
            let r: Resp = match serde_json::from_value(response) {
                Ok(response) => response,
                Err(e) => {
                    let err = TushareError::Http(format!("invalid Tushare response shape: {e}"));
                    if attempt == RETRIES - 1 {
                        return Err(err);
                    }
                    last_err = Some(err);
                    let wait = 2f64.powi((attempt + 1) as i32);
                    self.sleep_backoff(wait);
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
                self.sleep_backoff(wait);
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
        let file_name = format!("{observed_at}-{call_id:08}.json.lz4");
        let destination = dir.join(&file_name);
        let envelope = RawEnvelope {
            schema_version: 1,
            observed_at: &observed_at,
            api_name: api,
            params,
            fields,
            response_body,
        };
        write_raw_envelope(&destination, &envelope).map_err(TushareError::Raw)
    }

    fn reject_token_echo(&self, response_body: &str) -> Result<(), TushareError> {
        let token = self.token_str()?;
        if !token.is_empty() && response_body.contains(token) {
            return Err(TushareError::Raw(
                "response contains the API token; refusing to log, archive, or publish".to_string(),
            ));
        }
        Ok(())
    }

    /// Offset/limit pagination with rolling content-hash duplicate/cycle guard
    /// and a hard `max_pages` bound (tushare silently ignores offset or cycles
    /// pages on some endpoints; a repeated page must never be written as a
    /// complete result or loop unboundedly).
    pub(crate) fn call(
        &self,
        api: &str,
        params: Map<String, Value>,
        fields: Option<&str>,
        page: Option<usize>,
    ) -> Result<TableData, TushareError> {
        let Some(page) = page else {
            return self.query(api, params, fields).map(TableData::dedup);
        };
        if page == 0 {
            return Err(TushareError::InvalidRequest(
                "pagination page size must be >= 1".to_string(),
            ));
        }
        let mut frames: Vec<TableData> = Vec::new();
        let mut seen_page_hashes: HashSet<[u8; 32]> = HashSet::new();
        let mut offset = 0usize;
        let mut completed = false;
        for _ in 0..self.max_pages {
            let mut ps = params.clone();
            ps.insert("limit".to_string(), Value::Number((page as u64).into()));
            ps.insert("offset".to_string(), Value::Number((offset as u64).into()));
            let df = self.query(api, ps, fields)?;
            if !df.is_empty() {
                let page_hash = hash_table_page(&df)?;
                if !seen_page_hashes.insert(page_hash) {
                    let params_json = serde_json::to_string(&params).unwrap_or_default();
                    let err = TushareError::DuplicatePage {
                        api: api.to_string(),
                        params: params_json.clone(),
                    };
                    tracing::warn!(
                        "  [warn] {api}: offset {offset} returned duplicate/cycling page"
                    );
                    let fail_log = self
                        .fail_log
                        .lock()
                        .map_err(|_| TushareError::Raw("fail_log lock poisoned".to_string()))?
                        .clone();
                    if let Some(log) = fail_log {
                        let _ =
                            crate::ingest::tushare::state::log_fail(&log, api, &params_json, &err);
                    }
                    return Err(err);
                }
            }
            let done = df.len() < page;
            frames.push(df);
            if done {
                completed = true;
                break;
            }
            offset = offset
                .checked_add(page)
                .ok_or_else(|| TushareError::Http("pagination offset overflow".to_string()))?;
        }
        if !completed {
            return Err(TushareError::Http(format!(
                "{api}: pagination exceeded hard cap of {} pages",
                self.max_pages
            )));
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

fn hash_table_page(df: &TableData) -> Result<[u8; 32], TushareError> {
    let mut sink = Sha256Sink::new();
    serde_json::to_writer(&mut sink, &(&df.fields, &df.rows))
        .map_err(|e| TushareError::Http(format!("failed hashing response page: {e}")))?;
    Ok(sink.finish().1)
}

fn read_response_bounded(
    resp: reqwest::blocking::Response,
    max_bytes: usize,
) -> Result<String, TushareError> {
    let mut limited = resp.take((max_bytes as u64).saturating_add(1));
    let mut bytes = Vec::new();
    let mut chunk = [0u8; 8_192];
    loop {
        match limited.read(&mut chunk) {
            Ok(0) => break,
            Ok(read) => {
                if bytes.len().saturating_add(read) > max_bytes {
                    return Err(TushareError::Http(format!(
                        "response body exceeds {max_bytes}-byte limit"
                    )));
                }
                bytes.extend_from_slice(&chunk[..read]);
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => {
                return Err(TushareError::Http(format!(
                    "failed reading response body: {err}"
                )));
            }
        }
    }
    String::from_utf8(bytes)
        .map_err(|err| TushareError::Http(format!("response body is not valid UTF-8: {err}")))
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
    destination: &Path,
    envelope: &RawEnvelope<'_>,
) -> std::result::Result<(), String> {
    let options = AtomicWriteOptions {
        create_parents: true,
        unix_mode: Some(0o600),
        sync_parent: true,
    };
    write_with_atomic(destination, &options, |file| {
        let mut encoder = Lz4StreamEncoder::new(file, CompressionLevel::Level(4))?;
        serde_json::to_writer(&mut encoder, envelope)
            .map_err(|e| PersistenceError::Io(format!("cannot encode raw response: {e}")))?;
        let _file = encoder.finish()?;
        Ok(())
    })
    .map_err(|e| format!("cannot publish {}: {e}", destination.display()))
}

fn message_preview(message: &str, max_chars: usize) -> String {
    message.chars().take(max_chars).collect()
}

/// Backoff: minute-level frequency caps need the full minute window;
/// anything else uses exponential backoff (review-004 §8.3).
pub(crate) fn retry_wait(msg: &str, attempt: usize) -> f64 {
    if msg.contains("频率") || msg.contains("超限") {
        61.0
    } else {
        2f64.powi((attempt + 1) as i32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alfars_persistence::compress::read_stream_bounded;
    use std::fs::File;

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
        client.set_raw_dir(dir.path().join("raw")).unwrap();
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
        let raw_bytes = read_stream_bounded(File::open(raw).unwrap(), 16 * 1024 * 1024).unwrap();
        let text = String::from_utf8(raw_bytes).unwrap();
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
        client.set_raw_dir(occupied).unwrap();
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
        client.set_raw_dir(dir.path().join("raw")).unwrap();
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

    fn spawn_raw_http_server(
        responses: Vec<String>,
    ) -> (
        String,
        std::sync::Arc<std::sync::atomic::AtomicUsize>,
        std::thread::JoinHandle<()>,
    ) {
        use std::io::{BufRead, BufReader, Write};
        use std::net::TcpListener;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let thread_calls = Arc::clone(&calls);
        let handle = std::thread::spawn(move || {
            for raw_reply in responses {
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
                thread_calls.fetch_add(1, Ordering::SeqCst);
                reader.get_mut().write_all(raw_reply.as_bytes()).unwrap();
                reader.get_mut().flush().unwrap();
            }
        });
        (format!("http://{addr}"), calls, handle)
    }

    #[test]
    fn tushare_client_debug_redacts_secret_token() {
        let client = TushareClient::new("http://unused", "top-secret-token").unwrap();
        let debug = format!("{client:?}");
        assert!(debug.contains("<redacted>"));
        assert!(!debug.contains("top-secret-token"));
    }

    #[test]
    fn tushare_client_refuses_redirects_and_4xx_without_retry() {
        let (endpoint, calls, server) = spawn_raw_http_server(vec![
            "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:1/steal\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                .to_string(),
        ]);
        let client = TushareClient::new(&endpoint, "secret-token")
            .unwrap()
            .without_retry_sleep();
        client.set_min_interval(0.0).unwrap();
        let err = client.query("shibor", Map::new(), None).unwrap_err();
        assert!(
            matches!(err, TushareError::Http(ref msg) if msg.contains("302")),
            "expected HTTP 302 fail-closed error, got {err:?}"
        );
        server.join().unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        let (endpoint403, calls403, server403) = spawn_raw_http_server(vec![
            "HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_string(),
        ]);
        let client403 = TushareClient::new(&endpoint403, "secret-token")
            .unwrap()
            .without_retry_sleep();
        client403.set_min_interval(0.0).unwrap();
        let err403 = client403.query("shibor", Map::new(), None).unwrap_err();
        assert!(
            matches!(err403, TushareError::Http(ref msg) if msg.contains("403")),
            "expected HTTP 403 fail-closed error, got {err403:?}"
        );
        server403.join().unwrap();
        assert_eq!(calls403.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn tushare_client_retries_500_and_fails_closed() {
        let reply =
            "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                .to_string();
        let (endpoint, calls, server) =
            spawn_raw_http_server(vec![reply.clone(), reply.clone(), reply]);
        let client = TushareClient::new(&endpoint, "secret-token")
            .unwrap()
            .without_retry_sleep();
        client.set_min_interval(0.0).unwrap();
        let err = client.query("shibor", Map::new(), None).unwrap_err();
        assert!(
            matches!(err, TushareError::Http(ref msg) if msg.contains("500")),
            "expected HTTP 500 failure, got {err:?}"
        );
        server.join().unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), RETRIES);
    }

    #[test]
    fn tushare_client_rejects_oversize_response_body() {
        let payload = format!(
            "{{\"code\":0,\"msg\":null,\"data\":{{\"fields\":[\"x\"],\"items\":[[\"{}\"]]}}}}",
            "x".repeat(2048)
        );
        let reply = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            payload.len(),
            payload
        );
        let (endpoint, calls, server) = spawn_raw_http_server(vec![reply]);
        let client = TushareClient::new(&endpoint, "secret-token")
            .unwrap()
            .with_max_response_bytes(512)
            .without_retry_sleep();
        client.set_min_interval(0.0).unwrap();
        let err = client.query("shibor", Map::new(), None).unwrap_err();
        assert!(
            matches!(err, TushareError::Http(ref msg) if msg.contains("exceeds 512-byte limit")),
            "expected oversize body failure, got {err:?}"
        );
        server.join().unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn tushare_client_detects_cycling_pages_and_enforces_max_pages_cap() {
        let page_reply = |items: &str| {
            let payload = format!(
                "{{\"code\":0,\"msg\":null,\"data\":{{\"fields\":[\"id\"],\"items\":{items}}}}}"
            );
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                payload.len(),
                payload
            )
        };

        // Cycling pattern: page 0 = [1], page 1 = [2], page 2 = [2] (repeats page 1, NOT page 0).
        let (endpoint, calls, server) = spawn_raw_http_server(vec![
            page_reply("[[1]]"),
            page_reply("[[2]]"),
            page_reply("[[2]]"),
        ]);
        let client = TushareClient::new(&endpoint, "secret-token")
            .unwrap()
            .without_retry_sleep();
        client.set_min_interval(0.0).unwrap();
        let err = client
            .call("shibor", Map::new(), None, Some(1))
            .unwrap_err();
        assert!(matches!(err, TushareError::DuplicatePage { .. }));
        server.join().unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 3);

        // Distinct full pages exceeding max_pages=2 must terminate cleanly.
        let (endpoint_cap, calls_cap, server_cap) =
            spawn_raw_http_server(vec![page_reply("[[10]]"), page_reply("[[20]]")]);
        let client_cap = TushareClient::new(&endpoint_cap, "secret-token")
            .unwrap()
            .with_max_pages(2)
            .without_retry_sleep();
        client_cap.set_min_interval(0.0).unwrap();
        let err_cap = client_cap
            .call("shibor", Map::new(), None, Some(1))
            .unwrap_err();
        assert!(
            matches!(err_cap, TushareError::Http(ref msg) if msg.contains("hard cap of 2 pages")),
            "expected max_pages cap error, got {err_cap:?}"
        );
        server_cap.join().unwrap();
        assert_eq!(calls_cap.load(Ordering::SeqCst), 2);

        // page == 0 fails closed before any HTTP call.
        assert!(matches!(
            client_cap.call("shibor", Map::new(), None, Some(0)),
            Err(TushareError::InvalidRequest(_))
        ));
    }
}
