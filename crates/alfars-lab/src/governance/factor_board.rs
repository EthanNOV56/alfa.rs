//! Built-in read-only interactive Factor Board HTTP/1.1 server (`AF-113`).
//!
//! Serves a self-contained, zero-CDN, single-page institutional dashboard over
//! persisted [`DeclarativeFactorWarehouse`] artifacts with:
//! - Strict read-only HTTP posture (`GET` and `HEAD` only; all write verbs return `405`).
//! - Hard Train-only OOS firewall (displays locked `<= is_val_max_date` scope; zero date-range
//!   or out-of-sample controls; never reads raw market Parquet or instantiates `AlfarsLab`).
//! - Anti-leaderboard governance (factors are grouped by economic pillar and sorted
//!   alphabetically by `(pillar, display_name, release_id)` — never ranked by IC/Sharpe or
//!   assigned gamified S/A/B badges).
//! - Role-aware presentation (`alpha` 5-axis health strip & medical checkup vs `context`
//!   hygiene & distribution diagnostics with directional IC/return columns strictly hidden).
//! - First-class Falsified Graveyard tab exposing rejected hypotheses and cumulative `M_cum`.

use std::collections::BTreeMap;
use std::fmt;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde::Serialize;

use super::declarative_warehouse::{
    DeclarativeFactorWarehouse, DeclarativeWarehouseError, FactorRole,
};
use crate::error::LabError;

const DEFAULT_HOST: &str = "127.0.0.1";
const DEFAULT_PORT: u16 = 8765;
const MAX_REQUEST_BYTES: usize = 16_384;
const DEFAULT_FACTORS_LIMIT: usize = 200;
const MAX_FACTORS_LIMIT: usize = 1_000;
const MAX_DETAIL_HISTORY_LIMIT: usize = 200;
const MAX_DETAIL_ALIASES_LIMIT: usize = 200;
const MAX_CONCURRENT_CONNECTIONS: usize = 32;
const IO_TIMEOUT: Duration = Duration::from_secs(5);
const WAKE_CONNECT_TIMEOUT: Duration = Duration::from_millis(500);
const CSP_HEADER_VALUE: &str =
    "default-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:";
const METHOD_NOT_ALLOWED_BODY: &str =
    r#"{"error":"Factor Board is strictly read-only; only GET and HEAD are allowed"}"#;

/// Configuration for launching the read-only local [`FactorBoardServer`].
#[derive(Debug, Clone)]
pub struct FactorBoardConfig {
    /// Root directory containing `<asset_class>/` declarative factor warehouse stores.
    pub store_dir: PathBuf,
    /// Bind host (default `"127.0.0.1"`).
    pub host: String,
    /// Bind TCP port (default `8765`; pass `0` to bind an OS-assigned ephemeral port).
    pub port: u16,
    /// Optional default asset class verified at startup and pre-selected in the UI.
    pub default_asset_class: Option<String>,
}

impl Default for FactorBoardConfig {
    fn default() -> Self {
        Self {
            store_dir: PathBuf::new(),
            host: DEFAULT_HOST.to_string(),
            port: DEFAULT_PORT,
            default_asset_class: None,
        }
    }
}

impl FactorBoardConfig {
    /// Create a [`FactorBoardConfig`] for `store_dir` on `127.0.0.1:8765`.
    pub fn new(store_dir: impl Into<PathBuf>) -> Self {
        Self {
            store_dir: store_dir.into(),
            ..Self::default()
        }
    }
}

struct BoardState {
    store_dir: PathBuf,
    default_asset_class: Option<String>,
    warehouses: Mutex<BTreeMap<String, Arc<DeclarativeFactorWarehouse>>>,
}

impl BoardState {
    fn open_verified_warehouse(
        &self,
        asset: &str,
    ) -> Result<Arc<DeclarativeFactorWarehouse>, HttpResponse> {
        if !is_safe_path_segment(asset) {
            return Err(json_error(
                400,
                "Bad Request",
                "invalid asset class identifier",
            ));
        }
        let assets = DeclarativeFactorWarehouse::list_asset_classes(&self.store_dir)
            .map_err(|err| json_error(500, "Internal Server Error", &err.to_string()))?;
        if !assets.iter().any(|candidate| candidate == asset) {
            return Err(json_error(
                404,
                "Not Found",
                &format!("asset class '{asset}' not found in warehouse store"),
            ));
        }

        let cached = {
            let guard = self.warehouses.lock().map_err(|_| {
                json_error(
                    500,
                    "Internal Server Error",
                    "factor board warehouse cache lock poisoned",
                )
            })?;
            guard.get(asset).cloned()
        };

        if let Some(wh) = cached {
            if wh.reload().is_ok() {
                return Ok(wh);
            }
            if let Ok(mut guard) = self.warehouses.lock() {
                drop(guard.remove(asset));
            }
        }

        let fresh = DeclarativeFactorWarehouse::open_readonly(self.store_dir.clone(), asset)
            .map_err(|err| map_warehouse_error_response(&err))?;
        let handle = Arc::new(fresh);
        if let Ok(mut guard) = self.warehouses.lock() {
            drop(guard.insert(asset.to_string(), Arc::clone(&handle)));
        }
        Ok(handle)
    }
}

struct ConnectionGate {
    active: AtomicUsize,
    limit: usize,
}

impl ConnectionGate {
    fn new(limit: usize) -> Self {
        Self {
            active: AtomicUsize::new(0),
            limit,
        }
    }

    fn try_acquire(self: &Arc<Self>) -> Option<ConnectionPermit> {
        let mut current = self.active.load(Ordering::Acquire);
        loop {
            if current >= self.limit {
                return None;
            }
            match self.active.compare_exchange_weak(
                current,
                current.saturating_add(1),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(ConnectionPermit {
                        gate: Arc::clone(self),
                    });
                }
                Err(observed) => current = observed,
            }
        }
    }
}

struct ConnectionPermit {
    gate: Arc<ConnectionGate>,
}

impl Drop for ConnectionPermit {
    fn drop(&mut self) {
        self.gate.active.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Running handle to the local read-only interactive Factor Board HTTP/1.1 server.
///
/// Automatically stops the background listener thread when dropped.
pub struct FactorBoardServer {
    host: String,
    port: u16,
    wake_addr: SocketAddr,
    store_dir: PathBuf,
    stop_flag: Arc<AtomicBool>,
    running: Arc<AtomicBool>,
    accept_thread: Mutex<Option<JoinHandle<()>>>,
}

impl fmt::Debug for FactorBoardServer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FactorBoardServer")
            .field("host", &self.host)
            .field("port", &self.port)
            .field("store_dir", &self.store_dir)
            .field("is_running", &self.is_running())
            .finish()
    }
}

impl FactorBoardServer {
    /// Validate `config`, bind a TCP listener, and start the background read-only HTTP server.
    pub fn start(config: FactorBoardConfig) -> Result<Self, LabError> {
        if config.store_dir.as_os_str().is_empty() || !config.store_dir.is_dir() {
            return Err(LabError::Internal(format!(
                "FactorBoard store_dir does not exist or is not a directory: {}",
                config.store_dir.display()
            )));
        }

        let host = config.host.trim().to_string();
        if host.is_empty() {
            return Err(LabError::Internal(
                "FactorBoard host must be non-empty".to_string(),
            ));
        }

        let mut initial_cache = BTreeMap::new();
        if let Some(ref default_asset) = config.default_asset_class {
            let verified =
                DeclarativeFactorWarehouse::open_readonly(config.store_dir.clone(), default_asset)?;
            drop(initial_cache.insert(default_asset.clone(), Arc::new(verified)));
        }

        let listener = TcpListener::bind((host.as_str(), config.port)).map_err(|err| {
            LabError::Internal(format!(
                "FactorBoard failed to bind {host}:{}: {err}",
                config.port
            ))
        })?;
        let bound_addr = listener.local_addr().map_err(|err| {
            LabError::Internal(format!(
                "FactorBoard failed to inspect local listener address: {err}"
            ))
        })?;
        let bound_port = bound_addr.port();
        let wake_addr = compute_wake_addr(bound_addr);

        let state = Arc::new(BoardState {
            store_dir: config.store_dir.clone(),
            default_asset_class: config.default_asset_class,
            warehouses: Mutex::new(initial_cache),
        });
        let stop_flag = Arc::new(AtomicBool::new(false));
        let running = Arc::new(AtomicBool::new(true));
        let gate = Arc::new(ConnectionGate::new(MAX_CONCURRENT_CONNECTIONS));

        let thread_stop = Arc::clone(&stop_flag);
        let thread_running = Arc::clone(&running);
        let thread_state = Arc::clone(&state);
        let thread_gate = Arc::clone(&gate);

        let handle = thread::Builder::new()
            .name("alfars-factor-board".to_string())
            .spawn(move || {
                accept_loop(
                    listener,
                    thread_state,
                    thread_stop,
                    thread_running,
                    thread_gate,
                );
            })
            .map_err(|err| {
                LabError::Internal(format!("FactorBoard failed to spawn accept thread: {err}"))
            })?;

        Ok(Self {
            host,
            port: bound_port,
            wake_addr,
            store_dir: config.store_dir,
            stop_flag,
            running,
            accept_thread: Mutex::new(Some(handle)),
        })
    }

    /// Configured bind host.
    pub fn host(&self) -> &str {
        &self.host
    }

    /// Actual bound TCP port (resolves OS-assigned port when started with `port: 0`).
    pub fn port(&self) -> u16 {
        self.port
    }

    /// Base HTTP URL of the Factor Board (e.g. `"http://127.0.0.1:8765/"`).
    pub fn url(&self) -> String {
        if self.host.contains(':') {
            format!("http://[{}]:{}/", self.host, self.port)
        } else {
            format!("http://{}:{}/", self.host, self.port)
        }
    }

    /// Warehouse root directory served by this Factor Board instance.
    pub fn store_dir(&self) -> &Path {
        &self.store_dir
    }

    /// Returns `true` while the accept loop is active and has not been stopped.
    pub fn is_running(&self) -> bool {
        !self.stop_flag.load(Ordering::Acquire) && self.running.load(Ordering::Acquire)
    }

    /// Idempotently stop the server, wake the blocking accept thread, and join it cleanly.
    pub fn stop(&self) {
        let already_stopped = self.stop_flag.swap(true, Ordering::AcqRel);
        if !already_stopped
            && let Ok(stream) = TcpStream::connect_timeout(&self.wake_addr, WAKE_CONNECT_TIMEOUT)
        {
            drop(stream);
        }
        if let Ok(mut guard) = self.accept_thread.lock()
            && let Some(handle) = guard.take()
            && handle.join().is_err()
        {
            tracing::debug!("factor board accept thread exited abnormally");
        }
        self.running.store(false, Ordering::Release);
    }
}

impl Drop for FactorBoardServer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn compute_wake_addr(bound: SocketAddr) -> SocketAddr {
    if bound.ip().is_unspecified() {
        match bound {
            SocketAddr::V4(_) => SocketAddr::from(([127, 0, 0, 1], bound.port())),
            SocketAddr::V6(_) => SocketAddr::from(([0, 0, 0, 0, 0, 0, 0, 1], bound.port())),
        }
    } else {
        bound
    }
}

fn accept_loop(
    listener: TcpListener,
    state: Arc<BoardState>,
    stop_flag: Arc<AtomicBool>,
    running: Arc<AtomicBool>,
    gate: Arc<ConnectionGate>,
) {
    for incoming in listener.incoming() {
        if stop_flag.load(Ordering::Acquire) {
            break;
        }
        match incoming {
            Ok(stream) => {
                if stop_flag.load(Ordering::Acquire) {
                    drop(stream);
                    break;
                }
                if let Some(permit) = gate.try_acquire() {
                    let conn_state = Arc::clone(&state);
                    let spawn_res = thread::Builder::new()
                        .name("alfars-factor-board-conn".to_string())
                        .spawn(move || {
                            let _permit = permit;
                            handle_connection(stream, &conn_state);
                        });
                    if let Err(err) = spawn_res {
                        tracing::debug!("factor board failed to spawn connection worker: {err}");
                    }
                } else {
                    write_response(
                        stream,
                        &json_error(
                            503,
                            "Service Unavailable",
                            "too many concurrent connections",
                        ),
                        false,
                    );
                }
            }
            Err(err) => {
                if stop_flag.load(Ordering::Acquire) {
                    break;
                }
                tracing::debug!("factor board accept error: {err}");
                thread::sleep(Duration::from_millis(10));
            }
        }
    }
    running.store(false, Ordering::Release);
}

struct ParsedRequest {
    is_head: bool,
    target: String,
}

struct HttpResponse {
    status_code: u16,
    reason: &'static str,
    content_type: &'static str,
    extra_headers: Vec<(&'static str, &'static str)>,
    body: Vec<u8>,
}

enum ReadRequestOutcome {
    EmptyClose,
    Parsed(ParsedRequest),
    ImmediateResponse {
        response: HttpResponse,
        is_head: bool,
    },
}

fn handle_connection(mut stream: TcpStream, state: &BoardState) {
    if let Err(err) = stream.set_read_timeout(Some(IO_TIMEOUT)) {
        tracing::debug!("factor board set_read_timeout failed: {err}");
    }
    if let Err(err) = stream.set_write_timeout(Some(IO_TIMEOUT)) {
        tracing::debug!("factor board set_write_timeout failed: {err}");
    }

    match read_http_request(&mut stream) {
        ReadRequestOutcome::EmptyClose => {}
        ReadRequestOutcome::ImmediateResponse { response, is_head } => {
            write_response(stream, &response, is_head);
        }
        ReadRequestOutcome::Parsed(req) => {
            let response = route_request(state, &req.target);
            write_response(stream, &response, req.is_head);
        }
    }
}

fn read_http_request(stream: &mut TcpStream) -> ReadRequestOutcome {
    let mut buf = Vec::with_capacity(1_024);
    let mut chunk = [0u8; 1_024];

    loop {
        match stream.read(&mut chunk) {
            Ok(0) => {
                if buf.is_empty() {
                    return ReadRequestOutcome::EmptyClose;
                }
                break;
            }
            Ok(n) => {
                let Some(slice) = chunk.get(..n) else {
                    return ReadRequestOutcome::ImmediateResponse {
                        response: json_error(400, "Bad Request", "malformed request chunk"),
                        is_head: false,
                    };
                };
                buf.extend_from_slice(slice);
                if find_header_end(&buf).is_some() {
                    break;
                }
                if buf.len() > MAX_REQUEST_BYTES {
                    return ReadRequestOutcome::ImmediateResponse {
                        response: json_error(
                            431,
                            "Request Header Fields Too Large",
                            "HTTP request headers exceed 16 KiB limit",
                        ),
                        is_head: false,
                    };
                }
            }
            Err(_) => {
                if buf.is_empty() {
                    return ReadRequestOutcome::EmptyClose;
                }
                return ReadRequestOutcome::ImmediateResponse {
                    response: json_error(408, "Request Timeout", "timed out reading HTTP request"),
                    is_head: false,
                };
            }
        }
    }

    let header_end = find_header_end(&buf).unwrap_or(buf.len());
    let Some(header_bytes) = buf.get(..header_end) else {
        return ReadRequestOutcome::ImmediateResponse {
            response: json_error(400, "Bad Request", "invalid HTTP request headers"),
            is_head: false,
        };
    };
    let Ok(header_str) = std::str::from_utf8(header_bytes) else {
        return ReadRequestOutcome::ImmediateResponse {
            response: json_error(400, "Bad Request", "HTTP request headers must be UTF-8"),
            is_head: false,
        };
    };
    let Some(request_line) = header_str.lines().next() else {
        return ReadRequestOutcome::EmptyClose;
    };

    let mut parts = request_line.split_whitespace();
    let (Some(method), Some(target), Some(version)) = (parts.next(), parts.next(), parts.next())
    else {
        return ReadRequestOutcome::ImmediateResponse {
            response: json_error(400, "Bad Request", "malformed HTTP request line"),
            is_head: false,
        };
    };
    if parts.next().is_some() || !version.starts_with("HTTP/1.") {
        return ReadRequestOutcome::ImmediateResponse {
            response: json_error(400, "Bad Request", "unsupported HTTP request syntax"),
            is_head: false,
        };
    }

    let is_head = match method {
        "GET" => false,
        "HEAD" => true,
        _ => {
            return ReadRequestOutcome::ImmediateResponse {
                response: HttpResponse {
                    status_code: 405,
                    reason: "Method Not Allowed",
                    content_type: "application/json; charset=utf-8",
                    extra_headers: vec![("Allow", "GET, HEAD")],
                    body: METHOD_NOT_ALLOWED_BODY.as_bytes().to_vec(),
                },
                is_head: false,
            };
        }
    };

    ReadRequestOutcome::Parsed(ParsedRequest {
        is_head,
        target: target.to_string(),
    })
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
        return Some(pos);
    }
    buf.windows(2).position(|w| w == b"\n\n")
}

fn write_response(mut stream: TcpStream, resp: &HttpResponse, is_head: bool) {
    let mut header = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nX-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\nCache-Control: no-store\r\nContent-Security-Policy: {}\r\n",
        resp.status_code,
        resp.reason,
        resp.content_type,
        resp.body.len(),
        CSP_HEADER_VALUE,
    );
    for &(name, value) in &resp.extra_headers {
        header.push_str(name);
        header.push_str(": ");
        header.push_str(value);
        header.push_str("\r\n");
    }
    header.push_str("Connection: close\r\n\r\n");

    if let Err(err) = stream.write_all(header.as_bytes()) {
        tracing::debug!("factor board response header write failed: {err}");
        return;
    }
    if !is_head
        && !resp.body.is_empty()
        && let Err(err) = stream.write_all(&resp.body)
    {
        tracing::debug!("factor board response body write failed: {err}");
        return;
    }
    if let Err(err) = stream.flush() {
        tracing::debug!("factor board response flush failed: {err}");
    }
}

fn json_ok<T: Serialize>(payload: &T) -> HttpResponse {
    match serde_json::to_vec(payload) {
        Ok(body) => HttpResponse {
            status_code: 200,
            reason: "OK",
            content_type: "application/json; charset=utf-8",
            extra_headers: Vec::new(),
            body,
        },
        Err(err) => json_error(
            500,
            "Internal Server Error",
            &format!("failed to serialize JSON response: {err}"),
        ),
    }
}

fn json_error(status_code: u16, reason: &'static str, message: &str) -> HttpResponse {
    let body = serde_json::to_vec(&serde_json::json!({ "error": message }))
        .unwrap_or_else(|_| br#"{"error":"internal serialization error"}"#.to_vec());
    HttpResponse {
        status_code,
        reason,
        content_type: "application/json; charset=utf-8",
        extra_headers: Vec::new(),
        body,
    }
}

fn map_warehouse_error_response(err: &DeclarativeWarehouseError) -> HttpResponse {
    let msg = err.to_string();
    match err {
        DeclarativeWarehouseError::NotFound(_) => json_error(404, "Not Found", &msg),
        DeclarativeWarehouseError::InvalidInput(_) => json_error(400, "Bad Request", &msg),
        DeclarativeWarehouseError::ReadOnlyViolation(_) => {
            json_error(405, "Method Not Allowed", &msg)
        }
        DeclarativeWarehouseError::Lookahead(_) | DeclarativeWarehouseError::Storage(_) => {
            json_error(500, "Internal Server Error", &msg)
        }
    }
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn percent_decode(input: &str, plus_as_space: bool) -> Result<String, &'static str> {
    let mut out = Vec::with_capacity(input.len());
    let mut bytes = input.bytes();
    while let Some(b) = bytes.next() {
        match b {
            b'%' => {
                let hi = bytes
                    .next()
                    .and_then(hex_val)
                    .ok_or("malformed percent-encoding in URL")?;
                let lo = bytes
                    .next()
                    .and_then(hex_val)
                    .ok_or("malformed percent-encoding in URL")?;
                out.push((hi << 4) | lo);
            }
            b'+' if plus_as_space => out.push(b' '),
            other => out.push(other),
        }
    }
    String::from_utf8(out).map_err(|_| "invalid UTF-8 sequence in URL")
}

fn is_safe_path_segment(decoded: &str) -> bool {
    !decoded.is_empty()
        && decoded != "."
        && decoded != ".."
        && !decoded.contains("..")
        && !decoded.contains('/')
        && !decoded.contains('\\')
        && !decoded.contains('\0')
}

fn parse_query_params(raw_query: &str) -> Result<BTreeMap<String, String>, &'static str> {
    let mut params = BTreeMap::new();
    if raw_query.is_empty() {
        return Ok(params);
    }
    for pair in raw_query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (raw_k, raw_v) = pair.split_once('=').unwrap_or((pair, ""));
        let key = percent_decode(raw_k, true)?;
        let val = percent_decode(raw_v, true)?;
        drop(params.insert(key, val));
    }
    Ok(params)
}

fn route_request(state: &BoardState, target: &str) -> HttpResponse {
    let (raw_path, raw_query) = target.split_once('?').unwrap_or((target, ""));
    if !raw_path.starts_with('/') {
        return json_error(400, "Bad Request", "request path must start with '/'");
    }

    if raw_path == "/" || raw_path == "/index.html" {
        return HttpResponse {
            status_code: 200,
            reason: "OK",
            content_type: "text/html; charset=utf-8",
            extra_headers: Vec::new(),
            body: FACTOR_BOARD_HTML.as_bytes().to_vec(),
        };
    }

    let query = match parse_query_params(raw_query) {
        Ok(q) => q,
        Err(msg) => return json_error(400, "Bad Request", msg),
    };

    let without_leading = raw_path.strip_prefix('/').unwrap_or(raw_path);
    let trimmed = without_leading.strip_suffix('/').unwrap_or(without_leading);
    let segments: Vec<&str> = trimmed.split('/').collect();

    match segments.as_slice() {
        ["api", "health"] => handle_health(state),
        ["api", "assets"] => handle_assets(state),
        ["api", "assets", raw_asset, "summary"] => {
            let asset = match percent_decode(raw_asset, false) {
                Ok(a) => a,
                Err(msg) => return json_error(400, "Bad Request", msg),
            };
            handle_asset_summary(state, &asset)
        }
        ["api", "assets", raw_asset, "factors"] => {
            let asset = match percent_decode(raw_asset, false) {
                Ok(a) => a,
                Err(msg) => return json_error(400, "Bad Request", msg),
            };
            handle_asset_factors(state, &asset, &query)
        }
        ["api", "assets", raw_asset, "factors", raw_release_id] => {
            let asset = match percent_decode(raw_asset, false) {
                Ok(a) => a,
                Err(msg) => return json_error(400, "Bad Request", msg),
            };
            let release_id = match percent_decode(raw_release_id, false) {
                Ok(r) => r,
                Err(msg) => return json_error(400, "Bad Request", msg),
            };
            if !is_safe_path_segment(&release_id) {
                return json_error(400, "Bad Request", "invalid release_id path segment");
            }
            handle_factor_detail(state, &asset, &release_id)
        }
        ["api", "assets", raw_asset, "corr-matrix"] => {
            let asset = match percent_decode(raw_asset, false) {
                Ok(a) => a,
                Err(msg) => return json_error(400, "Bad Request", msg),
            };
            handle_corr_matrix(state, &asset, &query)
        }
        _ => json_error(404, "Not Found", "endpoint not found"),
    }
}

fn handle_health(state: &BoardState) -> HttpResponse {
    json_ok(&serde_json::json!({
        "status": "ok",
        "read_only": true,
        "store_dir_exists": state.store_dir.is_dir(),
    }))
}

fn handle_assets(state: &BoardState) -> HttpResponse {
    let mut assets = match DeclarativeFactorWarehouse::list_asset_classes(&state.store_dir) {
        Ok(list) => list,
        Err(err) => return json_error(500, "Internal Server Error", &err.to_string()),
    };
    assets.sort();
    assets.dedup();
    let default_asset = state
        .default_asset_class
        .as_ref()
        .filter(|def| assets.iter().any(|a| a == *def))
        .cloned()
        .or_else(|| assets.first().cloned());
    json_ok(&serde_json::json!({
        "assets": assets,
        "default_asset": default_asset,
    }))
}

fn handle_asset_summary(state: &BoardState, asset: &str) -> HttpResponse {
    let wh = match state.open_verified_warehouse(asset) {
        Ok(w) => w,
        Err(resp) => return resp,
    };
    match wh.summary() {
        Ok(summary) => json_ok(&summary),
        Err(err) => map_warehouse_error_response(&err),
    }
}

fn handle_asset_factors(
    state: &BoardState,
    asset: &str,
    query: &BTreeMap<String, String>,
) -> HttpResponse {
    let wh = match state.open_verified_warehouse(asset) {
        Ok(w) => w,
        Err(resp) => return resp,
    };

    let status = query
        .get("status")
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("registered");
    let freshness = query
        .get("freshness")
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("any");
    let family_id = query
        .get("family_id")
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let pillar = query
        .get("pillar")
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "all" && *s != "any");
    let search = query
        .get("search")
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let after_release_id = query
        .get("after_release_id")
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let role = match query
        .get("role")
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "all" && *s != "any")
    {
        Some(raw) => match FactorRole::parse(raw) {
            Ok(parsed) => Some(parsed),
            Err(err) => return json_error(400, "Bad Request", &err.to_string()),
        },
        None => None,
    };

    let tags_vec: Vec<String> = query
        .get("tags")
        .map(|raw| {
            raw.split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let tags_opt = if tags_vec.is_empty() {
        None
    } else {
        Some(tags_vec.as_slice())
    };

    let limit = match query
        .get("limit")
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(raw) => match raw.parse::<usize>() {
            Ok(n) if n > 0 => n.min(MAX_FACTORS_LIMIT),
            _ => {
                return json_error(
                    400,
                    "Bad Request",
                    "query parameter 'limit' must be a positive integer",
                );
            }
        },
        None => DEFAULT_FACTORS_LIMIT,
    };

    let summary = match wh.summary() {
        Ok(s) => s,
        Err(err) => return map_warehouse_error_response(&err),
    };
    let mut page = match wh.list_filtered(
        status,
        freshness,
        family_id,
        tags_opt,
        role,
        pillar,
        search,
        after_release_id,
        limit,
    ) {
        Ok(p) => p,
        Err(err) => return map_warehouse_error_response(&err),
    };

    // Anti-leaderboard governance: always sort deterministically by economic pillar,
    // then display_name, then release_id — NEVER by IC, HAC t, or Sharpe.
    page.records.sort_by(|a, b| {
        let pa = a
            .pillar
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("uncategorized");
        let pb = b
            .pillar
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("uncategorized");
        pa.cmp(pb)
            .then_with(|| a.display_name.cmp(&b.display_name))
            .then_with(|| a.release_id.cmp(&b.release_id))
    });

    json_ok(&serde_json::json!({
        "asset_class": page.asset_class,
        "m_cum": page.m_cum,
        "summary": summary,
        "records": page.records,
        "next_after_release_id": page.next_after_release_id,
    }))
}

fn handle_factor_detail(state: &BoardState, asset: &str, release_id: &str) -> HttpResponse {
    let wh = match state.open_verified_warehouse(asset) {
        Ok(w) => w,
        Err(resp) => return resp,
    };

    let record = match wh.get(release_id) {
        Ok(r) => r,
        Err(err) => return map_warehouse_error_response(&err),
    };
    let history = match wh.history(release_id, None, MAX_DETAIL_HISTORY_LIMIT) {
        Ok(h) => h,
        Err(err) => return map_warehouse_error_response(&err),
    };
    let aliases = match wh.aliases(release_id, None, MAX_DETAIL_ALIASES_LIMIT) {
        Ok(a) => a,
        Err(err) => return map_warehouse_error_response(&err),
    };

    json_ok(&serde_json::json!({
        "record": record,
        "history": history,
        "aliases": aliases,
    }))
}

fn handle_corr_matrix(
    state: &BoardState,
    asset: &str,
    query: &BTreeMap<String, String>,
) -> HttpResponse {
    let wh = match state.open_verified_warehouse(asset) {
        Ok(w) => w,
        Err(resp) => return resp,
    };

    let role = match query.get("role").map(String::as_str).map(str::trim) {
        None => Some(FactorRole::Alpha),
        Some("" | "all" | "any") => None,
        Some(raw) => match FactorRole::parse(raw) {
            Ok(parsed) => Some(parsed),
            Err(err) => return json_error(400, "Bad Request", &err.to_string()),
        },
    };
    let status = query
        .get("status")
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("registered");

    match wh.corr_matrix_with_meta(role, status) {
        Ok(Some(view)) => json_ok(&view),
        Ok(None) => json_ok(&serde_json::json!({ "matrix": null })),
        Err(err) => map_warehouse_error_response(&err),
    }
}

/// Self-contained zero-CDN institutional Factor Board dashboard served at `GET /`.
const FACTOR_BOARD_HTML: &str = include_str!("../../assets/factor_board.html");
