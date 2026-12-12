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

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::{ErrorKind, Read, Write};
use std::net::{IpAddr, Ipv6Addr, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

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
const WORKER_STOP_POLL: Duration = Duration::from_millis(100);
const OVERLOAD_503_WRITE_TIMEOUT: Duration = Duration::from_millis(250);
const ACCEPT_POLL_INTERVAL: Duration = Duration::from_millis(25);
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
    allowed_hosts: BTreeSet<String>,
    bound_port: u16,
    request_timeout: Duration,
    warehouses: Mutex<BTreeMap<String, Arc<DeclarativeFactorWarehouse>>>,
}

fn cache_poison_500() -> HttpResponse {
    json_error(
        500,
        "Internal Server Error",
        "factor board warehouse cache lock poisoned",
    )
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

        // Prune deleted asset classes and fetch cached handle in a single lock acquisition,
        // failing closed with 500 on mutex poison (Defect #5).
        let cached = {
            let mut guard = self.warehouses.lock().map_err(|_| cache_poison_500())?;
            guard.retain(|key, _| assets.iter().any(|candidate| candidate == key));
            if !assets.iter().any(|candidate| candidate == asset) {
                return Err(json_error(
                    404,
                    "Not Found",
                    &format!("asset class '{asset}' not found in warehouse store"),
                ));
            }
            guard.get(asset).cloned()
        };

        if let Some(wh) = cached {
            if wh.reload().is_ok() {
                return Ok(wh);
            }
            // Arc::ptr_eq CAS eviction: only evict if the map still holds the exact stale Arc.
            let mut guard = self.warehouses.lock().map_err(|_| cache_poison_500())?;
            if guard
                .get(asset)
                .is_some_and(|current| Arc::ptr_eq(current, &wh))
            {
                let _ = guard.remove(asset);
            }
        }

        let fresh = DeclarativeFactorWarehouse::open_readonly(self.store_dir.clone(), asset)
            .map_err(|err| map_warehouse_error_response(&err))?;
        let handle = Arc::new(fresh);
        let mut guard = self.warehouses.lock().map_err(|_| cache_poison_500())?;
        let _ = guard.insert(asset.to_string(), Arc::clone(&handle));
        Ok(handle)
    }
}

struct WorkerSlot {
    done: Arc<AtomicBool>,
    handle: JoinHandle<()>,
}

struct WorkerRegistry {
    slots: Mutex<Vec<WorkerSlot>>,
}

impl WorkerRegistry {
    fn new() -> Self {
        Self {
            slots: Mutex::new(Vec::with_capacity(MAX_CONCURRENT_CONNECTIONS)),
        }
    }

    fn push(&self, done: Arc<AtomicBool>, handle: JoinHandle<()>) {
        match self.slots.lock() {
            Ok(mut guard) => guard.push(WorkerSlot { done, handle }),
            Err(mut poisoned) => poisoned.get_mut().push(WorkerSlot { done, handle }),
        }
    }

    fn reap_finished(&self) {
        let finished: Vec<JoinHandle<()>> = {
            let mut guard = match self.slots.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let mut completed = Vec::new();
            let mut idx = 0;
            while idx < guard.len() {
                if guard
                    .get(idx)
                    .is_some_and(|slot| slot.done.load(Ordering::Acquire))
                {
                    completed.push(guard.swap_remove(idx).handle);
                } else {
                    idx += 1;
                }
            }
            completed
        };
        for handle in finished {
            if handle.join().is_err() {
                tracing::debug!("factor board connection worker exited abnormally");
            }
        }
    }

    fn join_all(&self) {
        let remaining: Vec<WorkerSlot> = {
            let mut guard = match self.slots.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            std::mem::take(&mut *guard)
        };
        for slot in remaining {
            if slot.handle.join().is_err() {
                tracing::debug!("factor board connection worker exited abnormally during stop");
            }
        }
    }
}

struct WorkerDoneGuard(Arc<AtomicBool>);

impl Drop for WorkerDoneGuard {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

struct RunningGuard(Arc<AtomicBool>);

impl Drop for RunningGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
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
/// Automatically stops the background listener thread and joins all active worker
/// threads when dropped.
pub struct FactorBoardServer {
    host: String,
    port: u16,
    wake_addr: SocketAddr,
    store_dir: PathBuf,
    stop_flag: Arc<AtomicBool>,
    running: Arc<AtomicBool>,
    accept_thread: Mutex<Option<JoinHandle<()>>>,
    workers: Arc<WorkerRegistry>,
    shutdown_lock: Mutex<()>,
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
        Self::start_internal(config, IO_TIMEOUT, MAX_CONCURRENT_CONNECTIONS)
    }

    fn start_internal(
        config: FactorBoardConfig,
        request_timeout: Duration,
        max_concurrent_connections: usize,
    ) -> Result<Self, LabError> {
        if config.store_dir.as_os_str().is_empty() || !config.store_dir.is_dir() {
            return Err(LabError::Internal(format!(
                "FactorBoard store_dir does not exist or is not a directory: {}",
                config.store_dir.display()
            )));
        }

        // Normalize bracketed IPv6 literals (e.g. "[::1]" -> "::1") so bind and `url()`
        // always emit single-bracketed `http://[::1]:port/` (Defect #6).
        let raw_host = config.host.trim();
        let host = raw_host
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(raw_host)
            .trim()
            .to_string();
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
        listener.set_nonblocking(true).map_err(|err| {
            LabError::Internal(format!(
                "FactorBoard failed to set nonblocking listener: {err}"
            ))
        })?;
        let bound_addr = listener.local_addr().map_err(|err| {
            LabError::Internal(format!(
                "FactorBoard failed to inspect local listener address: {err}"
            ))
        })?;
        let bound_port = bound_addr.port();
        let wake_addr = compute_wake_addr(bound_addr);
        let allowed_hosts = compute_allowed_hosts(&host, bound_addr);

        let state = Arc::new(BoardState {
            store_dir: config.store_dir.clone(),
            default_asset_class: config.default_asset_class,
            allowed_hosts,
            bound_port,
            request_timeout,
            warehouses: Mutex::new(initial_cache),
        });
        let stop_flag = Arc::new(AtomicBool::new(false));
        let running = Arc::new(AtomicBool::new(true));
        let gate = Arc::new(ConnectionGate::new(max_concurrent_connections.max(1)));
        let workers = Arc::new(WorkerRegistry::new());

        let thread_stop = Arc::clone(&stop_flag);
        let thread_running = Arc::clone(&running);
        let thread_state = Arc::clone(&state);
        let thread_gate = Arc::clone(&gate);
        let thread_workers = Arc::clone(&workers);

        let handle = thread::Builder::new()
            .name("alfars-factor-board".to_string())
            .spawn(move || {
                accept_loop(
                    listener,
                    thread_state,
                    thread_stop,
                    thread_running,
                    thread_gate,
                    thread_workers,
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
            workers,
            shutdown_lock: Mutex::new(()),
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

    /// Idempotently stop the server, join the accept thread, and join all active
    /// connection worker threads cleanly before returning.
    pub fn stop(&self) {
        let _shutdown_guard = match self.shutdown_lock.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let already_stopped = self.stop_flag.swap(true, Ordering::AcqRel);
        if !already_stopped
            && let Ok(stream) = TcpStream::connect_timeout(&self.wake_addr, WAKE_CONNECT_TIMEOUT)
        {
            drop(stream);
        }
        let accept_handle = match self.accept_thread.lock() {
            Ok(mut guard) => guard.take(),
            Err(mut poisoned) => poisoned.get_mut().take(),
        };
        if let Some(handle) = accept_handle
            && handle.join().is_err()
        {
            tracing::debug!("factor board accept thread exited abnormally");
        }
        // Accept thread is now joined: no further workers can be spawned.
        self.workers.join_all();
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

fn compute_allowed_hosts(bare_host: &str, bound_addr: SocketAddr) -> BTreeSet<String> {
    let mut allowed = BTreeSet::new();
    let bare_lower = bare_host.to_ascii_lowercase();
    let config_host = if bare_lower.contains(':') {
        bare_lower
            .parse::<Ipv6Addr>()
            .map_or_else(|_| format!("[{bare_lower}]"), |ip| format!("[{ip}]"))
    } else {
        bare_lower
    };
    let bound_ip_host = match bound_addr.ip() {
        IpAddr::V4(ip) => ip.to_string(),
        IpAddr::V6(ip) => format!("[{ip}]"),
    };

    if bound_addr.ip().is_loopback() {
        allowed.insert("127.0.0.1".to_string());
        allowed.insert("localhost".to_string());
        allowed.insert("[::1]".to_string());
    } else if bound_addr.ip().is_unspecified() {
        allowed.insert("127.0.0.1".to_string());
        allowed.insert("localhost".to_string());
        allowed.insert("[::1]".to_string());
        allowed.insert(config_host);
        allowed.insert(bound_ip_host);
    } else {
        allowed.insert(config_host);
        allowed.insert(bound_ip_host);
    }
    allowed
}

fn accept_loop(
    listener: TcpListener,
    state: Arc<BoardState>,
    stop_flag: Arc<AtomicBool>,
    running: Arc<AtomicBool>,
    gate: Arc<ConnectionGate>,
    workers: Arc<WorkerRegistry>,
) {
    // RAII guard ensures `running` transitions to `false` on every exit path, including unwind.
    let _running_guard = RunningGuard(running);

    loop {
        if stop_flag.load(Ordering::Acquire) {
            break;
        }
        match listener.accept() {
            Ok((stream, _peer)) => {
                // Accepted sockets can inherit O_NONBLOCK from a nonblocking listener on BSD/macOS.
                if let Err(err) = stream.set_nonblocking(false) {
                    tracing::debug!("factor board failed to clear O_NONBLOCK on client: {err}");
                    drop(stream);
                    continue;
                }
                if stop_flag.load(Ordering::Acquire) {
                    drop(stream);
                    break;
                }
                workers.reap_finished();
                if let Some(permit) = gate.try_acquire() {
                    let conn_state = Arc::clone(&state);
                    let worker_stop = Arc::clone(&stop_flag);
                    let done = Arc::new(AtomicBool::new(false));
                    let worker_done = Arc::clone(&done);
                    let spawn_res = thread::Builder::new()
                        .name("alfars-factor-board-conn".to_string())
                        .spawn(move || {
                            let _permit = permit;
                            let _done_guard = WorkerDoneGuard(worker_done);
                            handle_connection(stream, &conn_state, &worker_stop);
                        });
                    match spawn_res {
                        Ok(handle) => workers.push(done, handle),
                        Err(err) => {
                            tracing::debug!(
                                "factor board failed to spawn connection worker: {err}"
                            );
                        }
                    }
                } else {
                    // Defect #2: bounded 250ms write so a stalled peer never deadlocks accept_loop.
                    let _ = stream.set_nodelay(true);
                    write_response_bounded(
                        stream,
                        &json_error(
                            503,
                            "Service Unavailable",
                            "too many concurrent connections",
                        ),
                        false,
                        OVERLOAD_503_WRITE_TIMEOUT,
                        &stop_flag,
                    );
                }
            }
            Err(err) if err.kind() == ErrorKind::WouldBlock => {
                workers.reap_finished();
                thread::sleep(ACCEPT_POLL_INTERVAL);
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => {
                if stop_flag.load(Ordering::Acquire) {
                    break;
                }
                tracing::debug!("factor board accept error: {err}");
                thread::sleep(Duration::from_millis(10));
            }
        }
    }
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

fn handle_connection(mut stream: TcpStream, state: &BoardState, stop_flag: &AtomicBool) {
    match read_http_request(&mut stream, state, stop_flag) {
        ReadRequestOutcome::EmptyClose => {}
        ReadRequestOutcome::ImmediateResponse { response, is_head } => {
            write_response_bounded(stream, &response, is_head, IO_TIMEOUT, stop_flag);
        }
        ReadRequestOutcome::Parsed(req) => {
            let response = route_request(state, &req.target);
            write_response_bounded(stream, &response, req.is_head, IO_TIMEOUT, stop_flag);
        }
    }
}

fn read_http_request(
    stream: &mut TcpStream,
    state: &BoardState,
    stop_flag: &AtomicBool,
) -> ReadRequestOutcome {
    let deadline = Instant::now() + state.request_timeout;
    let mut buf = Vec::with_capacity(1_024);
    let mut chunk = [0u8; 1_024];
    let mut header_end: Option<usize> = None;

    while header_end.is_none() {
        if stop_flag.load(Ordering::Acquire) {
            return ReadRequestOutcome::EmptyClose;
        }
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            return timeout_outcome(&buf);
        };
        if remaining.is_zero() {
            return timeout_outcome(&buf);
        }
        let step_timeout = remaining.min(WORKER_STOP_POLL);
        if let Err(err) = stream.set_read_timeout(Some(step_timeout)) {
            tracing::debug!("factor board set_read_timeout failed: {err}");
        }

        // Exact cap read slice: never read beyond MAX_REQUEST_BYTES + 1 (0-byte overshoot).
        let max_read = chunk
            .len()
            .min((MAX_REQUEST_BYTES + 1).saturating_sub(buf.len()));
        if max_read == 0 {
            return header_too_large_outcome();
        }
        let Some(read_slice) = chunk.get_mut(..max_read) else {
            return header_too_large_outcome();
        };

        match stream.read(read_slice) {
            Ok(0) => {
                if buf.is_empty() {
                    return ReadRequestOutcome::EmptyClose;
                }
                // Premature EOF before `\r\n\r\n` terminator fails closed with 400 (Defect #6).
                return bad_request_outcome("incomplete HTTP request headers");
            }
            Ok(n) => {
                let prev_len = buf.len();
                let Some(slice) = chunk.get(..n) else {
                    return bad_request_outcome("malformed request chunk");
                };
                buf.extend_from_slice(slice);

                // O(N) incremental terminator scan across chunk boundaries (Defect #4).
                let scan_start = prev_len.saturating_sub(3);
                if let Some(tail) = buf.get(scan_start..)
                    && let Some(rel) = find_crlf_header_end(tail)
                {
                    let end_pos = scan_start + rel;
                    if end_pos + 4 > MAX_REQUEST_BYTES {
                        return header_too_large_outcome();
                    }
                    header_end = Some(end_pos);
                    break;
                }
                if buf.len() > MAX_REQUEST_BYTES {
                    return header_too_large_outcome();
                }
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) if matches!(err.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                // Loop head re-evaluates `stop_flag` and monotonic `deadline`.
                continue;
            }
            Err(_) => return ReadRequestOutcome::EmptyClose,
        }
    }

    let Some(end_pos) = header_end else {
        return bad_request_outcome("incomplete HTTP request headers");
    };
    let Some(header_bytes) = buf.get(..end_pos) else {
        return bad_request_outcome("invalid HTTP request headers");
    };
    let Ok(header_str) = std::str::from_utf8(header_bytes) else {
        return bad_request_outcome("HTTP request headers must be UTF-8");
    };

    parse_http_headers(header_str, state)
}

fn timeout_outcome(buf: &[u8]) -> ReadRequestOutcome {
    if buf.is_empty() {
        ReadRequestOutcome::EmptyClose
    } else {
        ReadRequestOutcome::ImmediateResponse {
            response: json_error(408, "Request Timeout", "timed out reading HTTP request"),
            is_head: false,
        }
    }
}

fn bad_request_outcome(message: &str) -> ReadRequestOutcome {
    ReadRequestOutcome::ImmediateResponse {
        response: json_error(400, "Bad Request", message),
        is_head: false,
    }
}

fn header_too_large_outcome() -> ReadRequestOutcome {
    ReadRequestOutcome::ImmediateResponse {
        response: json_error(
            431,
            "Request Header Fields Too Large",
            "HTTP request headers exceed 16 KiB limit",
        ),
        is_head: false,
    }
}

fn is_http_token_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

fn parse_http_headers(header_str: &str, state: &BoardState) -> ReadRequestOutcome {
    let mut lines = header_str.split("\r\n");
    let Some(request_line) = lines.next() else {
        return ReadRequestOutcome::EmptyClose;
    };
    if request_line.is_empty() || request_line.contains('\r') || request_line.contains('\n') {
        return bad_request_outcome("malformed HTTP request line");
    }

    // Strict RFC 9112 single-SP request line: METHOD SP origin-form SP HTTP/1.{0,1}
    let mut parts = request_line.split(' ');
    let (Some(method), Some(target), Some(version), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return bad_request_outcome("malformed HTTP request line");
    };
    if method.is_empty() || !method.bytes().all(is_http_token_byte) {
        return bad_request_outcome("invalid HTTP method token");
    }
    if !target.starts_with('/') || target.bytes().any(|b| b <= 0x20 || b == 0x7f) {
        return bad_request_outcome("invalid HTTP request target");
    }
    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        return bad_request_outcome("unsupported HTTP version");
    }

    let mut host_header: Option<&str> = None;
    for line in lines {
        if line.contains('\r') || line.contains('\n') {
            return bad_request_outcome("bare CR or LF in HTTP header");
        }
        let Some((name, raw_value)) = line.split_once(':') else {
            return bad_request_outcome("malformed HTTP header line");
        };
        if name.is_empty() || !name.bytes().all(is_http_token_byte) {
            return bad_request_outcome("invalid HTTP header field name");
        }
        if name.eq_ignore_ascii_case("host") {
            if host_header.is_some() {
                return bad_request_outcome("duplicate Host header");
            }
            host_header = Some(raw_value);
        }
    }

    // RFC 9112 §3.2 mandatory Host validation + DNS-rebinding allowlist.
    let Some(raw_host) = host_header else {
        return bad_request_outcome("missing Host header");
    };
    let Ok((normalized_host, host_port)) = parse_host_header(raw_host) else {
        return bad_request_outcome("malformed Host header");
    };
    if !state.allowed_hosts.contains(&normalized_host) {
        return ReadRequestOutcome::ImmediateResponse {
            response: json_error(
                403,
                "Forbidden",
                "disallowed Host header (DNS rebinding protection)",
            ),
            is_head: false,
        };
    }
    if let Some(port) = host_port
        && port != state.bound_port
    {
        return ReadRequestOutcome::ImmediateResponse {
            response: json_error(
                403,
                "Forbidden",
                "disallowed Host port (DNS rebinding protection)",
            ),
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

fn parse_strict_port(raw_port: &str) -> Result<u16, ()> {
    if raw_port.is_empty() || !raw_port.bytes().all(|b| b.is_ascii_digit()) {
        return Err(());
    }
    raw_port.parse::<u16>().map_err(|_| ())
}

fn parse_host_header(raw_value: &str) -> Result<(String, Option<u16>), ()> {
    let trimmed = raw_value.trim_matches([' ', '\t']);
    if trimmed.is_empty()
        || trimmed
            .bytes()
            .any(|b| b <= 0x20 || b == 0x7f || matches!(b, b'/' | b'@' | b'\\'))
    {
        return Err(());
    }
    if let Some(rest) = trimmed.strip_prefix('[') {
        let Some((ip_str, after_bracket)) = rest.split_once(']') else {
            return Err(());
        };
        let ip = ip_str.parse::<Ipv6Addr>().map_err(|_| ())?;
        let port = if after_bracket.is_empty() {
            None
        } else if let Some(port_str) = after_bracket.strip_prefix(':') {
            Some(parse_strict_port(port_str)?)
        } else {
            return Err(());
        };
        return Ok((format!("[{ip}]"), port));
    }

    let (host_part, port) = if let Some((h, p)) = trimmed.split_once(':') {
        if p.contains(':') {
            return Err(());
        }
        (h, Some(parse_strict_port(p)?))
    } else {
        (trimmed, None)
    };
    if host_part.is_empty()
        || !host_part
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-')
    {
        return Err(());
    }
    let normalized = host_part
        .strip_suffix('.')
        .unwrap_or(host_part)
        .to_ascii_lowercase();
    if normalized.is_empty() {
        return Err(());
    }
    Ok((normalized, port))
}

fn find_crlf_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn write_all_bounded(
    stream: &mut TcpStream,
    mut data: &[u8],
    deadline: Instant,
    stop_flag: &AtomicBool,
) -> std::io::Result<()> {
    while !data.is_empty() {
        if stop_flag.load(Ordering::Acquire) {
            return Err(std::io::Error::new(
                ErrorKind::Interrupted,
                "factor board stopping during response write",
            ));
        }
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            return Err(std::io::Error::new(
                ErrorKind::TimedOut,
                "factor board response write deadline exceeded",
            ));
        };
        if remaining.is_zero() {
            return Err(std::io::Error::new(
                ErrorKind::TimedOut,
                "factor board response write deadline exceeded",
            ));
        }
        let _ = stream.set_write_timeout(Some(remaining.min(WORKER_STOP_POLL)));
        match stream.write(data) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    ErrorKind::WriteZero,
                    "peer closed connection during response write",
                ));
            }
            Ok(n) => {
                let Some(rest) = data.get(n..) else {
                    return Ok(());
                };
                data = rest;
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) if matches!(err.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                continue;
            }
            Err(err) => return Err(err),
        }
    }
    Ok(())
}

fn write_response_bounded(
    mut stream: TcpStream,
    resp: &HttpResponse,
    is_head: bool,
    timeout: Duration,
    stop_flag: &AtomicBool,
) {
    let deadline = Instant::now() + timeout;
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

    if let Err(err) = write_all_bounded(&mut stream, header.as_bytes(), deadline, stop_flag) {
        tracing::debug!("factor board response header write failed: {err}");
        return;
    }
    if !is_head
        && !resp.body.is_empty()
        && let Err(err) = write_all_bounded(&mut stream, &resp.body, deadline, stop_flag)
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
    match state.warehouses.lock() {
        Ok(mut guard) => guard.retain(|key, _| assets.iter().any(|candidate| candidate == key)),
        Err(_) => return cache_poison_500(),
    }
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

    // Single-snapshot atomic read guarantees consistent summary & records (Defect #5).
    let (summary, mut page) = match wh.summary_and_list_filtered(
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
        Ok(pair) => pair,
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

    // Single-snapshot atomic read guarantees coherent (record, history, aliases) (Defect #5).
    let (record, history, aliases) = match wh.detail_snapshot(
        release_id,
        MAX_DETAIL_HISTORY_LIMIT,
        MAX_DETAIL_ALIASES_LIMIT,
    ) {
        Ok(snapshot) => snapshot,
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::Shutdown;
    use std::sync::Barrier;

    fn send_raw_http(addr: (&str, u16), raw_request: &[u8]) -> (u16, String) {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        stream
            .set_write_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        stream.write_all(raw_request).unwrap();
        stream.flush().unwrap();
        let mut resp = Vec::new();
        let _ = stream.read_to_end(&mut resp);
        let text = String::from_utf8_lossy(&resp).into_owned();
        let status = text
            .lines()
            .next()
            .and_then(|l| l.split(' ').nth(1))
            .and_then(|code| code.parse::<u16>().ok())
            .unwrap_or(0);
        (status, text)
    }

    #[test]
    fn http_security_host_rebinding_eof_oversize_and_malformed_syntax() {
        let dir = tempfile::tempdir().unwrap();
        let server = FactorBoardServer::start(FactorBoardConfig {
            store_dir: dir.path().to_path_buf(),
            host: "127.0.0.1".to_string(),
            port: 0,
            default_asset_class: None,
        })
        .unwrap();
        let port = server.port();

        // Allowed loopback Host variants -> 200 OK.
        for valid_host in [
            format!("127.0.0.1:{port}"),
            format!("localhost:{port}"),
            format!("[::1]:{port}"),
            "127.0.0.1".to_string(),
            "LOCALHOST".to_string(),
        ] {
            let req = format!("GET /api/health HTTP/1.1\r\nHost: {valid_host}\r\n\r\n");
            let (status, _) = send_raw_http(("127.0.0.1", port), req.as_bytes());
            assert_eq!(status, 200, "allowed host {valid_host} must succeed");
        }

        // Foreign Host (DNS rebinding) & wrong port -> 403 Forbidden.
        for bad_host in [
            format!("evil.example:{port}"),
            format!("127.0.0.1.attacker.test:{port}"),
            format!("127.0.0.1:{}", port.wrapping_add(1).max(1)),
        ] {
            let req = format!("GET /api/health HTTP/1.1\r\nHost: {bad_host}\r\n\r\n");
            let (status, _) = send_raw_http(("127.0.0.1", port), req.as_bytes());
            assert_eq!(status, 403, "disallowed host {bad_host} must return 403");
        }

        // Missing Host -> 400 Bad Request.
        let (status, _) = send_raw_http(("127.0.0.1", port), b"GET /api/health HTTP/1.1\r\n\r\n");
        assert_eq!(status, 400);

        // Duplicate Host -> 400 Bad Request.
        let dup_host = format!(
            "GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nHost: localhost:{port}\r\n\r\n"
        );
        let (status, _) = send_raw_http(("127.0.0.1", port), dup_host.as_bytes());
        assert_eq!(status, 400);

        // Malformed request line (tab delimiter, HTTP/1.9, absolute-URI target) -> 400.
        for bad_req in [
            format!("GET\t/api/health\tHTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n"),
            format!("GET /api/health HTTP/1.9\r\nHost: 127.0.0.1:{port}\r\n\r\n"),
            format!(
                "GET http://127.0.0.1:{port}/api/health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n"
            ),
            format!("GET /api/health HTTP/1.1\nHost: 127.0.0.1:{port}\r\n\r\n"),
        ] {
            let (status, _) = send_raw_http(("127.0.0.1", port), bad_req.as_bytes());
            assert_eq!(status, 400, "malformed request {bad_req:?} must return 400");
        }

        // Premature EOF without `\r\n\r\n` -> 400 Bad Request.
        {
            let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let partial = format!("GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n");
            stream.write_all(partial.as_bytes()).unwrap();
            stream.shutdown(Shutdown::Write).unwrap();
            let mut resp = Vec::new();
            let _ = stream.read_to_end(&mut resp);
            let first_line = String::from_utf8_lossy(&resp)
                .lines()
                .next()
                .unwrap_or("")
                .to_string();
            assert!(
                first_line.contains(" 400 "),
                "premature EOF must return 400, got: {first_line:?}"
            );
        }

        // Exact boundary: 16_384-byte request succeeds (200), 16_385-byte request fails (431).
        let prefix = format!("GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nX-Pad: ");
        let suffix = "\r\n\r\n";
        let exact_pad_len = MAX_REQUEST_BYTES - prefix.len() - suffix.len();
        let exact_req = format!("{prefix}{}{suffix}", "a".repeat(exact_pad_len));
        assert_eq!(exact_req.len(), MAX_REQUEST_BYTES);
        let (status, _) = send_raw_http(("127.0.0.1", port), exact_req.as_bytes());
        assert_eq!(status, 200, "exact 16_384-byte request must succeed");

        let over_req = format!("{prefix}{}{suffix}", "a".repeat(exact_pad_len + 1));
        assert_eq!(over_req.len(), MAX_REQUEST_BYTES + 1);
        let (status, _) = send_raw_http(("127.0.0.1", port), over_req.as_bytes());
        assert_eq!(status, 431, "16_385-byte request must return 431");

        server.stop();
        assert!(!server.is_running());
    }

    #[test]
    fn slowloris_absolute_deadline_rejects_trickling_client_with_408() {
        assert_eq!(IO_TIMEOUT, Duration::from_secs(5));
        let dir = tempfile::tempdir().unwrap();
        let server = FactorBoardServer::start_internal(
            FactorBoardConfig {
                store_dir: dir.path().to_path_buf(),
                host: "127.0.0.1".to_string(),
                port: 0,
                default_asset_class: None,
            },
            Duration::from_millis(350),
            MAX_CONCURRENT_CONNECTIONS,
        )
        .unwrap();
        let port = server.port();

        let started = Instant::now();
        let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        // Trickle 1 byte every 60ms (faster than WORKER_STOP_POLL=100ms, slower than completion).
        let trickle = b"GET /api/health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Slow: ";
        for &byte in trickle {
            if stream.write_all(&[byte]).is_err() {
                break;
            }
            let _ = stream.flush();
            if started.elapsed() > Duration::from_millis(550) {
                break;
            }
            thread::sleep(Duration::from_millis(60));
        }
        let mut resp = Vec::new();
        let _ = stream.read_to_end(&mut resp);
        let elapsed = started.elapsed();
        let text = String::from_utf8_lossy(&resp);
        assert!(
            text.starts_with("HTTP/1.1 408 "),
            "trickling Slowloris client must receive 408, got: {text:?}"
        );
        assert!(
            elapsed < Duration::from_secs(2),
            "Slowloris connection must terminate near deadline, took {elapsed:?}"
        );
        server.stop();
    }

    #[test]
    fn concurrent_requests_saturation_503_and_clean_worker_join_on_stop() {
        let dir = tempfile::tempdir().unwrap();
        // Small connection limit (4) makes saturation deterministic without heavy socket load.
        let server = FactorBoardServer::start_internal(
            FactorBoardConfig {
                store_dir: dir.path().to_path_buf(),
                host: "127.0.0.1".to_string(),
                port: 0,
                default_asset_class: None,
            },
            Duration::from_secs(5),
            4,
        )
        .unwrap();
        let port = server.port();

        // 1. Concurrent burst of valid requests completes cleanly.
        let n_clients = 12usize;
        let barrier = Arc::new(Barrier::new(n_clients));
        let mut handles = Vec::with_capacity(n_clients);
        for _ in 0..n_clients {
            let barrier = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                barrier.wait();
                let req = format!("GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n");
                let (status, _) = send_raw_http(("127.0.0.1", port), req.as_bytes());
                assert!(matches!(status, 200 | 503));
            }));
        }
        for h in handles {
            h.join().unwrap();
        }

        // 2. Hold all 4 permits with idle open sockets; 5th client receives 503 promptly.
        let mut held_sockets = Vec::new();
        for _ in 0..4 {
            let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
            s.write_all(b"GET /").unwrap();
            s.flush().unwrap();
            held_sockets.push(s);
        }
        // Wait briefly for accept_loop to hand all 4 sockets to workers.
        thread::sleep(Duration::from_millis(80));
        let req = format!("GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n");
        let (status, _) = send_raw_http(("127.0.0.1", port), req.as_bytes());
        assert_eq!(status, 503, "5th concurrent client must receive 503");

        // 3. Call stop() WHILE all 4 slow connections are still held open:
        //    must cleanly signal workers, join every handle within <1s, and release the listener.
        let stop_started = Instant::now();
        server.stop();
        let stop_elapsed = stop_started.elapsed();
        assert!(!server.is_running());
        assert!(
            stop_elapsed < Duration::from_secs(1),
            "stop() with active slow workers must finish promptly, took {stop_elapsed:?}"
        );
        drop(held_sockets);
        assert!(TcpStream::connect(("127.0.0.1", port)).is_err());
    }

    #[test]
    fn ipv6_url_normalization_avoids_double_brackets() {
        let dir = tempfile::tempdir().unwrap();
        // Test bracketed and bare IPv6 host normalization if IPv6 loopback is available.
        for host_input in ["::1", "[::1]"] {
            if let Ok(server) = FactorBoardServer::start(FactorBoardConfig {
                store_dir: dir.path().to_path_buf(),
                host: host_input.to_string(),
                port: 0,
                default_asset_class: None,
            }) {
                assert_eq!(server.host(), "::1");
                assert_eq!(server.url(), format!("http://[::1]:{}/", server.port()));
                let req = format!(
                    "GET /api/health HTTP/1.1\r\nHost: [::1]:{}\r\n\r\n",
                    server.port()
                );
                let (status, _) = send_raw_http(("::1", server.port()), req.as_bytes());
                assert_eq!(status, 200);
                server.stop();
            }
        }
    }

    #[test]
    fn cache_evicts_deleted_assets_and_fails_closed_500_on_lock_poison() {
        use super::super::declarative_warehouse::{
            DeclarativeCandidateInput, DeclarativeWarehouseConfig,
        };

        let dir = tempfile::tempdir().unwrap();
        let store_dir = dir.path().join("wh_store");
        std::fs::create_dir_all(&store_dir).unwrap();
        let wh = DeclarativeFactorWarehouse::new(DeclarativeWarehouseConfig {
            store_dir: store_dir.clone(),
            asset_class: "ephemeral_asset".to_string(),
            ..Default::default()
        })
        .unwrap();
        // Persist factor_warehouse_v1.json on disk via a metadata reservation.
        let cand: DeclarativeCandidateInput = serde_json::from_value(serde_json::json!({
            "name": "cache_eviction_probe",
            "expression": "cs_rank(close)",
            "universe": null,
            "direction": "long",
            "role": "context",
            "pillar": "liquidity",
            "hypothesis": "synthetic cache eviction probe",
            "tags": ["probe"],
            "market": "ephemeral_asset",
            "supersedes": null,
            "revision_reason": null,
            "truncation_max_diff": null,
            "paper_vs_live_gap": null,
            "max_peer_corr": null,
        }))
        .unwrap();
        let _ = wh.reserve(&cand).unwrap();

        let state = BoardState {
            store_dir: store_dir.clone(),
            default_asset_class: None,
            allowed_hosts: BTreeSet::from(["127.0.0.1".to_string()]),
            bound_port: 8765,
            request_timeout: IO_TIMEOUT,
            warehouses: Mutex::new(BTreeMap::new()),
        };

        // Populate cache for existing asset class.
        let opened = state.open_verified_warehouse("ephemeral_asset");
        assert!(opened.is_ok());
        assert!(
            state
                .warehouses
                .lock()
                .unwrap()
                .contains_key("ephemeral_asset")
        );

        // Delete asset class directory from disk; next lookup returns 404 AND evicts stale Arc.
        std::fs::remove_dir_all(store_dir.join("ephemeral_asset")).unwrap();
        let err_resp = state
            .open_verified_warehouse("ephemeral_asset")
            .err()
            .unwrap();
        assert_eq!(err_resp.status_code, 404);
        assert!(
            !state
                .warehouses
                .lock()
                .unwrap()
                .contains_key("ephemeral_asset"),
            "404 lookup must evict stale cached warehouse handle"
        );

        // Poison the warehouses mutex and assert fail-closed 500 Internal Server Error.
        let poisoned_state = Arc::new(state);
        let poison_clone = Arc::clone(&poisoned_state);
        let _ = thread::spawn(move || {
            let _guard = poison_clone.warehouses.lock().unwrap();
            panic!("intentional test poison");
        })
        .join();
        let resp = handle_assets(&poisoned_state);
        assert_eq!(resp.status_code, 500);
    }
}
