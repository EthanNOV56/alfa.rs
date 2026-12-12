//! Bounded loopback HTTP/1.1 projection for distributed research workers
//! (Depth-4 module, ADR-021; `http ⊥ worker`, zero direct `sha2` / `zeroize`).

use std::collections::BTreeMap;
use std::io::{self, Cursor, ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration as StdDuration, Instant};

use serde::Serialize;
use serde::de::DeserializeOwned;

use alfars_contracts::domain_ids::distributed::{
    DistributedResearchErrorCode, ResearchTaskId, ResearchWorkerSessionId,
};
use alfars_core::codec::json::{JsonLimits, deserialize_json_bounded};
use alfars_lab::{AlfarsLab, LabError};
use alfars_persistence::fs::credential::SecretBytes;

use crate::coordinator::DistributedResearchCoordinator;
use crate::error::{distributed_error as wire_error, sha256_bytes};
use crate::transfer::{ResearchTransferBlobDescriptor, ResearchTransferMediaType};
use crate::types::{
    DistributedResearchErrorBody, ResearchBlobLeaseAuthorization, ResearchTaskCheckpointRequest,
    ResearchTaskCommitRequest, ResearchTaskLease, ResearchWorkerDeclaration,
    ResearchWorkerLeaseRequest,
};

const HEADER_BUFFER_BYTES: usize = 4_608;
const HEADER_READ_CHUNK_BYTES: usize = 1_024;
const START_LINE_BYTES: usize = 512;
const HEADER_SECTION_BYTES: usize = 4_096;
const MAX_HEADER_FIELDS: usize = 16;
const MAX_HEADER_NAME_BYTES: usize = 64;
const MAX_HEADER_VALUE_BYTES: usize = 512;
const REGISTER_BODY_BYTES: usize = 65_536;
const LEASE_BODY_BYTES: usize = 4_096;
const TASK_BODY_BYTES: usize = 16_777_216;
const ERROR_DETAIL_BYTES: usize = 4_096;
const MAX_IN_FLIGHT_CONNECTIONS: NonZeroUsize = NonZeroUsize::MIN.saturating_add(63);
const HEAD_DEADLINE: StdDuration = StdDuration::from_secs(5);
const ERROR_WRITE_DEADLINE: StdDuration = StdDuration::from_secs(5);
const JSON_DEADLINE: StdDuration = StdDuration::from_secs(30);
const BLOB_DEADLINE: StdDuration = StdDuration::from_secs(100);
const SATURATION_WRITE_TIMEOUT: StdDuration = StdDuration::from_millis(250);
const GRACEFUL_CLOSE_TIMEOUT: StdDuration = StdDuration::from_millis(50);
const GRACEFUL_CLOSE_DRAIN_BYTES: usize = 65_536;
const ACCEPT_POLL_INTERVAL: StdDuration = StdDuration::from_millis(10);
const STOP_POLL_INTERVAL: StdDuration = StdDuration::from_millis(100);
const SATURATED_503_BODY: &[u8] = br#"{"format_version":1,"code":"coordinator_unavailable","detail":"coordinator connection limit saturated"}"#;

const JSON_HEADERS: &[&str] = &["authorization", "content-length", "content-type", "host"];
const BLOB_GET_HEADERS: &[&str] = &[
    "authorization",
    "content-length",
    "host",
    "x-alfars-coordinator-generation",
    "x-alfars-fencing-epoch",
    "x-alfars-format-version",
    "x-alfars-task-fingerprint",
    "x-alfars-worker-session-id",
];
const BLOB_PUT_HEADERS: &[&str] = &[
    "authorization",
    "content-length",
    "content-type",
    "host",
    "x-alfars-coordinator-generation",
    "x-alfars-fencing-epoch",
    "x-alfars-format-version",
    "x-alfars-media-type",
    "x-alfars-sha256",
    "x-alfars-task-fingerprint",
    "x-alfars-worker-session-id",
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Route {
    RegisterWorker,
    LeaseTasks,
    RenewTask,
    CheckpointTask,
    CommitTask,
    TaskStatus,
    GetBlob,
    PutBlob,
}

impl Route {
    fn spec(self) -> (usize, &'static [&'static str], Option<&'static str>) {
        match self {
            Self::RegisterWorker => (REGISTER_BODY_BYTES, JSON_HEADERS, Some("application/json")),
            Self::LeaseTasks => (LEASE_BODY_BYTES, JSON_HEADERS, Some("application/json")),
            Self::RenewTask | Self::CheckpointTask | Self::CommitTask | Self::TaskStatus => {
                (TASK_BODY_BYTES, JSON_HEADERS, Some("application/json"))
            }
            Self::GetBlob => (0, BLOB_GET_HEADERS, None),
            Self::PutBlob => (
                usize::MAX,
                BLOB_PUT_HEADERS,
                Some("application/octet-stream"),
            ),
        }
    }
}

fn match_route(method: &str, path: &str) -> Option<Route> {
    match (method, path) {
        ("POST", "/v1/workers/register") => Some(Route::RegisterWorker),
        ("POST", "/v1/tasks/lease") => Some(Route::LeaseTasks),
        ("POST", "/v1/tasks/renew") => Some(Route::RenewTask),
        ("POST", "/v1/tasks/checkpoint") => Some(Route::CheckpointTask),
        ("POST", "/v1/tasks/commit") => Some(Route::CommitTask),
        ("POST", "/v1/tasks/status") => Some(Route::TaskStatus),
        ("GET", p) if blob_parts(p).is_some() => Some(Route::GetBlob),
        ("PUT", p) if blob_parts(p).is_some() => Some(Route::PutBlob),
        _ => None,
    }
}

struct Request {
    route: Route,
    path: String,
    headers: RequestHeaders,
    content_length: usize,
    body_prefix: Vec<u8>,
    body: Vec<u8>,
}

#[derive(Default)]
struct RequestHeaders {
    headers: BTreeMap<String, String>,
    authorization: Option<SecretBytes>,
}

impl RequestHeaders {
    fn len(&self) -> usize {
        self.headers.len() + usize::from(self.authorization.is_some())
    }

    fn contains_key(&self, key: &str) -> bool {
        if key == "authorization" {
            self.authorization.is_some()
        } else {
            self.headers.contains_key(key)
        }
    }

    fn get(&self, key: &str) -> Option<&str> {
        self.headers.get(key).map(String::as_str)
    }

    fn authorization_token(&self) -> Option<&[u8]> {
        self.authorization.as_ref().map(SecretBytes::as_slice)
    }

    fn insert_header(&mut self, lower: String, value: &str) {
        self.headers.insert(lower, value.to_string());
    }

    fn insert_authorization_token(&mut self, token: &[u8]) {
        self.authorization = Some(SecretBytes::from_bytes(token.to_vec()));
    }
}

struct ConnectionAdmission {
    in_flight: AtomicUsize,
    maximum: NonZeroUsize,
}

impl ConnectionAdmission {
    fn new(maximum: NonZeroUsize) -> Self {
        Self {
            in_flight: AtomicUsize::new(0),
            maximum,
        }
    }

    fn try_acquire(self: &Arc<Self>) -> Option<ConnectionPermit> {
        let cap = self.maximum.get();
        self.in_flight
            .try_update(Ordering::AcqRel, Ordering::Acquire, |current| {
                (current < cap).then_some(current + 1)
            })
            .ok()
            .map(|_| ConnectionPermit {
                admission: Arc::clone(self),
            })
    }

    #[cfg(test)]
    fn in_flight(&self) -> usize {
        self.in_flight.load(Ordering::Acquire)
    }
}

struct ConnectionPermit {
    admission: Arc<ConnectionAdmission>,
}

impl Drop for ConnectionPermit {
    fn drop(&mut self) {
        let previous = self.admission.in_flight.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(previous > 0, "connection permit underflow");
    }
}

fn spawn_with_permit<F>(permit: ConnectionPermit, handler: F) -> io::Result<JoinHandle<()>>
where
    F: FnOnce() + Send + 'static,
{
    std::thread::Builder::new()
        .name("alfars-research-http".to_string())
        .spawn(move || {
            let permit_guard = permit;
            handler();
            drop(permit_guard);
        })
}

fn invalid_req(detail: impl Into<String>) -> LabError {
    wire_error(DistributedResearchErrorCode::InvalidRequest, detail)
}

fn limit_err(detail: impl Into<String>) -> LabError {
    wire_error(DistributedResearchErrorCode::ResourceLimit, detail)
}

fn error_status(code: DistributedResearchErrorCode) -> u16 {
    match code {
        DistributedResearchErrorCode::InvalidRequest
        | DistributedResearchErrorCode::UnsupportedVersion
        | DistributedResearchErrorCode::UnsupportedCapability
        | DistributedResearchErrorCode::ScopeMismatch => 400,
        DistributedResearchErrorCode::AuthenticationFailed => 401,
        DistributedResearchErrorCode::NotFound => 404,
        DistributedResearchErrorCode::Integrity
        | DistributedResearchErrorCode::AuthorityBindingMismatch
        | DistributedResearchErrorCode::LeaseExpired
        | DistributedResearchErrorCode::StaleSession
        | DistributedResearchErrorCode::StaleGeneration
        | DistributedResearchErrorCode::StaleFence
        | DistributedResearchErrorCode::InvalidResult
        | DistributedResearchErrorCode::NondeterministicResult
        | DistributedResearchErrorCode::Conflict => 409,
        DistributedResearchErrorCode::ResourceLimit => 413,
        DistributedResearchErrorCode::AuthorityBusy
        | DistributedResearchErrorCode::CoordinatorUnavailable
        | DistributedResearchErrorCode::Internal => 503,
    }
}

fn bounded_detail(mut detail: String) -> String {
    if detail.len() <= ERROR_DETAIL_BYTES {
        return detail;
    }
    let mut boundary = ERROR_DETAIL_BYTES;
    while !detail.is_char_boundary(boundary) {
        boundary -= 1;
    }
    detail.truncate(boundary);
    detail
}

fn distributed_parts(error: LabError) -> (DistributedResearchErrorCode, String) {
    match error {
        LabError::DistributedResearch { code, detail } => (code, bounded_detail(detail)),
        other => (
            DistributedResearchErrorCode::Internal,
            bounded_detail(format!("distributed handler failed: {other}")),
        ),
    }
}

fn next_io_timeout(
    deadline: Instant,
    stop: Option<&AtomicBool>,
    label: &str,
) -> io::Result<StdDuration> {
    if stop.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err(io::Error::new(
            ErrorKind::ConnectionAborted,
            "coordinator shutting down",
        ));
    }
    let remaining = deadline
        .checked_duration_since(Instant::now())
        .filter(|d| !d.is_zero())
        .ok_or_else(|| {
            io::Error::new(
                ErrorKind::TimedOut,
                format!("cumulative HTTP {label} deadline exceeded"),
            )
        })?;
    Ok(if stop.is_some() {
        remaining.min(STOP_POLL_INTERVAL)
    } else {
        remaining
    })
}

struct DeadlineReader<'a> {
    stream: &'a mut TcpStream,
    deadline: Instant,
    stop: &'a AtomicBool,
}

impl<'a> DeadlineReader<'a> {
    fn new(stream: &'a mut TcpStream, deadline: Instant, stop: &'a AtomicBool) -> Self {
        Self {
            stream,
            deadline,
            stop,
        }
    }
}

impl Read for DeadlineReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        loop {
            let step = next_io_timeout(self.deadline, Some(self.stop), "read")?;
            self.stream.set_read_timeout(Some(step))?;
            match self.stream.read(buf) {
                Ok(n) => return Ok(n),
                Err(error)
                    if matches!(
                        error.kind(),
                        ErrorKind::Interrupted | ErrorKind::WouldBlock | ErrorKind::TimedOut
                    ) => {}
                Err(error) => return Err(error),
            }
        }
    }
}

fn write_all_deadline(
    stream: &mut TcpStream,
    mut bytes: &[u8],
    deadline: Instant,
    stop: Option<&AtomicBool>,
) -> io::Result<()> {
    while !bytes.is_empty() {
        let step = next_io_timeout(deadline, stop, "write")?;
        stream.set_write_timeout(Some(step))?;
        match stream.write(bytes) {
            Ok(0) => {
                return Err(io::Error::new(
                    ErrorKind::WriteZero,
                    "failed to write whole HTTP response buffer",
                ));
            }
            Ok(written) => bytes = &bytes[written..],
            Err(error)
                if matches!(
                    error.kind(),
                    ErrorKind::Interrupted | ErrorKind::WouldBlock | ErrorKind::TimedOut
                ) => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

fn flush_deadline(
    stream: &mut TcpStream,
    deadline: Instant,
    stop: Option<&AtomicBool>,
) -> io::Result<()> {
    loop {
        let step = next_io_timeout(deadline, stop, "flush")?;
        stream.set_write_timeout(Some(step))?;
        match stream.flush() {
            Ok(()) => return Ok(()),
            Err(error)
                if matches!(
                    error.kind(),
                    ErrorKind::Interrupted | ErrorKind::WouldBlock | ErrorKind::TimedOut
                ) => {}
            Err(error) => return Err(error),
        }
    }
}

fn format_response_head(
    status: u16,
    content_type: &str,
    headers: &[(&str, &str)],
    content_length: u64,
) -> Vec<u8> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        409 => "Conflict",
        413 => "Payload Too Large",
        _ => "Service Unavailable",
    };
    let mut head = format!(
        "HTTP/1.1 {status} {reason}\r\nConnection: close\r\nContent-Length: {content_length}\r\nContent-Type: {content_type}\r\n"
    );
    for (name, value) in headers {
        head.push_str(name);
        head.push_str(": ");
        head.push_str(value);
        head.push_str("\r\n");
    }
    head.push_str("\r\n");
    head.into_bytes()
}

fn write_response_deadline(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    headers: &[(&str, &str)],
    body: &[u8],
    deadline: Instant,
    stop: Option<&AtomicBool>,
) -> io::Result<()> {
    let head = format_response_head(status, content_type, headers, body.len() as u64);
    write_all_deadline(stream, &head, deadline, stop)?;
    write_all_deadline(stream, body, deadline, stop)?;
    flush_deadline(stream, deadline, stop)
}

fn write_stream_response(
    stream: &mut TcpStream,
    descriptor: &ResearchTransferBlobDescriptor,
    file: &mut impl Read,
    deadline: Instant,
    stop: &AtomicBool,
    headers_sent: &mut bool,
) -> Result<(), LabError> {
    let extra = [
        ("X-Alfars-SHA256", descriptor.sha256.as_str()),
        ("X-Alfars-Media-Type", descriptor.media_type.as_str()),
    ];
    let head = format_response_head(200, "application/octet-stream", &extra, descriptor.byte_len);
    let unavailable = |stage: &'static str| {
        move |error: io::Error| {
            wire_error(
                DistributedResearchErrorCode::CoordinatorUnavailable,
                format!("blob response {stage} failed: {error}"),
            )
        }
    };
    *headers_sent = true;
    write_all_deadline(stream, &head, deadline, Some(stop)).map_err(unavailable("header"))?;
    let mut remaining = descriptor.byte_len;
    let mut buffer = [0u8; 65_536];
    while remaining != 0 {
        let maximum = usize::try_from(remaining.min(buffer.len() as u64))
            .map_err(|_| limit_err("blob response chunk exceeds host width"))?;
        let read = loop {
            match file.read(&mut buffer[..maximum]) {
                Ok(n) => break n,
                Err(error) if error.kind() == ErrorKind::Interrupted => continue,
                Err(error) => {
                    return Err(wire_error(
                        DistributedResearchErrorCode::Integrity,
                        format!("blob response read failed: {error}"),
                    ));
                }
            }
        };
        if read == 0 {
            return Err(wire_error(
                DistributedResearchErrorCode::Integrity,
                "blob response ended before its declared length",
            ));
        }
        write_all_deadline(stream, &buffer[..read], deadline, Some(stop))
            .map_err(unavailable("write"))?;
        remaining -= read as u64;
    }
    flush_deadline(stream, deadline, Some(stop)).map_err(unavailable("flush"))
}

fn encode_json<T: Serialize>(value: &T) -> Result<Vec<u8>, LabError> {
    serde_json::to_vec(value).map_err(|error| {
        wire_error(
            DistributedResearchErrorCode::Internal,
            format!("response encoding failed: {error}"),
        )
    })
}

fn write_json_bytes(
    stream: &mut TcpStream,
    body: &[u8],
    deadline: Instant,
    stop: &AtomicBool,
) -> Result<(), LabError> {
    write_response_deadline(
        stream,
        200,
        "application/json",
        &[],
        body,
        deadline,
        Some(stop),
    )
    .map_err(|error| {
        wire_error(
            DistributedResearchErrorCode::CoordinatorUnavailable,
            format!("response write failed: {error}"),
        )
    })
}

/// RFC 7230 §6.6 graceful close: send FIN before closing and drain a bounded
/// amount of unread request bytes so Linux does not emit TCP RST wiping out
/// the just-flushed HTTP/1.1 error response.
fn graceful_close_after_error(stream: &mut TcpStream, drain_timeout: Option<StdDuration>) {
    let _ = stream.shutdown(std::net::Shutdown::Write);
    let mut drained = 0usize;
    let mut scratch = [0u8; 4_096];
    match drain_timeout {
        Some(timeout) => {
            let drain_deadline = Instant::now() + timeout;
            while drained < GRACEFUL_CLOSE_DRAIN_BYTES {
                let Some(remaining) = drain_deadline
                    .checked_duration_since(Instant::now())
                    .filter(|d| !d.is_zero())
                else {
                    break;
                };
                if stream.set_read_timeout(Some(remaining)).is_err() {
                    break;
                }
                match stream.read(&mut scratch) {
                    Ok(0) => break,
                    Ok(n) => drained = drained.saturating_add(n),
                    Err(error) if error.kind() == ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
        }
        None if stream.set_nonblocking(true).is_ok() => {
            while drained < GRACEFUL_CLOSE_DRAIN_BYTES {
                match stream.read(&mut scratch) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => drained = drained.saturating_add(n),
                }
            }
        }
        None => {}
    }
}

fn write_error(stream: &mut TcpStream, error: LabError, deadline: Instant, stop: &AtomicBool) {
    let (code, detail) = distributed_parts(error);
    let body = serde_json::to_vec(&DistributedResearchErrorBody {
        format_version: 1,
        code,
        detail,
    })
    .unwrap_or_else(|_| {
        b"{\"format_version\":1,\"code\":\"internal\",\"detail\":\"error encoding failed\"}"
            .to_vec()
    });
    let now = Instant::now();
    let bounded_deadline = now
        + deadline
            .saturating_duration_since(now)
            .min(ERROR_WRITE_DEADLINE);
    let _ = write_response_deadline(
        stream,
        error_status(code),
        "application/json",
        &[],
        &body,
        bounded_deadline,
        Some(stop),
    );
    let drain_timeout = (!stop.load(Ordering::Acquire)).then_some(GRACEFUL_CLOSE_TIMEOUT);
    graceful_close_after_error(stream, drain_timeout);
}

fn write_saturated_503(mut stream: TcpStream) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_nodelay(true);
    let deadline = Instant::now() + SATURATION_WRITE_TIMEOUT;
    let _ = write_response_deadline(
        &mut stream,
        503,
        "application/json",
        &[],
        SATURATED_503_BODY,
        deadline,
        None,
    );
    graceful_close_after_error(&mut stream, None);
}

fn read_request_head(
    stream: &mut TcpStream,
    head_deadline: Instant,
    stop: &AtomicBool,
) -> Result<Request, LabError> {
    let mut reader = DeadlineReader::new(stream, head_deadline, stop);
    read_request_head_from(&mut reader)
}

fn read_request_head_from(stream: &mut impl Read) -> Result<Request, LabError> {
    let mut raw = Vec::new();
    raw.try_reserve_exact(HEADER_BUFFER_BYTES)
        .map_err(|_| limit_err("HTTP header reservation failed"))?;
    raw.resize(HEADER_BUFFER_BYTES, 0);
    let mut header = SecretBytes::from_bytes(raw);
    let mut header_len = 0usize;
    let end = loop {
        let remaining_cap = HEADER_BUFFER_BYTES - header_len;
        if remaining_cap == 0 {
            return Err(limit_err("HTTP header exceeds the fixed pre-parser buffer"));
        }
        let to_read = HEADER_READ_CHUNK_BYTES.min(remaining_cap);
        let read = match stream.read(&mut header.as_mut_slice()[header_len..header_len + to_read]) {
            Ok(0) => return Err(invalid_req("HTTP request ended before its header")),
            Ok(n) => n,
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            Err(error) => return Err(invalid_req(format!("HTTP header read failed: {error}"))),
        };
        let prev_len = header_len;
        header_len += read;
        let scan_start = prev_len.saturating_sub(3);
        if let Some(rel) = header.as_slice()[scan_start..header_len]
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
        {
            break scan_start + rel + 4;
        }
    };
    let text = std::str::from_utf8(&header.as_slice()[..end])
        .map_err(|_| invalid_req("HTTP header is not UTF-8 ASCII"))?;
    let mut lines = text[..text.len() - 4].split("\r\n");
    let start = lines
        .next()
        .ok_or_else(|| invalid_req("HTTP start line is absent"))?;
    if start.len() > START_LINE_BYTES || !start.is_ascii() {
        return Err(limit_err("HTTP start line exceeds its bound"));
    }
    let mut start_parts = start.split(' ');
    let method = start_parts.next().unwrap_or_default();
    let path = start_parts.next().unwrap_or_default();
    let version = start_parts.next().unwrap_or_default();
    if start_parts.next().is_some()
        || !matches!(method, "GET" | "PUT" | "POST")
        || !path.starts_with('/')
        || version != "HTTP/1.1"
    {
        return Err(invalid_req("unsupported HTTP start line"));
    }
    let mut headers = RequestHeaders::default();
    let mut serialized_headers = 2usize;
    for line in lines {
        serialized_headers = serialized_headers
            .checked_add(line.len() + 2)
            .ok_or_else(|| limit_err("HTTP header length overflow"))?;
        if headers.len() == MAX_HEADER_FIELDS || serialized_headers > HEADER_SECTION_BYTES {
            return Err(limit_err("HTTP header section exceeds its bound"));
        }
        let (name, value) = line
            .split_once(':')
            .ok_or_else(|| invalid_req("malformed HTTP header"))?;
        let value = value
            .strip_prefix(' ')
            .ok_or_else(|| invalid_req("HTTP header requires one separator space"))?;
        if name.is_empty()
            || name.len() > MAX_HEADER_NAME_BYTES
            || value.len() > MAX_HEADER_VALUE_BYTES
            || !name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
        {
            return Err(invalid_req("HTTP header violates the closed ASCII grammar"));
        }
        if name.eq_ignore_ascii_case("authorization") {
            if headers.contains_key("authorization") {
                return Err(invalid_req("duplicate HTTP header"));
            }
            let raw_bytes = value.as_bytes();
            if raw_bytes.len() != 50
                || &raw_bytes[..7] != b"Bearer "
                || !raw_bytes[7..]
                    .iter()
                    .all(|&byte| (0x21..=0x7e).contains(&byte))
            {
                return Err(wire_error(
                    DistributedResearchErrorCode::AuthenticationFailed,
                    "Authorization violates closed printable ASCII Bearer grammar",
                ));
            }
            headers.insert_authorization_token(&raw_bytes[7..]);
            continue;
        }
        if !value.bytes().all(|byte| (0x21..=0x7e).contains(&byte)) {
            return Err(invalid_req("HTTP header violates the closed ASCII grammar"));
        }
        let lower = name.to_ascii_lowercase();
        if headers.contains_key(&lower) {
            return Err(invalid_req("duplicate HTTP header"));
        }
        headers.insert_header(lower, value);
    }
    let route = match_route(method, path).ok_or_else(|| {
        wire_error(
            DistributedResearchErrorCode::NotFound,
            "unknown distributed research endpoint",
        )
    })?;
    let content_length = headers
        .get("content-length")
        .and_then(|value| value.parse::<usize>().ok())
        .ok_or_else(|| invalid_req("Content-Length is missing or invalid"))?;
    let (body_cap, _, _) = route.spec();
    if content_length > body_cap {
        return Err(limit_err("HTTP body exceeds its endpoint cap"));
    }
    let body_prefix = header.as_slice()[end..header_len].to_vec();
    if body_prefix.len() > content_length {
        return Err(invalid_req(
            "HTTP request contains trailing bytes past Content-Length",
        ));
    }
    Ok(Request {
        route,
        path: path.to_string(),
        headers,
        content_length,
        body_prefix,
        body: Vec::new(),
    })
}

fn read_request_body(
    stream: &mut TcpStream,
    request: &mut Request,
    deadline: Instant,
    stop: &AtomicBool,
) -> Result<(), LabError> {
    request
        .body
        .try_reserve_exact(request.content_length)
        .map_err(|_| {
            wire_error(
                DistributedResearchErrorCode::ResourceLimit,
                "HTTP body reservation failed",
            )
        })?;
    let prefix_len = request.body_prefix.len();
    request.body.extend_from_slice(&request.body_prefix);
    request.body_prefix.clear();
    if prefix_len == request.content_length {
        return Ok(());
    }
    request.body.resize(request.content_length, 0);
    let mut reader = DeadlineReader::new(stream, deadline, stop);
    reader
        .read_exact(&mut request.body[prefix_len..])
        .map_err(|error| {
            wire_error(
                DistributedResearchErrorCode::InvalidRequest,
                format!("HTTP body read failed: {error}"),
            )
        })
}

fn require_headers(request: &Request, expected: &[&str]) -> Result<(), LabError> {
    if request.headers.len() != expected.len()
        || expected
            .iter()
            .any(|name| !request.headers.contains_key(name))
    {
        return Err(wire_error(
            DistributedResearchErrorCode::InvalidRequest,
            "HTTP header roster differs from the endpoint allowlist",
        ));
    }
    Ok(())
}

fn credential_sha256_bytes(request: &Request) -> Result<[u8; 32], LabError> {
    let token = request.headers.authorization_token().ok_or_else(|| {
        wire_error(
            DistributedResearchErrorCode::AuthenticationFailed,
            "Authorization is required",
        )
    })?;
    if token.len() != 43 || !token.iter().all(|&byte| (0x21..=0x7e).contains(&byte)) {
        return Err(wire_error(
            DistributedResearchErrorCode::AuthenticationFailed,
            "Authorization is invalid",
        ));
    }
    sha256_bytes(token)
}

fn decode_json<T>(body: &[u8], maximum: usize) -> Result<T, LabError>
where
    T: DeserializeOwned + Serialize,
{
    let decoded =
        deserialize_json_bounded::<T>(body, JsonLimits::new(maximum, 128)).map_err(|error| {
            wire_error(
                DistributedResearchErrorCode::InvalidRequest,
                format!("bounded JSON owner decode failed: {error}"),
            )
        })?;
    if serde_json::to_vec(&decoded).ok().as_deref() != Some(body) {
        return Err(wire_error(
            DistributedResearchErrorCode::InvalidRequest,
            "JSON body is not canonical",
        ));
    }
    Ok(decoded)
}

fn header_str<'a>(request: &'a Request, key: &str, detail: &str) -> Result<&'a str, LabError> {
    request
        .headers
        .get(key)
        .ok_or_else(|| wire_error(DistributedResearchErrorCode::InvalidRequest, detail))
}

fn header_parsed<T: std::str::FromStr>(
    request: &Request,
    key: &str,
    detail: &str,
) -> Result<T, LabError> {
    request
        .headers
        .get(key)
        .and_then(|value| value.parse().ok())
        .ok_or_else(|| wire_error(DistributedResearchErrorCode::InvalidRequest, detail))
}

fn lease_authorization(
    request: &Request,
    task_id: &str,
) -> Result<ResearchBlobLeaseAuthorization, LabError> {
    Ok(ResearchBlobLeaseAuthorization {
        format_version: header_parsed(
            request,
            "x-alfars-format-version",
            "invalid format-version header",
        )?,
        task_id: ResearchTaskId::parse(task_id.to_string())?,
        task_fingerprint: header_str(
            request,
            "x-alfars-task-fingerprint",
            "missing task fingerprint header",
        )?
        .to_owned(),
        worker_session_id: ResearchWorkerSessionId::parse(
            header_str(
                request,
                "x-alfars-worker-session-id",
                "missing worker session header",
            )?
            .to_owned(),
        )?,
        coordinator_generation: header_parsed(
            request,
            "x-alfars-coordinator-generation",
            "invalid coordinator generation header",
        )?,
        fencing_epoch: header_parsed(
            request,
            "x-alfars-fencing-epoch",
            "invalid fencing epoch header",
        )?,
    })
}

fn authenticated_node(
    coordinator: &DistributedResearchCoordinator,
    request: &Request,
) -> Result<String, LabError> {
    let digest = credential_sha256_bytes(request)?;
    coordinator.authenticate_research_credential(&digest)
}

fn ensure_session_node(
    coordinator: &DistributedResearchCoordinator,
    request: &Request,
    session: &ResearchWorkerSessionId,
) -> Result<(), LabError> {
    if authenticated_node(coordinator, request)? != coordinator.research_session_node(session)? {
        return Err(wire_error(
            DistributedResearchErrorCode::AuthenticationFailed,
            "credential does not own this worker session",
        ));
    }
    Ok(())
}

fn lock_coordinator<'a>(
    distributed: &'a Arc<Mutex<Option<DistributedResearchCoordinator>>>,
) -> Result<std::sync::MutexGuard<'a, Option<DistributedResearchCoordinator>>, LabError> {
    distributed.lock().map_err(|_| {
        wire_error(
            DistributedResearchErrorCode::Internal,
            "distributed coordinator mutex poisoned",
        )
    })
}

fn require_coordinator(
    guard: &Option<DistributedResearchCoordinator>,
) -> Result<&DistributedResearchCoordinator, LabError> {
    guard.as_ref().ok_or_else(|| {
        wire_error(
            DistributedResearchErrorCode::CoordinatorUnavailable,
            "Lab was not opened from a distributed research config",
        )
    })
}

fn require_coordinator_mut(
    guard: &mut Option<DistributedResearchCoordinator>,
) -> Result<&mut DistributedResearchCoordinator, LabError> {
    guard.as_mut().ok_or_else(|| {
        wire_error(
            DistributedResearchErrorCode::CoordinatorUnavailable,
            "Lab was not opened from a distributed research config",
        )
    })
}

fn blob_parts(path: &str) -> Option<(&str, &str)> {
    let rest = path.strip_prefix("/v1/tasks/")?;
    let (task, digest) = rest.split_once("/blobs/")?;
    (!task.is_empty() && !digest.is_empty() && !digest.contains('/')).then_some((task, digest))
}

fn preflight_request(
    distributed: &Arc<Mutex<Option<DistributedResearchCoordinator>>>,
    request: &Request,
) -> Result<(), LabError> {
    let (_, expected_headers, required_ct) = request.route.spec();
    require_headers(request, expected_headers)?;
    if let Some(required_ct) = required_ct
        && request.headers.get("content-type") != Some(required_ct)
    {
        return Err(wire_error(
            DistributedResearchErrorCode::InvalidRequest,
            if required_ct == "application/json" {
                "JSON content type is required"
            } else {
                "blob content type is required"
            },
        ));
    }
    let distributed_guard = lock_coordinator(distributed)?;
    let coordinator = require_coordinator(&distributed_guard)?;
    let endpoint = coordinator.research_coordinator_endpoint()?;
    if request.headers.get("host") != Some(endpoint.as_str()) {
        return Err(wire_error(
            DistributedResearchErrorCode::InvalidRequest,
            "Host differs from the bound coordinator endpoint",
        ));
    }
    authenticated_node(coordinator, request)?;
    Ok(())
}

fn handle_blob_put(
    distributed: &Arc<Mutex<Option<DistributedResearchCoordinator>>>,
    stream: &mut TcpStream,
    mut request: Request,
    stop: &AtomicBool,
) -> Result<(), LabError> {
    let (task, digest) = blob_parts(&request.path).ok_or_else(|| {
        wire_error(
            DistributedResearchErrorCode::InvalidRequest,
            "blob PUT path is malformed",
        )
    })?;
    if request.headers.get("x-alfars-sha256") != Some(digest) {
        return Err(wire_error(
            DistributedResearchErrorCode::Integrity,
            "blob path and header digest differ",
        ));
    }
    let authorization = lease_authorization(&request, task)?;
    let descriptor = ResearchTransferBlobDescriptor {
        format_version: authorization.format_version,
        sha256: digest.to_string(),
        byte_len: u64::try_from(request.content_length).map_err(|_| {
            wire_error(
                DistributedResearchErrorCode::ResourceLimit,
                "blob length exceeds u64",
            )
        })?,
        media_type: ResearchTransferMediaType::from_upload_header(
            request
                .headers
                .get("x-alfars-media-type")
                .unwrap_or_default(),
        )?,
    };

    // Phase 1 (Short lock): authorize fence & clone Arc-backed ResearchTransferStore.
    let transfer_store = {
        let mut distributed_guard = lock_coordinator(distributed)?;
        let coordinator = require_coordinator_mut(&mut distributed_guard)?;
        ensure_session_node(coordinator, &request, &authorization.worker_session_id)?;
        coordinator.prepare_blob_upload(&authorization, &descriptor)?
    };

    // Phase 2 (UNLOCKED): stream & stage blob under cumulative 100s deadline.
    let blob_deadline = Instant::now() + BLOB_DEADLINE;
    let prefix = std::mem::take(&mut request.body_prefix);
    let staged = {
        let deadline_reader = DeadlineReader::new(stream, blob_deadline, stop);
        let mut bounded_body = Cursor::new(prefix)
            .chain(deadline_reader)
            .take(descriptor.byte_len);
        transfer_store.stage(&descriptor, &mut bounded_body)?
    };

    // Phase 3 (Short lock): revalidate fence, atomic NOREPLACE publish, encode receipt in memory.
    let response_body = {
        let mut distributed_guard = lock_coordinator(distributed)?;
        let coordinator = require_coordinator_mut(&mut distributed_guard)?;
        ensure_session_node(coordinator, &request, &authorization.worker_session_id)?;
        let receipt = coordinator.commit_blob_upload(&authorization, &descriptor, staged)?;
        encode_json(&receipt)?
    };

    // Phase 4 (UNLOCKED): write 200 OK JSON response with Connection: close.
    write_json_bytes(stream, &response_body, blob_deadline, stop)
}

fn run_locked_post_json<T, F>(
    lab: &Arc<Mutex<AlfarsLab>>,
    distributed: &Arc<Mutex<Option<DistributedResearchCoordinator>>>,
    op: F,
) -> Result<Vec<u8>, LabError>
where
    T: Serialize,
    F: FnOnce(&mut AlfarsLab, &mut DistributedResearchCoordinator) -> Result<T, LabError>,
{
    let mut lab_guard = lab
        .lock()
        .map_err(|_| wire_error(DistributedResearchErrorCode::Internal, "Lab mutex poisoned"))?;
    let mut distributed_guard = lock_coordinator(distributed)?;
    let coordinator = require_coordinator_mut(&mut distributed_guard)?;
    let response = op(&mut lab_guard, coordinator)?;
    encode_json(&response)
}

fn handle_request(
    lab: &Arc<Mutex<AlfarsLab>>,
    distributed: &Arc<Mutex<Option<DistributedResearchCoordinator>>>,
    stream: &mut TcpStream,
    request: Request,
    json_deadline: Instant,
    stop: &AtomicBool,
    headers_sent: &mut bool,
) -> Result<(), LabError> {
    let json_body = match request.route {
        Route::RegisterWorker => {
            let declaration: ResearchWorkerDeclaration =
                decode_json(&request.body, REGISTER_BODY_BYTES)?;
            run_locked_post_json(lab, distributed, |lab, coordinator| {
                if authenticated_node(coordinator, &request)? != declaration.node_name {
                    return Err(wire_error(
                        DistributedResearchErrorCode::AuthenticationFailed,
                        "credential does not own declared node",
                    ));
                }
                coordinator.register_research_worker(lab, &declaration)
            })?
        }
        Route::LeaseTasks => {
            let payload: ResearchWorkerLeaseRequest = decode_json(&request.body, LEASE_BODY_BYTES)?;
            run_locked_post_json(lab, distributed, |lab, coordinator| {
                ensure_session_node(coordinator, &request, &payload.session_id)?;
                coordinator.lease_research_tasks(lab, &payload.session_id, payload.maximum)
            })?
        }
        Route::RenewTask => {
            let lease: ResearchTaskLease = decode_json(&request.body, TASK_BODY_BYTES)?;
            run_locked_post_json(lab, distributed, |lab, coordinator| {
                ensure_session_node(coordinator, &request, &lease.worker_session_id)?;
                coordinator.renew_research_task(lab, &lease)
            })?
        }
        Route::CheckpointTask => {
            let payload: ResearchTaskCheckpointRequest =
                decode_json(&request.body, TASK_BODY_BYTES)?;
            run_locked_post_json(lab, distributed, |lab, coordinator| {
                ensure_session_node(coordinator, &request, &payload.lease.worker_session_id)?;
                coordinator.checkpoint_research_task(lab, &payload.lease, &payload.checkpoint)
            })?
        }
        Route::CommitTask => {
            let payload: ResearchTaskCommitRequest = decode_json(&request.body, TASK_BODY_BYTES)?;
            run_locked_post_json(lab, distributed, |lab, coordinator| {
                ensure_session_node(coordinator, &request, &payload.lease.worker_session_id)?;
                coordinator.commit_research_task(lab, &payload.lease, &payload.result)
            })?
        }
        Route::TaskStatus => {
            let lease: ResearchTaskLease = decode_json(&request.body, TASK_BODY_BYTES)?;
            let distributed_guard = lock_coordinator(distributed)?;
            let coordinator = require_coordinator(&distributed_guard)?;
            ensure_session_node(coordinator, &request, &lease.worker_session_id)?;
            encode_json(&coordinator.research_task_status(&lease)?)?
        }
        Route::GetBlob => {
            let (task, digest) = blob_parts(&request.path).ok_or_else(|| {
                wire_error(
                    DistributedResearchErrorCode::InvalidRequest,
                    "blob GET path is malformed",
                )
            })?;
            let authorization = lease_authorization(&request, task)?;
            let (descriptor, mut file) = {
                let mut distributed_guard = lock_coordinator(distributed)?;
                let coordinator = require_coordinator_mut(&mut distributed_guard)?;
                ensure_session_node(coordinator, &request, &authorization.worker_session_id)?;
                coordinator.open_research_task_blob(&authorization, digest)?
            };
            let blob_deadline = Instant::now() + BLOB_DEADLINE;
            return write_stream_response(
                stream,
                &descriptor,
                &mut file,
                blob_deadline,
                stop,
                headers_sent,
            );
        }
        Route::PutBlob => {
            return Err(wire_error(
                DistributedResearchErrorCode::Internal,
                "PUT route dispatched outside blob upload path",
            ));
        }
    };
    write_json_bytes(stream, &json_body, json_deadline, stop)
}

fn handle_connection(
    lab: Arc<Mutex<AlfarsLab>>,
    distributed: Arc<Mutex<Option<DistributedResearchCoordinator>>>,
    mut stream: TcpStream,
    stop: &AtomicBool,
    head_timeout: StdDuration,
) {
    let mut headers_sent = false;
    let head_deadline = Instant::now() + head_timeout;
    let result = read_request_head(&mut stream, head_deadline, stop).and_then(|mut request| {
        preflight_request(&distributed, &request)?;
        if request.route == Route::PutBlob {
            handle_blob_put(&distributed, &mut stream, request, stop)
        } else {
            let json_deadline = Instant::now() + JSON_DEADLINE;
            read_request_body(&mut stream, &mut request, json_deadline, stop)?;
            handle_request(
                &lab,
                &distributed,
                &mut stream,
                request,
                json_deadline,
                stop,
                &mut headers_sent,
            )
        }
    });
    if let Err(error) = result
        && !headers_sent
    {
        let error_deadline = if stop.load(Ordering::Acquire) {
            Instant::now() + SATURATION_WRITE_TIMEOUT
        } else {
            Instant::now() + ERROR_WRITE_DEADLINE
        };
        write_error(&mut stream, error, error_deadline, stop);
    }
}

fn reap_finished_handlers(active_handlers: &mut Vec<JoinHandle<()>>) {
    let mut index = 0usize;
    while index < active_handlers.len() {
        if active_handlers[index].is_finished() {
            let handle = active_handlers.swap_remove(index);
            let _ = handle.join();
        } else {
            index += 1;
        }
    }
}

fn serve_research_listener_with_limits(
    lab: Arc<Mutex<AlfarsLab>>,
    distributed: Arc<Mutex<Option<DistributedResearchCoordinator>>>,
    listener: TcpListener,
    stop: Arc<AtomicBool>,
    max_in_flight: NonZeroUsize,
    head_timeout: StdDuration,
) -> Result<(), LabError> {
    listener.set_nonblocking(true).map_err(|error| {
        wire_error(
            DistributedResearchErrorCode::Internal,
            format!("coordinator listener setup failed: {error}"),
        )
    })?;
    let admission = Arc::new(ConnectionAdmission::new(max_in_flight));
    let mut active_handlers = Vec::<JoinHandle<()>>::new();
    let mut fatal_error: Option<LabError> = None;

    while !stop.load(Ordering::Acquire) {
        reap_finished_handlers(&mut active_handlers);
        match listener.accept() {
            Ok((stream, _)) => {
                let _ = stream.set_nonblocking(false);
                if let Some(permit) = admission.try_acquire() {
                    let lab = Arc::clone(&lab);
                    let distributed = Arc::clone(&distributed);
                    let handler_stop = Arc::clone(&stop);
                    match spawn_with_permit(permit, move || {
                        handle_connection(lab, distributed, stream, &handler_stop, head_timeout);
                    }) {
                        Ok(handle) => active_handlers.push(handle),
                        Err(error) => {
                            fatal_error = Some(wire_error(
                                DistributedResearchErrorCode::CoordinatorUnavailable,
                                format!("coordinator connection handler spawn failed: {error}"),
                            ));
                            break;
                        }
                    }
                } else {
                    write_saturated_503(stream);
                }
            }
            Err(error) if error.kind() == ErrorKind::WouldBlock => {
                std::thread::sleep(ACCEPT_POLL_INTERVAL);
            }
            Err(error)
                if matches!(
                    error.kind(),
                    ErrorKind::Interrupted | ErrorKind::ConnectionAborted
                ) => {}
            Err(error) => {
                fatal_error = Some(wire_error(
                    DistributedResearchErrorCode::CoordinatorUnavailable,
                    format!("coordinator accept failed: {error}"),
                ));
                break;
            }
        }
    }

    stop.store(true, Ordering::Release);
    for handle in active_handlers {
        let _ = handle.join();
    }
    match fatal_error {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

pub(crate) fn serve_research_listener(
    lab: Arc<Mutex<AlfarsLab>>,
    distributed: Arc<Mutex<Option<DistributedResearchCoordinator>>>,
    listener: TcpListener,
    stop: Arc<AtomicBool>,
) -> Result<(), LabError> {
    serve_research_listener_with_limits(
        lab,
        distributed,
        listener,
        stop,
        MAX_IN_FLIGHT_CONNECTIONS,
        HEAD_DEADLINE,
    )
}

/// Owning, joinable handle to a running loopback HTTP/1.1 coordinator listener
/// and its tracked connection worker pool.
pub struct CoordinatorServerHandle {
    endpoint: String,
    stop: Arc<AtomicBool>,
    accept_thread: Option<JoinHandle<Result<(), LabError>>>,
}

impl CoordinatorServerHandle {
    /// Spawns the hardened HTTP/1.1 accept loop on a named OS thread
    /// (`"alfars-research-accept"`), binding it to `stop` so external callers
    /// can trigger deterministic shutdown.
    pub fn spawn(
        lab: Arc<Mutex<AlfarsLab>>,
        distributed: Arc<Mutex<Option<DistributedResearchCoordinator>>>,
        listener: TcpListener,
        stop: Arc<AtomicBool>,
    ) -> Result<Self, LabError> {
        let endpoint = listener
            .local_addr()
            .map_err(|error| {
                wire_error(
                    DistributedResearchErrorCode::Internal,
                    format!("coordinator listener identity failed: {error}"),
                )
            })?
            .to_string();
        let thread_stop = Arc::clone(&stop);
        let accept_thread = std::thread::Builder::new()
            .name("alfars-research-accept".to_string())
            .spawn(move || serve_research_listener(lab, distributed, listener, thread_stop))
            .map_err(|error| {
                wire_error(
                    DistributedResearchErrorCode::CoordinatorUnavailable,
                    format!("coordinator accept thread spawn failed: {error}"),
                )
            })?;
        Ok(Self {
            endpoint,
            stop,
            accept_thread: Some(accept_thread),
        })
    }

    /// Returns the bound `host:port` endpoint string (e.g. `"127.0.0.1:41234"`).
    #[must_use]
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// Signals stop, joins the accept thread, and waits for every in-flight
    /// connection handler thread to finish before returning the accept loop's status.
    pub fn stop_and_join(mut self) -> Result<(), LabError> {
        self.stop.store(true, Ordering::Release);
        self.join_accept_thread()
    }

    /// Blocks until the accept thread exits (when an external signal flips `stop`
    /// or a fatal accept error occurs) and joins every in-flight connection handler.
    #[cfg(target_os = "linux")]
    pub(crate) fn wait_until_stopped(mut self) -> Result<(), LabError> {
        self.join_accept_thread()
    }

    fn join_accept_thread(&mut self) -> Result<(), LabError> {
        let Some(thread) = self.accept_thread.take() else {
            return Ok(());
        };
        thread.join().map_err(|_| {
            wire_error(
                DistributedResearchErrorCode::Internal,
                "research coordinator accept thread panicked",
            )
        })?
    }
}

impl Drop for CoordinatorServerHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(thread) = self.accept_thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::{self, Cursor, Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::num::NonZeroUsize;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex, mpsc};
    use std::time::{Duration, Instant};

    use super::{
        ConnectionAdmission, RequestHeaders, read_request_head_from,
        serve_research_listener_with_limits, spawn_with_permit, write_error, write_stream_response,
    };
    use crate::DistributedResearchErrorCode;
    use crate::error::sha256_hex_bytes;
    use crate::transfer::{ResearchTransferBlobDescriptor, ResearchTransferMediaType};
    use alfars_audit::{AuditEngine, SignerHandle};
    use alfars_core::ids::StorageHandle;
    use alfars_core::time::{FrozenClock, Timestamp};
    use alfars_lab::{AlfarsLab, LabError};
    use alfars_persistence::PersistenceStore;

    const VALID_TOKEN: &str = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";

    struct PartialHeaderTimeout {
        bytes: &'static [u8],
        offset: usize,
    }

    impl Read for PartialHeaderTimeout {
        fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
            if self.offset == self.bytes.len() {
                return Err(io::Error::new(io::ErrorKind::TimedOut, "test timeout"));
            }
            let count = output.len().min(self.bytes.len() - self.offset);
            output[..count].copy_from_slice(&self.bytes[self.offset..self.offset + count]);
            self.offset += count;
            Ok(count)
        }
    }

    struct ChunkedReader<'a> {
        chunks: &'a [&'a [u8]],
        index: usize,
    }

    impl Read for ChunkedReader<'_> {
        fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
            if self.index >= self.chunks.len() {
                return Ok(0);
            }
            let chunk = self.chunks[self.index];
            self.index += 1;
            let count = output.len().min(chunk.len());
            output[..count].copy_from_slice(&chunk[..count]);
            Ok(count)
        }
    }

    fn dummy_lab() -> AlfarsLab {
        let clock = FrozenClock::new(Timestamp::from_micros(100));
        let audit = AuditEngine::new(&clock, SignerHandle::new(), StorageHandle::new(1));
        AlfarsLab::new(
            Box::new(clock),
            PersistenceStore::new(StorageHandle::new(1), "http-test".into()),
            audit,
        )
    }

    fn read_http_response(stream: &mut TcpStream) -> String {
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let mut buf = Vec::new();
        stream.read_to_end(&mut buf).unwrap();
        String::from_utf8(buf).unwrap()
    }

    #[test]
    fn distributed_http_authorization_owner_isolated_in_secret_bytes() {
        let mut headers = RequestHeaders::default();
        headers.insert_authorization_token(VALID_TOKEN.as_bytes());
        assert!(headers.contains_key("authorization"));
        assert!(headers.get("authorization").is_none());
        assert_eq!(headers.authorization_token(), Some(VALID_TOKEN.as_bytes()));
        let debug = format!("{:?}", headers.authorization.as_ref().unwrap());
        assert_eq!(debug, "SecretBytes([REDACTED])");
    }

    #[test]
    fn incremental_header_scan_splits_crlf_across_chunks_and_preserves_body_prefix() {
        let head = format!(
            "POST /v1/tasks/lease HTTP/1.1\r\nAuthorization: Bearer {VALID_TOKEN}\r\nContent-Length: 10\r\nContent-Type: application/json\r\nHost: 127.0.0.1:8080\r\n\r\n0123456789"
        );
        let bytes = head.as_bytes();
        let split_end = head.find("\r\n\r\n").unwrap();
        // Test all 3 split boundaries inside \r\n\r\n (1+3, 2+2, 3+1) plus overflow body bytes.
        for split_offset in [split_end + 1, split_end + 2, split_end + 3] {
            let chunks = [&bytes[..split_offset], &bytes[split_offset..]];
            let mut reader = ChunkedReader {
                chunks: &chunks,
                index: 0,
            };
            let request = read_request_head_from(&mut reader).unwrap();
            assert_eq!(request.content_length, 10);
            assert_eq!(request.body_prefix, b"0123456789");
            assert_eq!(
                request.headers.authorization_token(),
                Some(VALID_TOKEN.as_bytes())
            );
        }
    }

    #[test]
    fn control_byte_bearer_rejected_with_authentication_failed() {
        for bad_byte in [0x00u8, 0x01, 0x1f, 0x20, 0x7f] {
            let mut raw = format!(
                "POST /v1/tasks/lease HTTP/1.1\r\nAuthorization: Bearer {}",
                &VALID_TOKEN[..42]
            )
            .into_bytes();
            raw.push(bad_byte);
            raw.extend_from_slice(
                b"\r\nContent-Length: 2\r\nContent-Type: application/json\r\nHost: 127.0.0.1:1\r\n\r\n{}",
            );
            let mut cursor = Cursor::new(raw);
            let error = match read_request_head_from(&mut cursor) {
                Ok(_) => panic!("control byte 0x{bad_byte:02x} was accepted in Bearer token"),
                Err(error) => error,
            };
            assert!(
                matches!(
                    error,
                    LabError::DistributedResearch {
                        code: DistributedResearchErrorCode::AuthenticationFailed,
                        ..
                    }
                ),
                "unexpected error for control byte 0x{bad_byte:02x}: {error:?}"
            );
        }
    }

    #[test]
    fn unknown_post_rejected_404_before_16mib_body_read() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let server_stop = Arc::clone(&stop);
        let server = std::thread::spawn(move || {
            serve_research_listener_with_limits(
                Arc::new(Mutex::new(dummy_lab())),
                Arc::new(Mutex::new(None)),
                listener,
                server_stop,
                NonZeroUsize::MIN.saturating_add(3),
                Duration::from_secs(2),
            )
        });

        let mut client = TcpStream::connect(addr).unwrap();
        let raw = format!(
            "POST /v1/unknown/route HTTP/1.1\r\nAuthorization: Bearer {VALID_TOKEN}\r\nContent-Length: 16777216\r\nContent-Type: application/json\r\nHost: {addr}\r\n\r\n"
        );
        client.write_all(raw.as_bytes()).unwrap();
        client.flush().unwrap();
        // Do NOT send any body bytes: server must reject immediately with 404!
        let response = read_http_response(&mut client);
        assert!(
            response.starts_with("HTTP/1.1 404 Not Found\r\n"),
            "{response}"
        );
        assert!(response.contains("Connection: close\r\n"), "{response}");
        assert!(response.contains("\"code\":\"not_found\""), "{response}");

        stop.store(true, Ordering::Release);
        server.join().unwrap().unwrap();
    }

    #[test]
    fn slowloris_header_timeout_returns_400_with_connection_close() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let server_stop = Arc::clone(&stop);
        let server = std::thread::spawn(move || {
            serve_research_listener_with_limits(
                Arc::new(Mutex::new(dummy_lab())),
                Arc::new(Mutex::new(None)),
                listener,
                server_stop,
                NonZeroUsize::MIN.saturating_add(3),
                Duration::from_millis(150),
            )
        });

        let mut client = TcpStream::connect(addr).unwrap();
        client.write_all(b"POST /v1/tasks/lease ").unwrap();
        client.flush().unwrap();
        let start = Instant::now();
        let response = read_http_response(&mut client);
        assert!(start.elapsed() < Duration::from_secs(2));
        assert!(
            response.starts_with("HTTP/1.1 400 Bad Request\r\n"),
            "{response}"
        );
        assert!(response.contains("Connection: close\r\n"), "{response}");

        stop.store(true, Ordering::Release);
        server.join().unwrap().unwrap();
    }

    #[test]
    fn saturation_returns_bounded_503_and_stop_joins_active_pool() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let server_stop = Arc::clone(&stop);
        let server = std::thread::spawn(move || {
            serve_research_listener_with_limits(
                Arc::new(Mutex::new(dummy_lab())),
                Arc::new(Mutex::new(None)),
                listener,
                server_stop,
                NonZeroUsize::MIN, // Cap = 1 in-flight connection.
                Duration::from_secs(5),
            )
        });

        // Hold the sole connection permit open with an incomplete header.
        let mut holder = TcpStream::connect(addr).unwrap();
        holder.write_all(b"POST /v1/tasks/lease").unwrap();
        holder.flush().unwrap();
        std::thread::sleep(Duration::from_millis(50));

        // Second connection hits saturation and receives bounded 503 with Connection: close.
        let mut saturated = TcpStream::connect(addr).unwrap();
        let response = read_http_response(&mut saturated);
        assert!(
            response.starts_with("HTTP/1.1 503 Service Unavailable\r\n"),
            "{response}"
        );
        assert!(response.contains("Connection: close\r\n"), "{response}");
        assert!(
            response.contains("\"code\":\"coordinator_unavailable\""),
            "{response}"
        );

        // Stop must interrupt holder within STOP_POLL_INTERVAL and join all worker threads cleanly.
        let shutdown_start = Instant::now();
        stop.store(true, Ordering::Release);
        server.join().unwrap().unwrap();
        assert!(shutdown_start.elapsed() < Duration::from_secs(2));
        drop(holder);
    }

    #[test]
    fn post_header_stream_error_does_not_append_error_json() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop);
        let descriptor = ResearchTransferBlobDescriptor {
            format_version: 1,
            sha256: sha256_hex_bytes(b"0123456789").unwrap(),
            byte_len: 10,
            media_type: ResearchTransferMediaType::DataSnapshotMember,
        };
        let desc_clone = descriptor.clone();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut truncated = Cursor::new(b"0123".as_slice());
            let mut headers_sent = false;
            let result = write_stream_response(
                &mut stream,
                &desc_clone,
                &mut truncated,
                Instant::now() + Duration::from_secs(2),
                &stop_clone,
                &mut headers_sent,
            );
            assert!(result.is_err());
            assert!(headers_sent);
        });

        let mut client = TcpStream::connect(addr).unwrap();
        let raw = read_http_response(&mut client);
        server.join().unwrap();
        assert!(raw.starts_with("HTTP/1.1 200 OK\r\n"), "{raw}");
        assert!(raw.contains("Connection: close\r\n"), "{raw}");
        let body = raw.split_once("\r\n\r\n").unwrap().1;
        assert_eq!(body, "0123");
        assert!(!body.contains("format_version"));
    }

    #[test]
    fn distributed_http_connection_admission_saturates_and_releases_after_timeout() {
        let admission = Arc::new(ConnectionAdmission::new(NonZeroUsize::MIN));
        let (result_tx, result_rx) = mpsc::channel();
        let (timeout_tx, timeout_rx) = mpsc::channel();
        let (started_tx, started_rx) = mpsc::channel();
        let permit = admission.try_acquire().unwrap();
        let first_handle = spawn_with_permit(permit, move || {
            started_tx.send(()).unwrap();
            timeout_rx.recv().unwrap();
            let mut stream = PartialHeaderTimeout {
                bytes: b"GET /v1/tasks/status HTTP/1.1\r\nHost:",
                offset: 0,
            };
            result_tx.send(read_request_head_from(&mut stream)).unwrap();
        })
        .unwrap();
        started_rx.recv_timeout(Duration::from_secs(1)).unwrap();
        assert_eq!(admission.in_flight(), 1);
        assert!(admission.try_acquire().is_none());

        timeout_tx.send(()).unwrap();
        let error = match result_rx.recv_timeout(Duration::from_secs(1)).unwrap() {
            Ok(_) => panic!("partial header unexpectedly parsed"),
            Err(error) => error,
        };
        match error {
            LabError::DistributedResearch { code, detail } => {
                assert_eq!(code, DistributedResearchErrorCode::InvalidRequest);
                assert!(detail.contains("test timeout"));
            }
            other => panic!("partial-header timeout returned the wrong error: {other:?}"),
        }
        first_handle.join().unwrap();
        assert_eq!(admission.in_flight(), 0);
        assert!(admission.try_acquire().is_some());
    }

    #[test]
    fn distributed_http_connection_admission_releases_after_handler_panic() {
        let admission = Arc::new(ConnectionAdmission::new(NonZeroUsize::MIN));
        let permit = admission.try_acquire().unwrap();
        let handle = spawn_with_permit(permit, || panic!("test panic")).unwrap();
        assert!(handle.join().is_err());
        assert_eq!(admission.in_flight(), 0);
    }

    #[test]
    fn distributed_http_write_error_honors_stop_flag_without_stalling() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let _peer = TcpStream::connect(addr).unwrap();
        let (mut server_stream, _) = listener.accept().unwrap();

        let stop = AtomicBool::new(true);
        let t0 = Instant::now();
        write_error(
            &mut server_stream,
            LabError::DistributedResearch {
                code: DistributedResearchErrorCode::InvalidRequest,
                detail: "shutdown test".into(),
            },
            Instant::now() + Duration::from_secs(30),
            &stop,
        );
        assert!(
            t0.elapsed() < Duration::from_millis(500),
            "write_error stalled during shutdown: {:?}",
            t0.elapsed()
        );
    }
}
