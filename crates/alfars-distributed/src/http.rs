//! Bounded loopback HTTP/1.1 projection for distributed research workers.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration as StdDuration;

use serde::Serialize;
use serde::de::DeserializeOwned;
use sha2::{Digest, Sha256};
use zeroize::{Zeroize, Zeroizing};

use alfars_lab::{AlfarsLab, LabError};

use crate::{
    DistributedResearchCoordinator, DistributedResearchErrorBody, DistributedResearchErrorCode,
    ResearchBlobLeaseAuthorization, ResearchTaskCheckpointRequest, ResearchTaskCommitRequest,
    ResearchTaskLease, ResearchWorkerDeclaration, ResearchWorkerLeaseRequest,
};
use alfars_core::resource::{
    AllocationLedger, BoundedJsonLimits, FixedNodeProbe, parse_bounded_json,
};
use alfars_persistence::{ResearchTransferBlobDescriptor, ResearchTransferMediaType};

const HEADER_BUFFER_BYTES: usize = 4_608;
const START_LINE_BYTES: usize = 512;
const HEADER_SECTION_BYTES: usize = 4_096;
const MAX_HEADER_FIELDS: usize = 16;
const MAX_HEADER_NAME_BYTES: usize = 64;
const MAX_HEADER_VALUE_BYTES: usize = 512;
const REGISTER_BODY_BYTES: usize = 65_536;
const LEASE_BODY_BYTES: usize = 4_096;
const TASK_BODY_BYTES: usize = 16_777_216;
const ERROR_DETAIL_BYTES: usize = 4_096;
const MAX_IN_FLIGHT_CONNECTIONS: usize = 64;
const IO_TIMEOUT: StdDuration = StdDuration::from_secs(100);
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

struct Request {
    method: String,
    path: String,
    headers: RequestHeaders,
    content_length: usize,
    body: Vec<u8>,
}

#[derive(Default)]
struct RequestHeaders(BTreeMap<String, String>);

impl std::ops::Deref for RequestHeaders {
    type Target = BTreeMap<String, String>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for RequestHeaders {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl RequestHeaders {
    fn zeroize_authorization(&mut self) {
        if let Some(authorization) = self.0.get_mut("authorization") {
            authorization.zeroize();
        }
    }
}

impl Drop for RequestHeaders {
    fn drop(&mut self) {
        self.zeroize_authorization();
    }
}

struct ConnectionAdmission {
    in_flight: AtomicUsize,
    maximum: usize,
}

impl ConnectionAdmission {
    fn new(maximum: usize) -> Self {
        assert!(maximum > 0, "connection admission maximum must be positive");
        Self {
            in_flight: AtomicUsize::new(0),
            maximum,
        }
    }

    fn try_acquire(self: &Arc<Self>) -> Option<ConnectionPermit> {
        self.in_flight
            .try_update(Ordering::AcqRel, Ordering::Acquire, |current| {
                (current < self.maximum).then_some(current + 1)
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

enum ConnectionSpawn {
    Spawned(JoinHandle<()>),
    Refused,
}

fn spawn_admitted_handler<F>(
    admission: &Arc<ConnectionAdmission>,
    handler: F,
) -> std::io::Result<ConnectionSpawn>
where
    F: FnOnce() + Send + 'static,
{
    let Some(permit) = admission.try_acquire() else {
        drop(handler);
        return Ok(ConnectionSpawn::Refused);
    };
    std::thread::Builder::new()
        .name("alfars-research-http".to_string())
        .spawn(move || {
            let permit_guard = permit;
            handler();
            drop(permit_guard);
        })
        .map(ConnectionSpawn::Spawned)
}

fn wire_error(code: DistributedResearchErrorCode, detail: impl Into<String>) -> LabError {
    LabError::DistributedResearch {
        code,
        detail: detail.into(),
    }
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

fn write_response(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    headers: &[(&str, String)],
    body: &[u8],
) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        409 => "Conflict",
        413 => "Payload Too Large",
        _ => "Service Unavailable",
    };
    write!(
        stream,
        "HTTP/1.1 {status} {reason}\r\nContent-Length: {}\r\nContent-Type: {content_type}\r\n",
        body.len()
    )?;
    for (name, value) in headers {
        write!(stream, "{name}: {value}\r\n")?;
    }
    stream.write_all(b"\r\n")?;
    stream.write_all(body)?;
    stream.flush()
}

fn write_stream_response(
    stream: &mut TcpStream,
    descriptor: &ResearchTransferBlobDescriptor,
    file: &mut std::fs::File,
) -> Result<(), LabError> {
    write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nContent-Type: application/octet-stream\r\nX-Alfars-SHA256: {}\r\nX-Alfars-Media-Type: {}\r\n\r\n",
        descriptor.byte_len,
        descriptor.sha256,
        media_type_name(descriptor.media_type),
    )
    .map_err(|error| {
        wire_error(
            DistributedResearchErrorCode::CoordinatorUnavailable,
            format!("blob response header failed: {error}"),
        )
    })?;
    let mut remaining = descriptor.byte_len;
    let mut buffer = [0u8; 65_536];
    while remaining != 0 {
        let maximum = usize::try_from(remaining.min(buffer.len() as u64)).map_err(|_| {
            wire_error(
                DistributedResearchErrorCode::ResourceLimit,
                "blob response chunk exceeds host width",
            )
        })?;
        let read = file.read(&mut buffer[..maximum]).map_err(|error| {
            wire_error(
                DistributedResearchErrorCode::Integrity,
                format!("blob response read failed: {error}"),
            )
        })?;
        if read == 0 {
            return Err(wire_error(
                DistributedResearchErrorCode::Integrity,
                "blob response ended before its declared length",
            ));
        }
        stream.write_all(&buffer[..read]).map_err(|error| {
            wire_error(
                DistributedResearchErrorCode::CoordinatorUnavailable,
                format!("blob response write failed: {error}"),
            )
        })?;
        remaining -= read as u64;
    }
    stream.flush().map_err(|error| {
        wire_error(
            DistributedResearchErrorCode::CoordinatorUnavailable,
            format!("blob response flush failed: {error}"),
        )
    })
}

fn write_json<T: Serialize>(stream: &mut TcpStream, value: &T) -> Result<(), LabError> {
    let body = serde_json::to_vec(value).map_err(|error| {
        wire_error(
            DistributedResearchErrorCode::Internal,
            format!("response encoding failed: {error}"),
        )
    })?;
    write_response(stream, 200, "application/json", &[], &body).map_err(|error| {
        wire_error(
            DistributedResearchErrorCode::CoordinatorUnavailable,
            format!("response write failed: {error}"),
        )
    })
}

fn write_error(stream: &mut TcpStream, error: LabError) {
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
    let _ = write_response(stream, error_status(code), "application/json", &[], &body);
}

fn header_end(bytes: &[u8]) -> Option<usize> {
    bytes
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map(|position| position + 4)
}

fn parse_content_length(headers: &BTreeMap<String, String>) -> Result<usize, LabError> {
    let value = headers.get("content-length").ok_or_else(|| {
        wire_error(
            DistributedResearchErrorCode::InvalidRequest,
            "Content-Length is required",
        )
    })?;
    value.parse::<usize>().map_err(|_| {
        wire_error(
            DistributedResearchErrorCode::InvalidRequest,
            "Content-Length is invalid",
        )
    })
}

fn read_request_head(stream: &mut TcpStream, io_timeout: StdDuration) -> Result<Request, LabError> {
    stream
        .set_read_timeout(Some(io_timeout))
        .map_err(|error| wire_error(DistributedResearchErrorCode::Internal, error.to_string()))?;
    stream
        .set_write_timeout(Some(io_timeout))
        .map_err(|error| wire_error(DistributedResearchErrorCode::Internal, error.to_string()))?;
    read_request_head_from(stream)
}

fn read_request_head_from(stream: &mut impl Read) -> Result<Request, LabError> {
    let mut header = Zeroizing::new(Vec::new());
    header.try_reserve_exact(HEADER_BUFFER_BYTES).map_err(|_| {
        wire_error(
            DistributedResearchErrorCode::ResourceLimit,
            "HTTP header reservation failed",
        )
    })?;
    let mut one = Zeroizing::new([0u8; 1]);
    while header_end(&header).is_none() {
        if header.len() == HEADER_BUFFER_BYTES {
            return Err(wire_error(
                DistributedResearchErrorCode::ResourceLimit,
                "HTTP header exceeds the fixed pre-parser buffer",
            ));
        }
        let read = stream.read(&mut one[..]).map_err(|error| {
            wire_error(
                DistributedResearchErrorCode::InvalidRequest,
                format!("HTTP header read failed: {error}"),
            )
        })?;
        if read == 0 {
            return Err(wire_error(
                DistributedResearchErrorCode::InvalidRequest,
                "HTTP request ended before its header",
            ));
        }
        header.push(one[0]);
    }
    let end = header_end(&header).expect("loop condition");
    let text = std::str::from_utf8(&header[..end]).map_err(|_| {
        wire_error(
            DistributedResearchErrorCode::InvalidRequest,
            "HTTP header is not UTF-8 ASCII",
        )
    })?;
    let mut lines = text[..text.len() - 4].split("\r\n");
    let start = lines.next().ok_or_else(|| {
        wire_error(
            DistributedResearchErrorCode::InvalidRequest,
            "HTTP start line is absent",
        )
    })?;
    if start.len() > START_LINE_BYTES || !start.is_ascii() {
        return Err(wire_error(
            DistributedResearchErrorCode::ResourceLimit,
            "HTTP start line exceeds its bound",
        ));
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
        return Err(wire_error(
            DistributedResearchErrorCode::InvalidRequest,
            "unsupported HTTP start line",
        ));
    }
    let mut headers = RequestHeaders::default();
    let mut serialized_headers = 2usize;
    for line in lines {
        serialized_headers = serialized_headers
            .checked_add(line.len() + 2)
            .ok_or_else(|| {
                wire_error(
                    DistributedResearchErrorCode::ResourceLimit,
                    "HTTP header length overflow",
                )
            })?;
        if headers.len() == MAX_HEADER_FIELDS || serialized_headers > HEADER_SECTION_BYTES {
            return Err(wire_error(
                DistributedResearchErrorCode::ResourceLimit,
                "HTTP header section exceeds its bound",
            ));
        }
        let (name, value) = line.split_once(':').ok_or_else(|| {
            wire_error(
                DistributedResearchErrorCode::InvalidRequest,
                "malformed HTTP header",
            )
        })?;
        let value = value.strip_prefix(' ').ok_or_else(|| {
            wire_error(
                DistributedResearchErrorCode::InvalidRequest,
                "HTTP header requires one separator space",
            )
        })?;
        if name.is_empty()
            || name.len() > MAX_HEADER_NAME_BYTES
            || value.len() > MAX_HEADER_VALUE_BYTES
            || !name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
            || !value.bytes().all(|byte| (0x21..=0x7e).contains(&byte))
                && !name.eq_ignore_ascii_case("authorization")
        {
            return Err(wire_error(
                DistributedResearchErrorCode::InvalidRequest,
                "HTTP header violates the closed ASCII grammar",
            ));
        }
        let lower = name.to_ascii_lowercase();
        if headers.contains_key(&lower) {
            return Err(wire_error(
                DistributedResearchErrorCode::InvalidRequest,
                "duplicate HTTP header",
            ));
        }
        headers.insert(lower, value.to_string());
    }
    let content_length = parse_content_length(&headers)?;
    let limit = match (method, path) {
        ("POST", "/v1/workers/register") => REGISTER_BODY_BYTES,
        ("POST", "/v1/tasks/lease") => LEASE_BODY_BYTES,
        ("POST", _) => TASK_BODY_BYTES,
        ("GET", _) => 0,
        ("PUT", _) => usize::MAX,
        _ => TASK_BODY_BYTES,
    };
    if content_length > limit {
        return Err(wire_error(
            DistributedResearchErrorCode::ResourceLimit,
            "HTTP body exceeds its endpoint cap",
        ));
    }
    Ok(Request {
        method: method.to_string(),
        path: path.to_string(),
        headers,
        content_length,
        body: Vec::new(),
    })
}

fn read_request_body(stream: &mut TcpStream, request: &mut Request) -> Result<(), LabError> {
    request
        .body
        .try_reserve_exact(request.content_length)
        .map_err(|_| {
            wire_error(
                DistributedResearchErrorCode::ResourceLimit,
                "HTTP body reservation failed",
            )
        })?;
    request.body.resize(request.content_length, 0);
    stream.read_exact(&mut request.body).map_err(|error| {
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
            .any(|name| !request.headers.contains_key(*name))
    {
        return Err(wire_error(
            DistributedResearchErrorCode::InvalidRequest,
            "HTTP header roster differs from the endpoint allowlist",
        ));
    }
    Ok(())
}

fn credential_sha256(request: &Request) -> Result<String, LabError> {
    let authorization = request.headers.get("authorization").ok_or_else(|| {
        wire_error(
            DistributedResearchErrorCode::AuthenticationFailed,
            "Authorization is required",
        )
    })?;
    let bytes = authorization.as_bytes();
    if bytes.len() != 50 || &bytes[..7] != b"Bearer " || !bytes[7..].iter().all(u8::is_ascii) {
        return Err(wire_error(
            DistributedResearchErrorCode::AuthenticationFailed,
            "Authorization is invalid",
        ));
    }
    Ok(format!("{:x}", Sha256::digest(&bytes[7..])))
}

fn decode_json<T>(body: &[u8], maximum: usize) -> Result<T, LabError>
where
    T: DeserializeOwned + Serialize,
{
    let mut ledger = AllocationLedger::new(maximum);
    let value = parse_bounded_json(
        body,
        BoundedJsonLimits {
            max_input_bytes: maximum,
            max_depth: 128,
            max_string_bytes: 4_096,
            max_number_bytes: 64,
            max_container_entries: 2_000_000,
            max_total_entries: 2_000_000,
            max_total_values: 4_000_000,
        },
        &mut ledger,
    )
    .map_err(|error| {
        wire_error(
            DistributedResearchErrorCode::InvalidRequest,
            format!("bounded JSON parse failed: {error}"),
        )
    })?;
    let mut probe = FixedNodeProbe::disabled();
    let decoded = value
        .deserialize_owned::<T>(&mut ledger, &mut probe)
        .map_err(|error| {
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

fn lease_authorization(
    request: &Request,
    task_id: &str,
) -> Result<ResearchBlobLeaseAuthorization, LabError> {
    Ok(ResearchBlobLeaseAuthorization {
        format_version: request
            .headers
            .get("x-alfars-format-version")
            .and_then(|value| value.parse().ok())
            .ok_or_else(|| {
                wire_error(
                    DistributedResearchErrorCode::InvalidRequest,
                    "invalid format-version header",
                )
            })?,
        task_id: crate::ResearchTaskId::parse(task_id.to_string())?,
        task_fingerprint: request
            .headers
            .get("x-alfars-task-fingerprint")
            .cloned()
            .ok_or_else(|| {
                wire_error(
                    DistributedResearchErrorCode::InvalidRequest,
                    "missing task fingerprint header",
                )
            })?,
        worker_session_id: crate::ResearchWorkerSessionId::parse(
            request
                .headers
                .get("x-alfars-worker-session-id")
                .cloned()
                .ok_or_else(|| {
                    wire_error(
                        DistributedResearchErrorCode::InvalidRequest,
                        "missing worker session header",
                    )
                })?,
        )?,
        coordinator_generation: request
            .headers
            .get("x-alfars-coordinator-generation")
            .and_then(|value| value.parse().ok())
            .ok_or_else(|| {
                wire_error(
                    DistributedResearchErrorCode::InvalidRequest,
                    "invalid coordinator generation header",
                )
            })?,
        fencing_epoch: request
            .headers
            .get("x-alfars-fencing-epoch")
            .and_then(|value| value.parse().ok())
            .ok_or_else(|| {
                wire_error(
                    DistributedResearchErrorCode::InvalidRequest,
                    "invalid fencing epoch header",
                )
            })?,
    })
}

fn authenticated_node(
    coordinator: &DistributedResearchCoordinator,
    request: &Request,
) -> Result<String, LabError> {
    coordinator.authenticate_research_credential(&credential_sha256(request)?)
}

fn ensure_session_node(
    coordinator: &DistributedResearchCoordinator,
    request: &Request,
    session: &crate::ResearchWorkerSessionId,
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

fn media_type(value: &str) -> Result<ResearchTransferMediaType, LabError> {
    match value {
        "mine_discovery_checkpoint" => Ok(ResearchTransferMediaType::MineDiscoveryCheckpoint),
        "mine_discovery_result" => Ok(ResearchTransferMediaType::MineDiscoveryResult),
        _ => Err(wire_error(
            DistributedResearchErrorCode::ScopeMismatch,
            "unsupported blob upload media type",
        )),
    }
}

fn media_type_name(value: ResearchTransferMediaType) -> &'static str {
    match value {
        ResearchTransferMediaType::DataSnapshotManifest => "data_snapshot_manifest",
        ResearchTransferMediaType::DataSnapshotMember => "data_snapshot_member",
        ResearchTransferMediaType::MineDiscoveryPayload => "mine_discovery_payload",
        ResearchTransferMediaType::MineDiscoveryCheckpoint => "mine_discovery_checkpoint",
        ResearchTransferMediaType::MineDiscoveryResult => "mine_discovery_result",
    }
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
    let expected = match (request.method.as_str(), request.path.as_str()) {
        ("POST", _) => JSON_HEADERS,
        ("GET", path) if blob_parts(path).is_some() => BLOB_GET_HEADERS,
        ("PUT", path) if blob_parts(path).is_some() => BLOB_PUT_HEADERS,
        _ => {
            return Err(wire_error(
                DistributedResearchErrorCode::NotFound,
                "unknown distributed research endpoint",
            ));
        }
    };
    require_headers(request, expected)?;
    if request.method == "POST"
        && request.headers.get("content-type").map(String::as_str) != Some("application/json")
    {
        return Err(wire_error(
            DistributedResearchErrorCode::InvalidRequest,
            "JSON content type is required",
        ));
    }
    if request.method == "PUT"
        && request.headers.get("content-type").map(String::as_str)
            != Some("application/octet-stream")
    {
        return Err(wire_error(
            DistributedResearchErrorCode::InvalidRequest,
            "blob content type is required",
        ));
    }
    let distributed_guard = lock_coordinator(distributed)?;
    let coordinator = require_coordinator(&distributed_guard)?;
    let endpoint = coordinator.research_coordinator_endpoint()?;
    if request.headers.get("host").map(String::as_str) != Some(endpoint.as_str()) {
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
    request: &Request,
) -> Result<(), LabError> {
    let (task, digest) = blob_parts(&request.path).ok_or_else(|| {
        wire_error(
            DistributedResearchErrorCode::InvalidRequest,
            "blob PUT path is malformed",
        )
    })?;
    if request.headers.get("x-alfars-sha256").map(String::as_str) != Some(digest) {
        return Err(wire_error(
            DistributedResearchErrorCode::Integrity,
            "blob path and header digest differ",
        ));
    }
    let authorization = lease_authorization(request, task)?;
    let descriptor = ResearchTransferBlobDescriptor {
        format_version: authorization.format_version,
        sha256: digest.to_string(),
        byte_len: u64::try_from(request.content_length).map_err(|_| {
            wire_error(
                DistributedResearchErrorCode::ResourceLimit,
                "blob length exceeds u64",
            )
        })?,
        media_type: media_type(
            request
                .headers
                .get("x-alfars-media-type")
                .map(String::as_str)
                .unwrap_or_default(),
        )?,
    };
    let mut distributed_guard = lock_coordinator(distributed)?;
    let coordinator = require_coordinator_mut(&mut distributed_guard)?;
    ensure_session_node(coordinator, request, &authorization.worker_session_id)?;
    let mut body = (&mut *stream).take(descriptor.byte_len);
    let response = coordinator.admit_research_task_blob(&authorization, &descriptor, &mut body)?;
    write_json(stream, &response)
}

fn handle_request(
    lab: &Arc<Mutex<AlfarsLab>>,
    distributed: &Arc<Mutex<Option<DistributedResearchCoordinator>>>,
    stream: &mut TcpStream,
    request: Request,
) -> Result<(), LabError> {
    match (request.method.as_str(), request.path.as_str()) {
        ("POST", "/v1/workers/register") => {
            let declaration: ResearchWorkerDeclaration =
                decode_json(&request.body, REGISTER_BODY_BYTES)?;
            let mut lab = lab.lock().map_err(|_| {
                wire_error(DistributedResearchErrorCode::Internal, "Lab mutex poisoned")
            })?;
            let mut distributed_guard = lock_coordinator(distributed)?;
            let coordinator = require_coordinator_mut(&mut distributed_guard)?;
            if authenticated_node(coordinator, &request)? != declaration.node_name {
                return Err(wire_error(
                    DistributedResearchErrorCode::AuthenticationFailed,
                    "credential does not own declared node",
                ));
            }
            let response = coordinator.register_research_worker(&mut lab, &declaration)?;
            write_json(stream, &response)
        }
        ("POST", "/v1/tasks/lease") => {
            let body: ResearchWorkerLeaseRequest = decode_json(&request.body, LEASE_BODY_BYTES)?;
            let mut lab = lab.lock().map_err(|_| {
                wire_error(DistributedResearchErrorCode::Internal, "Lab mutex poisoned")
            })?;
            let mut distributed_guard = lock_coordinator(distributed)?;
            let coordinator = require_coordinator_mut(&mut distributed_guard)?;
            ensure_session_node(coordinator, &request, &body.session_id)?;
            let response =
                coordinator.lease_research_tasks(&mut lab, &body.session_id, body.maximum)?;
            write_json(stream, &response)
        }
        ("POST", "/v1/tasks/renew") => {
            let lease: ResearchTaskLease = decode_json(&request.body, TASK_BODY_BYTES)?;
            let mut lab = lab.lock().map_err(|_| {
                wire_error(DistributedResearchErrorCode::Internal, "Lab mutex poisoned")
            })?;
            let mut distributed_guard = lock_coordinator(distributed)?;
            let coordinator = require_coordinator_mut(&mut distributed_guard)?;
            ensure_session_node(coordinator, &request, &lease.worker_session_id)?;
            let response = coordinator.renew_research_task(&mut lab, &lease)?;
            write_json(stream, &response)
        }
        ("POST", "/v1/tasks/checkpoint") => {
            let body: ResearchTaskCheckpointRequest = decode_json(&request.body, TASK_BODY_BYTES)?;
            let mut lab = lab.lock().map_err(|_| {
                wire_error(DistributedResearchErrorCode::Internal, "Lab mutex poisoned")
            })?;
            let mut distributed_guard = lock_coordinator(distributed)?;
            let coordinator = require_coordinator_mut(&mut distributed_guard)?;
            ensure_session_node(coordinator, &request, &body.lease.worker_session_id)?;
            let response =
                coordinator.checkpoint_research_task(&mut lab, &body.lease, &body.checkpoint)?;
            write_json(stream, &response)
        }
        ("POST", "/v1/tasks/commit") => {
            let body: ResearchTaskCommitRequest = decode_json(&request.body, TASK_BODY_BYTES)?;
            let mut lab = lab.lock().map_err(|_| {
                wire_error(DistributedResearchErrorCode::Internal, "Lab mutex poisoned")
            })?;
            let mut distributed_guard = lock_coordinator(distributed)?;
            let coordinator = require_coordinator_mut(&mut distributed_guard)?;
            ensure_session_node(coordinator, &request, &body.lease.worker_session_id)?;
            let response = coordinator.commit_research_task(&mut lab, &body.lease, &body.result)?;
            write_json(stream, &response)
        }
        ("POST", "/v1/tasks/status") => {
            let lease: ResearchTaskLease = decode_json(&request.body, TASK_BODY_BYTES)?;
            let distributed_guard = lock_coordinator(distributed)?;
            let coordinator = require_coordinator(&distributed_guard)?;
            ensure_session_node(coordinator, &request, &lease.worker_session_id)?;
            let response = coordinator.research_task_status(&lease)?;
            write_json(stream, &response)
        }
        ("GET", path) if blob_parts(path).is_some() => {
            require_headers(&request, BLOB_GET_HEADERS)?;
            let (task, digest) = blob_parts(path).ok_or_else(|| {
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
                let opened = coordinator.open_research_task_blob(&authorization, digest)?;
                #[cfg(test)]
                coordinator.begin_benchmark_blob_transfer(&authorization, &opened.0)?;
                opened
            };
            write_stream_response(stream, &descriptor, &mut file)?;
            #[cfg(test)]
            {
                let mut distributed_guard = lock_coordinator(distributed)?;
                let coordinator = require_coordinator_mut(&mut distributed_guard)?;
                coordinator.finish_benchmark_blob_transfer(&authorization, &descriptor)?;
            }
            Ok(())
        }
        _ => Err(wire_error(
            DistributedResearchErrorCode::NotFound,
            "unknown distributed research endpoint",
        )),
    }
}

fn handle_connection(
    lab: Arc<Mutex<AlfarsLab>>,
    distributed: Arc<Mutex<Option<DistributedResearchCoordinator>>>,
    mut stream: TcpStream,
    io_timeout: StdDuration,
) {
    let result = read_request_head(&mut stream, io_timeout).and_then(|mut request| {
        preflight_request(&distributed, &request)?;
        if request.method == "PUT" {
            handle_blob_put(&distributed, &mut stream, &request)
        } else {
            read_request_body(&mut stream, &mut request)?;
            handle_request(&lab, &distributed, &mut stream, request)
        }
    });
    match result {
        Ok(()) => {}
        Err(error) => write_error(&mut stream, error),
    }
}

pub fn serve_research_listener(
    lab: Arc<Mutex<AlfarsLab>>,
    distributed: Arc<Mutex<Option<DistributedResearchCoordinator>>>,
    listener: TcpListener,
    stop: Arc<AtomicBool>,
) -> Result<(), LabError> {
    listener.set_nonblocking(true).map_err(|error| {
        wire_error(
            DistributedResearchErrorCode::Internal,
            format!("coordinator listener setup failed: {error}"),
        )
    })?;
    let admission = Arc::new(ConnectionAdmission::new(MAX_IN_FLIGHT_CONNECTIONS));
    while !stop.load(Ordering::Acquire) {
        match listener.accept() {
            Ok((stream, _)) => {
                let lab = Arc::clone(&lab);
                let distributed = Arc::clone(&distributed);
                match spawn_admitted_handler(&admission, move || {
                    handle_connection(lab, distributed, stream, IO_TIMEOUT);
                })
                .map_err(|error| {
                    wire_error(
                        DistributedResearchErrorCode::CoordinatorUnavailable,
                        format!("coordinator connection handler spawn failed: {error}"),
                    )
                })? {
                    ConnectionSpawn::Spawned(handle) => drop(handle),
                    ConnectionSpawn::Refused => {}
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(StdDuration::from_millis(10));
            }
            Err(error) => {
                return Err(wire_error(
                    DistributedResearchErrorCode::CoordinatorUnavailable,
                    format!("coordinator accept failed: {error}"),
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::{self, Read};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc;
    use std::time::Duration;

    use super::{
        ConnectionAdmission, ConnectionSpawn, RequestHeaders, read_request_head_from,
        spawn_admitted_handler,
    };
    use crate::DistributedResearchErrorCode;
    use alfars_lab::LabError;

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

    struct ClosedProbe(Arc<AtomicBool>);

    impl Drop for ClosedProbe {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    #[test]
    fn distributed_http_authorization_owner_zeroizes_in_place() {
        let mut headers = RequestHeaders::default();
        headers.insert(
            "authorization".into(),
            "Bearer AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA".into(),
        );
        headers.zeroize_authorization();
        assert_eq!(headers.get("authorization").map(String::as_str), Some(""));
    }

    #[test]
    fn distributed_http_connection_admission_saturates_and_releases_after_timeout() {
        let admission = Arc::new(ConnectionAdmission::new(1));
        let (result_tx, result_rx) = mpsc::channel();
        let (timeout_tx, timeout_rx) = mpsc::channel();
        let (started_tx, started_rx) = mpsc::channel();
        let first = spawn_admitted_handler(&admission, move || {
            started_tx.send(()).unwrap();
            timeout_rx.recv().unwrap();
            let mut stream = PartialHeaderTimeout {
                bytes: b"GET /v1/tasks/status HTTP/1.1\r\nHost:",
                offset: 0,
            };
            result_tx.send(read_request_head_from(&mut stream)).unwrap();
        })
        .unwrap();
        let first_handle = match first {
            ConnectionSpawn::Spawned(handle) => handle,
            ConnectionSpawn::Refused => panic!("first connection must acquire the only permit"),
        };
        started_rx.recv_timeout(Duration::from_secs(1)).unwrap();
        assert_eq!(admission.in_flight(), 1);

        let refused_closed = Arc::new(AtomicBool::new(false));
        let refused_ran = Arc::new(AtomicBool::new(false));
        let refused_resource = ClosedProbe(Arc::clone(&refused_closed));
        let refused_ran_in_handler = Arc::clone(&refused_ran);
        let second = spawn_admitted_handler(&admission, move || {
            refused_ran_in_handler.store(true, Ordering::Release);
            drop(refused_resource);
        })
        .unwrap();
        assert!(matches!(second, ConnectionSpawn::Refused));
        assert!(refused_closed.load(Ordering::Acquire));
        assert!(!refused_ran.load(Ordering::Acquire));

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
        let admission = Arc::new(ConnectionAdmission::new(1));
        let spawned = spawn_admitted_handler(&admission, || panic!("test panic")).unwrap();
        let handle = match spawned {
            ConnectionSpawn::Spawned(handle) => handle,
            ConnectionSpawn::Refused => panic!("panic-path connection must acquire a permit"),
        };
        assert!(handle.join().is_err());
        assert_eq!(admission.in_flight(), 0);
    }
}
