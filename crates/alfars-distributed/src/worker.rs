//! Headless distributed research worker over the bounded loopback wire
//! (Depth-4 module, ADR-021; `worker ⊥ {coordinator, http, runtime}`,
//! zero `reqwest`, zero `winsafe`, zero `zeroize`, zero `sha2`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{self, Cursor, ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration as StdDuration, Instant};

use serde::Serialize;
use serde::de::DeserializeOwned;

use alfars_contracts::domain_ids::distributed::DistributedResearchErrorCode;
use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_core::codec::json::{JsonLimits, deserialize_json_bounded};
use alfars_core::ids::Sha256Hex;
use alfars_data::storage::sources::tushare::mining_snapshot::{
    MiningDataSnapshotManifest, MiningDateImage,
};
use alfars_lab::LabError;
use alfars_persistence::PersistenceError;
use alfars_persistence::fs::credential::{CredentialReadPolicy, SecretBytes, read_secret_bytes};

use crate::config::{
    ResearchWorkerLaunchConfig, load_research_worker_config, parse_loopback_http_endpoint,
};
use crate::error::{FORMAT_VERSION, sha256_hex_bytes, valid_sha256};
use crate::task_exec::execute_cached_research_task;
use crate::transfer::{
    ResearchTransferBlobDescriptor, ResearchTransferMediaType, ResearchTransferStore,
    ResearchTransferStoreConfig,
};
use crate::types::{
    DistributedResearchErrorBody, ResearchBlobUploadReceipt, ResearchTaskCheckpointReceipt,
    ResearchTaskCheckpointRequest, ResearchTaskCommitRequest, ResearchTaskLease,
    ResearchTaskReceipt, ResearchTaskRenewResponse, ResearchWorkerArchitecture,
    ResearchWorkerBuild, ResearchWorkerCompute, ResearchWorkerDeclaration,
    ResearchWorkerLeaseDirective, ResearchWorkerLeaseRequest, ResearchWorkerLeaseResponse,
    ResearchWorkerOperatingSystem, ResearchWorkerPlatform, ResearchWorkerSession,
};

const HEADER_BYTES: usize = 4_608;
const HEADER_READ_CHUNK_BYTES: usize = 1_024;
const ERROR_BYTES: usize = 8_192;
const CONTROL_BYTES: usize = 16_777_216;
const CONNECT_TIMEOUT: StdDuration = StdDuration::from_secs(5);
const CONTROL_DEADLINE: StdDuration = StdDuration::from_secs(30);
const BLOB_DEADLINE: StdDuration = StdDuration::from_secs(100);
const IDLE_POLL: StdDuration = StdDuration::from_secs(1);
const LOOP_TICK: StdDuration = StdDuration::from_millis(100);
const RENEW_RETRY_BACKOFFS: [StdDuration; 2] =
    [StdDuration::from_millis(200), StdDuration::from_millis(500)];

fn worker_error(code: DistributedResearchErrorCode, detail: impl Into<String>) -> LabError {
    LabError::DistributedResearch {
        code,
        detail: detail.into(),
    }
}

fn io_error(stage: &str, error: impl std::fmt::Display) -> LabError {
    worker_error(
        DistributedResearchErrorCode::CoordinatorUnavailable,
        format!("{stage}: {error}"),
    )
}

fn coordinator_temporarily_unavailable(error: &LabError) -> bool {
    matches!(
        error,
        LabError::DistributedResearch {
            code: DistributedResearchErrorCode::CoordinatorUnavailable,
            ..
        }
    )
}

fn decode_json<T: DeserializeOwned>(bytes: &[u8], maximum: usize) -> Result<T, LabError> {
    if bytes.len() > maximum {
        return Err(worker_error(
            DistributedResearchErrorCode::ResourceLimit,
            "worker response exceeds its byte cap",
        ));
    }
    deserialize_json_bounded(bytes, JsonLimits::new(maximum, 128)).map_err(|error| {
        worker_error(
            DistributedResearchErrorCode::InvalidRequest,
            format!("bounded worker response decode failed: {error}"),
        )
    })
}

struct WorkerDeadlineReader<'a> {
    stream: &'a mut TcpStream,
    deadline: Instant,
}

impl<'a> WorkerDeadlineReader<'a> {
    fn new(stream: &'a mut TcpStream, deadline: Instant) -> Self {
        Self { stream, deadline }
    }
}

impl Read for WorkerDeadlineReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        loop {
            let Some(remaining) = self.deadline.checked_duration_since(Instant::now()) else {
                return Err(io::Error::new(
                    ErrorKind::TimedOut,
                    "worker cumulative read deadline exceeded",
                ));
            };
            if remaining.is_zero() {
                return Err(io::Error::new(
                    ErrorKind::TimedOut,
                    "worker cumulative read deadline exceeded",
                ));
            }
            self.stream.set_read_timeout(Some(remaining))?;
            match self.stream.read(buf) {
                Ok(n) => return Ok(n),
                Err(error) if error.kind() == ErrorKind::Interrupted => continue,
                Err(error) => return Err(error),
            }
        }
    }
}

fn write_all_deadline(
    stream: &mut TcpStream,
    mut bytes: &[u8],
    deadline: Instant,
) -> io::Result<()> {
    while !bytes.is_empty() {
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            return Err(io::Error::new(
                ErrorKind::TimedOut,
                "worker cumulative write deadline exceeded",
            ));
        };
        if remaining.is_zero() {
            return Err(io::Error::new(
                ErrorKind::TimedOut,
                "worker cumulative write deadline exceeded",
            ));
        }
        stream.set_write_timeout(Some(remaining))?;
        match stream.write(bytes) {
            Ok(0) => {
                return Err(io::Error::new(
                    ErrorKind::WriteZero,
                    "worker failed to write whole buffer",
                ));
            }
            Ok(written) => bytes = &bytes[written..],
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

fn flush_deadline(stream: &mut TcpStream, deadline: Instant) -> io::Result<()> {
    loop {
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            return Err(io::Error::new(
                ErrorKind::TimedOut,
                "worker cumulative flush deadline exceeded",
            ));
        };
        if remaining.is_zero() {
            return Err(io::Error::new(
                ErrorKind::TimedOut,
                "worker cumulative flush deadline exceeded",
            ));
        }
        stream.set_write_timeout(Some(remaining))?;
        match stream.flush() {
            Ok(()) => return Ok(()),
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        }
    }
}

#[derive(Debug)]
struct ResponseHead {
    status: u16,
    content_length: usize,
    headers: BTreeMap<String, String>,
}

fn read_response_head_from(reader: &mut impl Read) -> Result<(ResponseHead, Vec<u8>), LabError> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(HEADER_BYTES).map_err(|_| {
        worker_error(
            DistributedResearchErrorCode::ResourceLimit,
            "worker response header reservation failed",
        )
    })?;
    let mut chunk = [0u8; HEADER_READ_CHUNK_BYTES];
    let end = loop {
        let remaining_cap = HEADER_BYTES - bytes.len();
        if remaining_cap == 0 {
            return Err(worker_error(
                DistributedResearchErrorCode::ResourceLimit,
                "worker response header exceeds its cap",
            ));
        }
        let to_read = chunk.len().min(remaining_cap);
        let read = match reader.read(&mut chunk[..to_read]) {
            Ok(0) => {
                return Err(worker_error(
                    DistributedResearchErrorCode::InvalidRequest,
                    "worker response ended before its header",
                ));
            }
            Ok(n) => n,
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            Err(error) => return Err(io_error("worker response header read failed", error)),
        };
        let prev_len = bytes.len();
        bytes.extend_from_slice(&chunk[..read]);
        let scan_start = prev_len.saturating_sub(3);
        if let Some(rel) = bytes[scan_start..]
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
        {
            break scan_start + rel + 4;
        }
    };
    let text = std::str::from_utf8(&bytes[..end]).map_err(|_| {
        worker_error(
            DistributedResearchErrorCode::InvalidRequest,
            "worker response header is not UTF-8 ASCII",
        )
    })?;
    let mut lines = text[..text.len() - 4].split("\r\n");
    let status_line = lines.next().unwrap_or_default();
    let mut status_parts = status_line.split(' ');
    if status_parts.next() != Some("HTTP/1.1") {
        return Err(worker_error(
            DistributedResearchErrorCode::InvalidRequest,
            "worker response uses an unsupported HTTP version",
        ));
    }
    let status = status_parts
        .next()
        .and_then(|value| value.parse::<u16>().ok())
        .ok_or_else(|| {
            worker_error(
                DistributedResearchErrorCode::InvalidRequest,
                "worker response status is invalid",
            )
        })?;
    let mut headers = BTreeMap::new();
    for line in lines {
        let (name, value) = line.split_once(": ").ok_or_else(|| {
            worker_error(
                DistributedResearchErrorCode::InvalidRequest,
                "worker response header is malformed",
            )
        })?;
        if name.is_empty()
            || name.len() > 64
            || value.len() > 512
            || !name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
            || !value.bytes().all(|byte| (0x21..=0x7e).contains(&byte))
        {
            return Err(worker_error(
                DistributedResearchErrorCode::InvalidRequest,
                "worker response header violates the closed ASCII grammar",
            ));
        }
        if headers
            .insert(name.to_ascii_lowercase(), value.to_string())
            .is_some()
        {
            return Err(worker_error(
                DistributedResearchErrorCode::InvalidRequest,
                "worker response contains a duplicate header",
            ));
        }
    }
    let content_length = headers
        .get("content-length")
        .and_then(|value| value.parse::<usize>().ok())
        .ok_or_else(|| {
            worker_error(
                DistributedResearchErrorCode::InvalidRequest,
                "worker response Content-Length is invalid",
            )
        })?;
    let body_prefix = bytes[end..].to_vec();
    if body_prefix.len() > content_length {
        return Err(worker_error(
            DistributedResearchErrorCode::InvalidRequest,
            "worker response contains trailing bytes past Content-Length",
        ));
    }
    Ok((
        ResponseHead {
            status,
            content_length,
            headers,
        },
        body_prefix,
    ))
}

fn read_response_head(
    stream: &mut TcpStream,
    deadline: Instant,
) -> Result<(ResponseHead, Vec<u8>), LabError> {
    let mut reader = WorkerDeadlineReader::new(stream, deadline);
    read_response_head_from(&mut reader)
}

fn read_response_body(
    stream: &mut TcpStream,
    head: &ResponseHead,
    body_prefix: Vec<u8>,
    maximum: usize,
    deadline: Instant,
) -> Result<Vec<u8>, LabError> {
    if head.content_length > maximum {
        return Err(worker_error(
            DistributedResearchErrorCode::ResourceLimit,
            "worker response body exceeds its cap",
        ));
    }
    let mut body = Vec::new();
    body.try_reserve_exact(head.content_length).map_err(|_| {
        worker_error(
            DistributedResearchErrorCode::ResourceLimit,
            "worker response body reservation failed",
        )
    })?;
    let prefix_len = body_prefix.len();
    body.extend_from_slice(&body_prefix);
    if prefix_len == head.content_length {
        return Ok(body);
    }
    body.resize(head.content_length, 0);
    let mut reader = WorkerDeadlineReader::new(stream, deadline);
    reader
        .read_exact(&mut body[prefix_len..])
        .map_err(|error| io_error("worker response body read failed", error))?;
    Ok(body)
}

fn finish_json<T: DeserializeOwned>(
    stream: &mut TcpStream,
    maximum: usize,
    deadline: Instant,
) -> Result<T, LabError> {
    let (head, body_prefix) = read_response_head(stream, deadline)?;
    let body = read_response_body(stream, &head, body_prefix, maximum, deadline)?;
    if head.status != 200 {
        let error: DistributedResearchErrorBody = decode_json(&body, ERROR_BYTES)?;
        return Err(worker_error(error.code, error.detail));
    }
    if head.headers.len() != 3
        || head.headers.get("connection").map(String::as_str) != Some("close")
        || head.headers.get("content-type").map(String::as_str) != Some("application/json")
    {
        return Err(worker_error(
            DistributedResearchErrorCode::InvalidRequest,
            "worker JSON response header roster differs from the protocol",
        ));
    }
    decode_json(&body, maximum)
}

#[derive(Clone)]
struct ResearchHttpClient {
    candidates: Vec<SocketAddr>,
    credential: Arc<WorkerCredential>,
}

struct WorkerCredential(SecretBytes);

impl WorkerCredential {
    fn as_bytes(&self) -> &[u8] {
        self.0.as_slice()
    }
}

struct RequestStart<'a> {
    host: &'a str,
    method: &'a str,
    path: &'a str,
    content_type: Option<&'a str>,
    content_length: usize,
    extra: &'a [(&'a str, String)],
}

impl ResearchHttpClient {
    fn new(
        config: &ResearchWorkerLaunchConfig,
        credential: Arc<WorkerCredential>,
    ) -> Result<Self, LabError> {
        let endpoint = parse_loopback_http_endpoint(&config.endpoint)?;
        let candidates = endpoint.socket_addrs();
        if candidates.is_empty() {
            return Err(worker_error(
                DistributedResearchErrorCode::InvalidRequest,
                "worker endpoint did not resolve to loopback",
            ));
        }
        Ok(Self {
            candidates,
            credential,
        })
    }

    fn connect(&self, deadline: Instant) -> Result<(TcpStream, String), LabError> {
        let mut last_error: Option<io::Error> = None;
        for &address in &self.candidates {
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                return Err(io_error(
                    "worker connect failed",
                    "cumulative deadline expired before connect",
                ));
            };
            if remaining.is_zero() {
                return Err(io_error(
                    "worker connect failed",
                    "cumulative deadline expired before connect",
                ));
            }
            match TcpStream::connect_timeout(&address, remaining.min(CONNECT_TIMEOUT)) {
                Ok(stream) => return Ok((stream, address.to_string())),
                Err(error) => last_error = Some(error),
            }
        }
        Err(io_error(
            "worker connect failed",
            last_error
                .map(|error| error.to_string())
                .unwrap_or_else(|| "no loopback address reachable".to_string()),
        ))
    }

    fn write_start(
        &self,
        stream: &mut TcpStream,
        spec: &RequestStart<'_>,
        deadline: Instant,
    ) -> Result<(), LabError> {
        let prefix = format!(
            "{} {} HTTP/1.1\r\nAuthorization: Bearer ",
            spec.method, spec.path
        );
        write_all_deadline(stream, prefix.as_bytes(), deadline)
            .and_then(|()| write_all_deadline(stream, self.credential.as_bytes(), deadline))
            .map_err(|error| io_error("worker request authorization write failed", error))?;
        let mut tail = format!("\r\nContent-Length: {}\r\n", spec.content_length);
        if let Some(content_type) = spec.content_type {
            tail.push_str("Content-Type: ");
            tail.push_str(content_type);
            tail.push_str("\r\n");
        }
        tail.push_str("Host: ");
        tail.push_str(spec.host);
        tail.push_str("\r\n");
        for (name, value) in spec.extra {
            tail.push_str(name);
            tail.push_str(": ");
            tail.push_str(value);
            tail.push_str("\r\n");
        }
        tail.push_str("\r\n");
        write_all_deadline(stream, tail.as_bytes(), deadline)
            .map_err(|error| io_error("worker request header write failed", error))
    }

    fn post<Req: Serialize, Resp: DeserializeOwned>(
        &self,
        path: &str,
        request: &Req,
        maximum: usize,
    ) -> Result<Resp, LabError> {
        let body = serde_json::to_vec(request).map_err(|error| {
            worker_error(
                DistributedResearchErrorCode::Internal,
                format!("worker request encoding failed: {error}"),
            )
        })?;
        if body.len() > maximum {
            return Err(worker_error(
                DistributedResearchErrorCode::ResourceLimit,
                "worker request exceeds its endpoint cap",
            ));
        }
        let deadline = Instant::now() + CONTROL_DEADLINE;
        let (mut stream, host) = self.connect(deadline)?;
        self.write_start(
            &mut stream,
            &RequestStart {
                host: &host,
                method: "POST",
                path,
                content_type: Some("application/json"),
                content_length: body.len(),
                extra: &[],
            },
            deadline,
        )?;
        write_all_deadline(&mut stream, &body, deadline)
            .map_err(|error| io_error("worker request body write failed", error))?;
        flush_deadline(&mut stream, deadline)
            .map_err(|error| io_error("worker request flush failed", error))?;
        finish_json(&mut stream, maximum, deadline)
    }

    fn authorization_headers(lease: &ResearchTaskLease) -> [(&'static str, String); 5] {
        [
            (
                "X-Alfars-Coordinator-Generation",
                lease.coordinator_generation.to_string(),
            ),
            ("X-Alfars-Fencing-Epoch", lease.fencing_epoch.to_string()),
            ("X-Alfars-Format-Version", FORMAT_VERSION.to_string()),
            (
                "X-Alfars-Task-Fingerprint",
                lease.envelope.fingerprint.clone(),
            ),
            (
                "X-Alfars-Worker-Session-Id",
                lease.worker_session_id.as_str().to_string(),
            ),
        ]
    }

    fn download(
        &self,
        lease: &ResearchTaskLease,
        descriptor: &ResearchTransferBlobDescriptor,
        cache: &ResearchTransferStore,
    ) -> Result<(), LabError> {
        if cache.open_blob(descriptor).is_ok() {
            return Ok(());
        }
        let path = format!(
            "/v1/tasks/{}/blobs/{}",
            lease.envelope.task_id.as_str(),
            descriptor.sha256
        );
        let deadline = Instant::now() + BLOB_DEADLINE;
        let (mut stream, host) = self.connect(deadline)?;
        let extra = Self::authorization_headers(lease);
        self.write_start(
            &mut stream,
            &RequestStart {
                host: &host,
                method: "GET",
                path: &path,
                content_type: None,
                content_length: 0,
                extra: &extra,
            },
            deadline,
        )?;
        flush_deadline(&mut stream, deadline)
            .map_err(|error| io_error("worker blob GET flush failed", error))?;
        let (head, body_prefix) = read_response_head(&mut stream, deadline)?;
        if head.status != 200 {
            let body = read_response_body(&mut stream, &head, body_prefix, ERROR_BYTES, deadline)?;
            let error: DistributedResearchErrorBody = decode_json(&body, ERROR_BYTES)?;
            return Err(worker_error(error.code, error.detail));
        }
        if head.content_length != usize::try_from(descriptor.byte_len).unwrap_or(usize::MAX)
            || head.headers.len() != 5
            || head.headers.get("connection").map(String::as_str) != Some("close")
            || head.headers.get("content-type").map(String::as_str)
                != Some("application/octet-stream")
            || head.headers.get("x-alfars-sha256") != Some(&descriptor.sha256)
            || head.headers.get("x-alfars-media-type").map(String::as_str)
                != Some(descriptor.media_type.as_str())
        {
            return Err(worker_error(
                DistributedResearchErrorCode::Integrity,
                "worker blob response differs from its descriptor",
            ));
        }
        let deadline_reader = WorkerDeadlineReader::new(&mut stream, deadline);
        let mut body = Cursor::new(body_prefix)
            .chain(deadline_reader)
            .take(descriptor.byte_len);
        cache.admit(descriptor, &mut body)?;
        Ok(())
    }

    fn upload(
        &self,
        lease: &ResearchTaskLease,
        descriptor: &ResearchTransferBlobDescriptor,
        bytes: &[u8],
    ) -> Result<ResearchBlobUploadReceipt, LabError> {
        if bytes.len() != usize::try_from(descriptor.byte_len).unwrap_or(usize::MAX)
            || sha256_hex_bytes(bytes)? != descriptor.sha256
        {
            return Err(worker_error(
                DistributedResearchErrorCode::Integrity,
                "worker upload bytes differ from their descriptor",
            ));
        }
        let path = format!(
            "/v1/tasks/{}/blobs/{}",
            lease.envelope.task_id.as_str(),
            descriptor.sha256
        );
        let mut extra = Self::authorization_headers(lease).to_vec();
        extra.push((
            "X-Alfars-Media-Type",
            descriptor.media_type.as_str().to_string(),
        ));
        extra.push(("X-Alfars-SHA256", descriptor.sha256.clone()));
        extra.sort_unstable_by(|left, right| left.0.cmp(right.0));
        let deadline = Instant::now() + BLOB_DEADLINE;
        let (mut stream, host) = self.connect(deadline)?;
        self.write_start(
            &mut stream,
            &RequestStart {
                host: &host,
                method: "PUT",
                path: &path,
                content_type: Some("application/octet-stream"),
                content_length: bytes.len(),
                extra: &extra,
            },
            deadline,
        )?;
        write_all_deadline(&mut stream, bytes, deadline)
            .map_err(|error| io_error("worker blob PUT body failed", error))?;
        flush_deadline(&mut stream, deadline)
            .map_err(|error| io_error("worker blob PUT flush failed", error))?;
        finish_json(&mut stream, CONTROL_BYTES, deadline)
    }
}

fn base64url_index(byte: u8) -> Option<u8> {
    match byte {
        b'A'..=b'Z' => Some(byte - b'A'),
        b'a'..=b'z' => Some(byte - b'a' + 26),
        b'0'..=b'9' => Some(byte - b'0' + 52),
        b'-' => Some(62),
        b'_' => Some(63),
        _ => None,
    }
}

fn read_credential(path: &Path) -> Result<Arc<WorkerCredential>, LabError> {
    const WORKER_CREDENTIAL_POLICY: CredentialReadPolicy = CredentialReadPolicy {
        max_bytes: 43,
        allowed_unix_modes: &[0o600],
        require_same_owner: true,
        reject_nul_bytes: false,
    };

    let raw = read_secret_bytes(path, &WORKER_CREDENTIAL_POLICY).map_err(|error| match error {
        PersistenceError::LimitExceeded(_) => worker_error(
            DistributedResearchErrorCode::InvalidRequest,
            "worker credential must be the canonical unpadded base64url encoding of 32 bytes",
        ),
        other => worker_error(
            DistributedResearchErrorCode::InvalidRequest,
            format!("worker credential protection failed: {other}"),
        ),
    })?;
    let bytes = raw.as_slice();
    if bytes.len() != 43
        || !bytes
            .iter()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
        || base64url_index(bytes[42]).is_none_or(|value| value & 0b11 != 0)
    {
        return Err(worker_error(
            DistributedResearchErrorCode::InvalidRequest,
            "worker credential must be the canonical unpadded base64url encoding of 32 bytes",
        ));
    }
    Ok(Arc::new(WorkerCredential(raw)))
}

fn sha256_reader(mut reader: impl Read) -> Result<String, LabError> {
    let mut sink = Sha256Sink::new();
    let mut buffer = [0u8; 65_536];
    loop {
        let read = match reader.read(&mut buffer) {
            Ok(0) => break,
            Ok(n) => n,
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            Err(error) => return Err(io_error("worker identity read failed", error)),
        };
        sink.write_all(&buffer[..read])
            .map_err(|error| io_error("worker identity digest failed", error))?;
    }
    Ok(Sha256Hex::<()>::from_bytes(sink.finish().1).into_inner())
}

fn host_worker_os() -> Result<ResearchWorkerOperatingSystem, LabError> {
    if cfg!(target_os = "linux") {
        Ok(ResearchWorkerOperatingSystem::Linux)
    } else if cfg!(target_os = "windows") {
        Ok(ResearchWorkerOperatingSystem::Windows)
    } else {
        Err(worker_error(
            DistributedResearchErrorCode::UnsupportedCapability,
            format!(
                "distributed research worker requires Linux or Windows (found {})",
                std::env::consts::OS
            ),
        ))
    }
}

fn host_worker_architecture() -> Result<ResearchWorkerArchitecture, LabError> {
    if cfg!(target_arch = "x86_64") {
        Ok(ResearchWorkerArchitecture::X86_64)
    } else {
        Err(worker_error(
            DistributedResearchErrorCode::UnsupportedCapability,
            format!(
                "distributed research worker requires x86_64 architecture (found {})",
                std::env::consts::ARCH
            ),
        ))
    }
}

fn open_running_executable() -> Result<File, LabError> {
    #[cfg(target_os = "linux")]
    {
        File::open("/proc/self/exe")
            .map_err(|error| io_error("worker /proc/self/exe open failed", error))
    }
    #[cfg(not(target_os = "linux"))]
    {
        let executable = std::env::current_exe()
            .map_err(|error| io_error("current executable failed", error))?;
        File::open(executable).map_err(|error| io_error("worker binary open failed", error))
    }
}

fn worker_declaration(
    config: &ResearchWorkerLaunchConfig,
) -> Result<ResearchWorkerDeclaration, LabError> {
    let operating_system = host_worker_os()?;
    let architecture = host_worker_architecture()?;
    let binary_sha256 = sha256_reader(open_running_executable()?)?;
    let cargo_lock_sha256 = sha256_hex_bytes(include_bytes!("../../../Cargo.lock"))?;
    let mut feature = Sha256Sink::new();
    feature
        .write_all(b"alfars.research-worker-features.v1\0")
        .and_then(|()| feature.write_all(b"cpu_mine_data_cache_v1\n"))
        .map_err(|error| io_error("worker feature digest failed", error))?;
    #[cfg(feature = "gpu")]
    feature
        .write_all(b"gpu\n")
        .map_err(|error| io_error("worker feature digest failed", error))?;
    let feature_fingerprint = Sha256Hex::<()>::from_bytes(feature.finish().1).into_inner();
    let code_git_hash = alfars_core::provenance::git_hash().to_string();
    if code_git_hash.len() != 40 || !valid_sha256(&cargo_lock_sha256) {
        return Err(worker_error(
            DistributedResearchErrorCode::UnsupportedCapability,
            "worker build identity is not a full Git/Cargo identity",
        ));
    }
    Ok(ResearchWorkerDeclaration {
        format_version: FORMAT_VERSION,
        node_name: config.node_name.clone(),
        build: ResearchWorkerBuild {
            code_git_hash,
            cargo_lock_sha256,
            rustc_semver: alfars_core::provenance::rustc_semver().to_string(),
            feature_fingerprint,
            binary_sha256,
        },
        platform: ResearchWorkerPlatform {
            operating_system,
            architecture,
            pointer_width: usize::BITS as u8,
            compute: ResearchWorkerCompute::Cpu,
        },
        capabilities: config.capabilities.clone(),
        max_concurrent_tasks: config.max_concurrent_tasks,
        max_task_allocation_bytes: config.cache_max_task_allocation_bytes,
    })
}

fn cache_config(config: &ResearchWorkerLaunchConfig) -> ResearchTransferStoreConfig {
    ResearchTransferStoreConfig {
        root: config.cache_root.clone(),
        max_blob_bytes: config.cache_max_blob_bytes,
        max_total_bytes: config.cache_max_total_bytes,
        max_blob_count: config.cache_max_blob_count,
        buffer_bytes: config.cache_buffer_bytes,
        max_task_allocation_bytes: config.cache_max_task_allocation_bytes,
    }
}

fn required_members(
    manifest: &MiningDataSnapshotManifest,
    permitted: &[MiningDateImage],
) -> Result<Vec<ResearchTransferBlobDescriptor>, LabError> {
    let mut ordinals = BTreeSet::new();
    for image in permitted {
        let ordinal = manifest
            .date_images
            .iter()
            .position(|candidate| candidate == image)
            .ok_or_else(|| {
                worker_error(
                    DistributedResearchErrorCode::Integrity,
                    "lease contains a foreign snapshot date image",
                )
            })?;
        ordinals.insert(u32::try_from(ordinal).map_err(|_| {
            worker_error(
                DistributedResearchErrorCode::ResourceLimit,
                "snapshot date image ordinal exceeds u32",
            )
        })?);
    }
    let mut descriptors = Vec::new();
    descriptors
        .try_reserve_exact(manifest.members.len())
        .map_err(|_| {
            worker_error(
                DistributedResearchErrorCode::ResourceLimit,
                "snapshot member descriptor reservation failed",
            )
        })?;
    for member in &manifest.members {
        if ordinals.contains(&member.date_image_ordinal) {
            descriptors.push(ResearchTransferBlobDescriptor {
                format_version: FORMAT_VERSION,
                sha256: member.sha256.clone(),
                byte_len: member.byte_len,
                media_type: ResearchTransferMediaType::DataSnapshotMember,
            });
        }
    }
    Ok(descriptors)
}

fn check_cancelled(cancel: &AtomicBool) -> Result<(), LabError> {
    if cancel.load(Ordering::Acquire) {
        return Err(worker_error(
            DistributedResearchErrorCode::CoordinatorUnavailable,
            "worker task cancelled during shutdown",
        ));
    }
    Ok(())
}

fn execute_and_commit_lease(
    client: ResearchHttpClient,
    cache: ResearchTransferStore,
    lease_state: Arc<Mutex<TaskLeaseState>>,
    commit_gate: Arc<Mutex<()>>,
    cancel: Arc<AtomicBool>,
) -> Result<(), LabError> {
    check_cancelled(&cancel)?;
    let initial_lease = lease_state
        .lock()
        .map_err(|_| {
            worker_error(
                DistributedResearchErrorCode::Internal,
                "worker lease state mutex poisoned",
            )
        })?
        .lease
        .clone();
    client.download(
        &initial_lease,
        &initial_lease.envelope.data_manifest,
        &cache,
    )?;
    check_cancelled(&cancel)?;
    let manifest_bytes = cache.read_blob_exact(
        &initial_lease.envelope.data_manifest,
        initial_lease.envelope.limits.max_task_allocation_bytes,
    )?;
    let manifest = MiningDataSnapshotManifest::decode_canonical(
        &manifest_bytes,
        initial_lease.envelope.limits.max_manifest_bytes,
        initial_lease.envelope.limits.max_task_allocation_bytes,
    )
    .map_err(|error| {
        worker_error(
            DistributedResearchErrorCode::Integrity,
            format!("worker snapshot manifest failed validation: {error}"),
        )
    })?;
    for descriptor in required_members(&manifest, &initial_lease.envelope.permitted_date_images)? {
        check_cancelled(&cancel)?;
        let current_lease = snapshot_lease(&lease_state)?;
        client.download(&current_lease, &descriptor, &cache)?;
    }
    check_cancelled(&cancel)?;
    let payload_lease = snapshot_lease(&lease_state)?;
    client.download(&payload_lease, &payload_lease.envelope.payload, &cache)?;
    check_cancelled(&cancel)?;
    let exec_lease = snapshot_lease(&lease_state)?;
    let executed = execute_cached_research_task(&exec_lease, &cache, None)?;

    // Upload & commit offloaded onto this task's worker thread so the main loop
    // stays responsive and renews sibling task leases on schedule without starvation.
    check_cancelled(&cancel)?;
    let ckpt_lease = snapshot_lease(&lease_state)?;
    client.upload(
        &ckpt_lease,
        &executed.checkpoint.payload,
        &executed.checkpoint_bytes,
    )?;
    check_cancelled(&cancel)?;
    let ckpt_post_lease = snapshot_lease(&lease_state)?;
    let _: ResearchTaskCheckpointReceipt = client.post(
        "/v1/tasks/checkpoint",
        &ResearchTaskCheckpointRequest {
            format_version: FORMAT_VERSION,
            lease: ckpt_post_lease,
            checkpoint: executed.checkpoint,
        },
        CONTROL_BYTES,
    )?;
    check_cancelled(&cancel)?;
    let result_lease = snapshot_lease(&lease_state)?;
    client.upload(
        &result_lease,
        &executed.result.payload,
        &executed.result_bytes,
    )?;
    check_cancelled(&cancel)?;
    let _commit_guard = commit_gate.lock().map_err(|_| {
        worker_error(
            DistributedResearchErrorCode::Internal,
            "worker commit gate mutex poisoned",
        )
    })?;
    check_cancelled(&cancel)?;
    let commit_lease = snapshot_lease(&lease_state)?;
    let _: ResearchTaskReceipt = client.post(
        "/v1/tasks/commit",
        &ResearchTaskCommitRequest {
            format_version: FORMAT_VERSION,
            lease: commit_lease,
            result: executed.result,
        },
        CONTROL_BYTES,
    )?;
    let mut state = lease_state.lock().map_err(|_| {
        worker_error(
            DistributedResearchErrorCode::Internal,
            "worker lease state mutex poisoned",
        )
    })?;
    state.committed = true;
    Ok(())
}

fn snapshot_lease(lease_state: &Mutex<TaskLeaseState>) -> Result<ResearchTaskLease, LabError> {
    lease_state
        .lock()
        .map(|guard| guard.lease.clone())
        .map_err(|_| {
            worker_error(
                DistributedResearchErrorCode::Internal,
                "worker lease state mutex poisoned",
            )
        })
}

fn validate_lease_batch_bound(received: usize, maximum: usize) -> Result<(), LabError> {
    if received > maximum {
        return Err(worker_error(
            DistributedResearchErrorCode::Integrity,
            format!(
                "coordinator returned {received} task leases exceeding requested maximum {maximum}"
            ),
        ));
    }
    Ok(())
}

fn lease_renewal_interval(lease: &ResearchTaskLease) -> Result<StdDuration, LabError> {
    let ttl_micros = lease.lease_ttl.micros();
    let renew_after_micros = lease.renew_after.micros();
    if renew_after_micros == 0 || ttl_micros == 0 || renew_after_micros >= ttl_micros {
        return Err(worker_error(
            DistributedResearchErrorCode::Integrity,
            "leased task timing violates 0 < renew_after < lease_ttl",
        ));
    }
    let interval_micros = renew_after_micros.min(ttl_micros / 2);
    if interval_micros == 0 {
        return Err(worker_error(
            DistributedResearchErrorCode::Integrity,
            "derived lease renewal interval must be positive",
        ));
    }
    Ok(StdDuration::from_micros(interval_micros))
}

fn renew_lease_with_retry<F>(
    mut renew_fn: F,
    renewed_at: Instant,
    lease_ttl: StdDuration,
    retry_backoffs: &[StdDuration],
) -> Result<ResearchTaskRenewResponse, LabError>
where
    F: FnMut() -> Result<ResearchTaskRenewResponse, LabError>,
{
    for &backoff in retry_backoffs {
        match renew_fn() {
            Ok(response) => return Ok(response),
            Err(error) if coordinator_temporarily_unavailable(&error) => {
                let Some(remaining) = lease_ttl.checked_sub(renewed_at.elapsed()) else {
                    return Err(error);
                };
                if remaining.is_zero() {
                    return Err(error);
                }
                std::thread::sleep(backoff.min(remaining));
            }
            Err(error) => return Err(error),
        }
    }
    renew_fn()
}

struct TaskLeaseState {
    lease: ResearchTaskLease,
    committed: bool,
}

struct ActiveTask {
    lease_state: Arc<Mutex<TaskLeaseState>>,
    commit_gate: Arc<Mutex<()>>,
    renew_interval: StdDuration,
    lease_ttl: StdDuration,
    renewed_at: Instant,
    handle: JoinHandle<Result<(), LabError>>,
}

struct ActiveTaskPool {
    tasks: Vec<ActiveTask>,
    cancel: Arc<AtomicBool>,
}

impl ActiveTaskPool {
    fn new() -> Self {
        Self {
            tasks: Vec::new(),
            cancel: Arc::new(AtomicBool::new(false)),
        }
    }
}

impl Drop for ActiveTaskPool {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
        for task in self.tasks.drain(..) {
            let _ = task.handle.join();
        }
    }
}

fn finish_task(active: ActiveTask) -> Result<(), LabError> {
    active.handle.join().map_err(|_| {
        worker_error(
            DistributedResearchErrorCode::Internal,
            "distributed Mine task thread panicked",
        )
    })?
}

pub fn run_research_worker(config_path: &Path) -> Result<(), LabError> {
    let config = load_research_worker_config(config_path)?;
    let credential = read_credential(&config.credential_file)?;
    let client = ResearchHttpClient::new(&config, credential)?;
    let cache = ResearchTransferStore::open(&cache_config(&config))?;
    let declaration = worker_declaration(&config)?;
    let session: ResearchWorkerSession =
        client.post("/v1/workers/register", &declaration, 65_536)?;
    let mut active = ActiveTaskPool::new();
    let mut draining = false;
    let mut last_poll = Instant::now()
        .checked_sub(IDLE_POLL)
        .unwrap_or_else(Instant::now);
    loop {
        // Always renew due active task leases FIRST so finished-task reaping can
        // never starve lease renewal of running sibling tasks.
        for task in &mut active.tasks {
            if !task.handle.is_finished() && task.renewed_at.elapsed() >= task.renew_interval {
                // Skip if the worker thread is actively executing `/v1/tasks/commit`.
                let Ok(_commit_guard) = task.commit_gate.try_lock() else {
                    continue;
                };
                let (lease_snapshot, already_committed) = {
                    let state = task.lease_state.lock().map_err(|_| {
                        worker_error(
                            DistributedResearchErrorCode::Internal,
                            "worker lease state mutex poisoned",
                        )
                    })?;
                    (state.lease.clone(), state.committed)
                };
                if already_committed {
                    continue;
                }
                let response = renew_lease_with_retry(
                    || client.post("/v1/tasks/renew", &lease_snapshot, CONTROL_BYTES),
                    task.renewed_at,
                    task.lease_ttl,
                    &RENEW_RETRY_BACKOFFS,
                )?;
                task.renew_interval = lease_renewal_interval(&response.lease)?;
                task.lease_ttl = StdDuration::from_micros(response.lease.lease_ttl.micros());
                {
                    let mut state = task.lease_state.lock().map_err(|_| {
                        worker_error(
                            DistributedResearchErrorCode::Internal,
                            "worker lease state mutex poisoned",
                        )
                    })?;
                    state.lease = response.lease;
                }
                task.renewed_at = Instant::now();
                draining |= response.directive == ResearchWorkerLeaseDirective::Drain;
            }
        }
        let mut index = 0usize;
        while index < active.tasks.len() {
            if active.tasks[index].handle.is_finished() {
                let completed = active.tasks.swap_remove(index);
                finish_task(completed)?;
            } else {
                index += 1;
            }
        }
        if last_poll.elapsed() >= IDLE_POLL
            && (draining || active.tasks.len() < config.max_concurrent_tasks)
        {
            let maximum = if draining {
                1
            } else {
                config.max_concurrent_tasks - active.tasks.len()
            };
            let response: ResearchWorkerLeaseResponse = match client.post(
                "/v1/tasks/lease",
                &ResearchWorkerLeaseRequest {
                    format_version: FORMAT_VERSION,
                    session_id: session.session_id.clone(),
                    maximum,
                },
                CONTROL_BYTES,
            ) {
                Ok(response) => response,
                Err(error) if coordinator_temporarily_unavailable(&error) => {
                    last_poll = Instant::now();
                    std::thread::sleep(LOOP_TICK);
                    continue;
                }
                Err(error) => return Err(error),
            };
            draining |= response.directive == ResearchWorkerLeaseDirective::Drain;
            if draining && active.tasks.is_empty() && response.drain_receipt.is_some() {
                return Ok(());
            }
            if !draining {
                validate_lease_batch_bound(response.leases.len(), maximum)?;
                for lease in response.leases {
                    let renew_interval = lease_renewal_interval(&lease)?;
                    let lease_ttl = StdDuration::from_micros(lease.lease_ttl.micros());
                    let task_client = client.clone();
                    let task_cache = cache.clone();
                    let lease_state = Arc::new(Mutex::new(TaskLeaseState {
                        lease,
                        committed: false,
                    }));
                    let commit_gate = Arc::new(Mutex::new(()));
                    let task_lease_state = Arc::clone(&lease_state);
                    let task_commit_gate = Arc::clone(&commit_gate);
                    let task_cancel = Arc::clone(&active.cancel);
                    let handle = std::thread::Builder::new()
                        .name(format!("alfars-worker-task-{}", active.tasks.len()))
                        .spawn(move || {
                            execute_and_commit_lease(
                                task_client,
                                task_cache,
                                task_lease_state,
                                task_commit_gate,
                                task_cancel,
                            )
                        })
                        .map_err(|error| io_error("worker task thread spawn failed", error))?;
                    active.tasks.push(ActiveTask {
                        lease_state,
                        commit_gate,
                        renew_interval,
                        lease_ttl,
                        renewed_at: Instant::now(),
                        handle,
                    });
                }
            }
            last_poll = Instant::now();
        }
        std::thread::sleep(LOOP_TICK);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use alfars_contracts::domain_ids::distributed::{
        MiningWaveId, ResearchTaskId, ResearchWorkerSessionId,
    };
    use alfars_core::time::Duration;
    use alfars_data::storage::sources::tushare::mining_snapshot::MiningDataSnapshotId;

    use super::*;
    use crate::types::{DistributedTaskLimits, ResearchTaskEnvelope, ResearchTaskKind};

    fn sample_lease(lease_ttl_micros: u64, renew_after_micros: u64) -> ResearchTaskLease {
        let desc = ResearchTransferBlobDescriptor {
            format_version: 1,
            sha256: "a".repeat(64),
            byte_len: 16,
            media_type: ResearchTransferMediaType::MineDiscoveryPayload,
        };
        let limits = DistributedTaskLimits::new(
            16, 1024, 4096, 4, 4, 8, 8, 32, 1024, 1024, 1024, 2048, 2, 2, 4096,
        )
        .unwrap();
        ResearchTaskLease {
            format_version: 1,
            envelope: ResearchTaskEnvelope {
                format_version: 1,
                task_id: ResearchTaskId::parse("1".repeat(64)).unwrap(),
                wave_id: MiningWaveId::parse("2".repeat(64)).unwrap(),
                kind: ResearchTaskKind::DiscoveryFold,
                ordinal: 0,
                data_snapshot_id: MiningDataSnapshotId::parse("3".repeat(64)).unwrap(),
                data_manifest: desc.clone(),
                permitted_date_images: Vec::new(),
                input_owners: Vec::new(),
                payload: desc,
                required_capability: crate::types::ResearchWorkerCapability::CpuMineDataCacheV1,
                deterministic_seed: 1,
                limits,
                fingerprint: "4".repeat(64),
            },
            worker_session_id: ResearchWorkerSessionId::parse("5".repeat(64)).unwrap(),
            fencing_epoch: 1,
            coordinator_generation: 1,
            lease_ttl: Duration::from_micros(lease_ttl_micros),
            renew_after: Duration::from_micros(renew_after_micros),
        }
    }

    #[test]
    fn distributed_worker_media_names_are_closed() {
        assert_eq!(
            ResearchTransferMediaType::DataSnapshotManifest.as_str(),
            "data_snapshot_manifest"
        );
        assert_eq!(
            ResearchTransferMediaType::MineDiscoveryResult.as_str(),
            "mine_discovery_result"
        );
    }

    #[test]
    fn lease_renewal_interval_uses_min_of_renew_after_and_half_ttl() {
        let standard = sample_lease(300_000_000, 100_000_000);
        assert_eq!(
            lease_renewal_interval(&standard).unwrap(),
            StdDuration::from_secs(100)
        );
        let late_renew = sample_lease(300_000_000, 200_000_000);
        assert_eq!(
            lease_renewal_interval(&late_renew).unwrap(),
            StdDuration::from_secs(150)
        );
        assert!(lease_renewal_interval(&sample_lease(300_000_000, 0)).is_err());
        assert!(lease_renewal_interval(&sample_lease(300_000_000, 300_000_000)).is_err());
    }

    #[test]
    fn renew_lease_retries_transient_unavailable_up_to_three_attempts_only() {
        let lease = sample_lease(300_000_000, 100_000_000);
        let fast_backoffs = [StdDuration::from_millis(1), StdDuration::from_millis(1)];

        // Succeeds on 3rd attempt after two transient CoordinatorUnavailable errors.
        let attempts = AtomicUsize::new(0);
        let resp = renew_lease_with_retry(
            || {
                let n = attempts.fetch_add(1, Ordering::AcqRel);
                if n < 2 {
                    Err(worker_error(
                        DistributedResearchErrorCode::CoordinatorUnavailable,
                        "transient disconnect",
                    ))
                } else {
                    Ok(ResearchTaskRenewResponse {
                        format_version: 1,
                        directive: ResearchWorkerLeaseDirective::Continue,
                        lease: lease.clone(),
                    })
                }
            },
            Instant::now(),
            StdDuration::from_secs(10),
            &fast_backoffs,
        )
        .unwrap();
        assert_eq!(attempts.load(Ordering::Acquire), 3);
        assert_eq!(resp.directive, ResearchWorkerLeaseDirective::Continue);

        // Non-transient StaleFence fails immediately on attempt 1 without retry.
        let non_transient_attempts = AtomicUsize::new(0);
        let err = renew_lease_with_retry(
            || {
                non_transient_attempts.fetch_add(1, Ordering::AcqRel);
                Err(worker_error(
                    DistributedResearchErrorCode::StaleFence,
                    "fenced",
                ))
            },
            Instant::now(),
            StdDuration::from_secs(10),
            &fast_backoffs,
        )
        .unwrap_err();
        assert_eq!(non_transient_attempts.load(Ordering::Acquire), 1);
        assert!(matches!(
            err,
            LabError::DistributedResearch {
                code: DistributedResearchErrorCode::StaleFence,
                ..
            }
        ));
    }

    #[test]
    fn active_task_pool_drop_sets_cancel_flag_before_joining_threads() {
        let saw_cancel = Arc::new(AtomicBool::new(false));
        let worker_saw_cancel = Arc::clone(&saw_cancel);
        {
            let mut pool = ActiveTaskPool::new();
            let lease = sample_lease(300_000_000, 100_000_000);
            let task_cancel = Arc::clone(&pool.cancel);
            pool.tasks.push(ActiveTask {
                lease_state: Arc::new(Mutex::new(TaskLeaseState {
                    lease,
                    committed: false,
                })),
                commit_gate: Arc::new(Mutex::new(())),
                renew_interval: StdDuration::from_secs(100),
                lease_ttl: StdDuration::from_secs(300),
                renewed_at: Instant::now(),
                handle: std::thread::Builder::new()
                    .name("alfars-worker-cancel-test".into())
                    .spawn(move || {
                        while !task_cancel.load(Ordering::Acquire) {
                            std::thread::sleep(StdDuration::from_millis(5));
                        }
                        worker_saw_cancel.store(true, Ordering::Release);
                        check_cancelled(&task_cancel)
                    })
                    .unwrap(),
            });
            // Drop pool immediately: must flip `cancel` before calling `handle.join()`.
        }
        assert!(saw_cancel.load(Ordering::Acquire));
    }

    #[test]
    fn validate_lease_batch_bound_rejects_oversized_coordinator_response() {
        assert!(validate_lease_batch_bound(0, 2).is_ok());
        assert!(validate_lease_batch_bound(2, 2).is_ok());
        let err = validate_lease_batch_bound(3, 2).unwrap_err();
        assert!(matches!(
            err,
            LabError::DistributedResearch {
                code: DistributedResearchErrorCode::Integrity,
                ..
            }
        ));
    }

    #[test]
    fn worker_response_head_handles_chunked_crlf_and_body_prefix() {
        let raw = b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 4\r\nContent-Type: application/json\r\n\r\nnull";
        let split = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        for offset in [split + 1, split + 2, split + 3] {
            let mut reader = Cursor::new(&raw[..offset]).chain(Cursor::new(&raw[offset..]));
            let (head, prefix) = read_response_head_from(&mut reader).unwrap();
            assert_eq!(head.status, 200);
            assert_eq!(head.content_length, 4);
            assert_eq!(
                head.headers.get("connection").map(String::as_str),
                Some("close")
            );
            assert_eq!(prefix, b"null");
        }
    }

    #[cfg(unix)]
    #[test]
    fn distributed_worker_credential_binds_one_nofollow_handle() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let root = tempfile::tempdir().unwrap();
        let credential = root.path().join("credential");
        std::fs::write(&credential, b"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA").unwrap();
        std::fs::set_permissions(&credential, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(
            read_credential(&credential).unwrap().as_bytes(),
            b"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        );

        std::fs::write(&credential, b"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAB").unwrap();
        assert!(matches!(
            read_credential(&credential),
            Err(LabError::DistributedResearch {
                code: DistributedResearchErrorCode::InvalidRequest,
                detail,
            }) if detail.contains("canonical unpadded base64url")
        ));
        std::fs::write(&credential, b"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA").unwrap();

        let hard_link = root.path().join("credential.link");
        std::fs::hard_link(&credential, &hard_link).unwrap();
        assert!(matches!(
            read_credential(&credential),
            Err(LabError::DistributedResearch {
                code: DistributedResearchErrorCode::InvalidRequest,
                detail,
            }) if detail.contains("one link")
        ));
        std::fs::remove_file(hard_link).unwrap();

        let symbolic_link = root.path().join("credential.symlink");
        symlink(&credential, &symbolic_link).unwrap();
        assert!(matches!(
            read_credential(&symbolic_link),
            Err(LabError::DistributedResearch {
                code: DistributedResearchErrorCode::InvalidRequest,
                ..
            })
        ));
    }

    #[cfg(windows)]
    #[test]
    fn distributed_worker_rejects_credential_filesystem_before_connect() {
        fn toml_path(path: &Path) -> String {
            path.display().to_string().replace('\\', "\\\\")
        }

        let root = tempfile::tempdir().unwrap();
        let credential = root.path().join("credential");
        std::fs::write(&credential, b"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA").unwrap();
        let linked = root.path().join("credential.link");
        std::fs::hard_link(&credential, linked).unwrap();
        let config_path = root.path().join("worker.toml");
        let config = format!(
            r#"[distributed_worker]
format_version = 1
node_name = "windows-contract-probe"
endpoint = "http://127.0.0.1:9/"
credential_file = "{}"
cache_root = "{}"
cache_max_blob_bytes = 1024
cache_max_total_bytes = 2048
cache_max_blob_count = 2
cache_buffer_bytes = 4096
cache_max_task_allocation_bytes = 8192
max_concurrent_tasks = 1
capabilities = ["cpu_mine_data_cache_v1"]
"#,
            toml_path(&credential),
            toml_path(root.path()),
        );
        std::fs::write(&config_path, config).unwrap();

        assert!(matches!(
            run_research_worker(&config_path),
            Err(LabError::DistributedResearch {
                code: DistributedResearchErrorCode::InvalidRequest,
                detail,
            }) if detail.contains("credential protection failed")
                && detail.contains("exactly one link")
        ));

        std::fs::remove_file(root.path().join("credential.link")).unwrap();
        alfars_persistence::fs::windows::secure_test_credential(&credential).unwrap();
        alfars_persistence::fs::windows::secure_test_cache_root_read_only(root.path()).unwrap();
        assert!(matches!(
            run_research_worker(&config_path),
            Err(LabError::DistributedResearch {
                code: DistributedResearchErrorCode::UnsupportedCapability,
                detail,
            }) if detail.contains("DACL is not the exact protected current-user grant")
        ));
        alfars_persistence::fs::windows::secure_test_cache_root(root.path()).unwrap();
    }
}
