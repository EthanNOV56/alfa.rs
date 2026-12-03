//! Headless distributed research worker over the bounded loopback wire.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::path::Path;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration as StdDuration, Instant};

use serde::Serialize;
use serde::de::DeserializeOwned;
use sha2::{Digest, Sha256};
use zeroize::Zeroizing;

use super::distributed_golden4_worker::{Golden4WorkerControl, Golden4WorkerDirective};
use super::distributed_research::{
    ExecutedResearchTask, ResearchWorkerLaunchConfig, execute_cached_research_task,
    load_research_worker_config,
};
use super::{
    DistributedResearchErrorBody, DistributedResearchErrorCode, LabError,
    ResearchBlobUploadReceipt, ResearchTaskCheckpointRequest, ResearchTaskCommitRequest,
    ResearchTaskLease, ResearchTaskRenewResponse, ResearchWorkerArchitecture, ResearchWorkerBuild,
    ResearchWorkerCompute, ResearchWorkerDeclaration, ResearchWorkerLeaseDirective,
    ResearchWorkerLeaseRequest, ResearchWorkerLeaseResponse, ResearchWorkerOperatingSystem,
    ResearchWorkerPlatform, ResearchWorkerSession,
};
use alfars_core::resource::{
    AllocationLedger, BoundedJsonLimits, FixedNodeProbe, parse_bounded_json,
};
use alfars_data::{MiningDataSnapshotManifest, MiningDateImage};
use alfars_persistence::{
    ResearchTransferBlobDescriptor, ResearchTransferMediaType, ResearchTransferStore,
    ResearchTransferStoreConfig,
};

const FORMAT_VERSION: u16 = 1;
const HEADER_BYTES: usize = 4_608;
const ERROR_BYTES: usize = 8_192;
const CONTROL_BYTES: usize = 16_777_216;
const CONTROL_TIMEOUT: StdDuration = StdDuration::from_secs(5);
const BLOB_TIMEOUT: StdDuration = StdDuration::from_secs(100);
const IDLE_POLL: StdDuration = StdDuration::from_secs(1);
const LOOP_TICK: StdDuration = StdDuration::from_millis(100);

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

fn media_name(media: ResearchTransferMediaType) -> &'static str {
    match media {
        ResearchTransferMediaType::DataSnapshotManifest => "data_snapshot_manifest",
        ResearchTransferMediaType::DataSnapshotMember => "data_snapshot_member",
        ResearchTransferMediaType::MineDiscoveryPayload => "mine_discovery_payload",
        ResearchTransferMediaType::MineDiscoveryCheckpoint => "mine_discovery_checkpoint",
        ResearchTransferMediaType::MineDiscoveryResult => "mine_discovery_result",
    }
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn decode_json<T: DeserializeOwned>(bytes: &[u8], maximum: usize) -> Result<T, LabError> {
    if bytes.len() > maximum {
        return Err(worker_error(
            DistributedResearchErrorCode::ResourceLimit,
            "worker response exceeds its byte cap",
        ));
    }
    let mut ledger = AllocationLedger::new(maximum);
    let value = parse_bounded_json(
        bytes,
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
        worker_error(
            DistributedResearchErrorCode::InvalidRequest,
            format!("bounded worker response parse failed: {error}"),
        )
    })?;
    value
        .deserialize_owned(&mut ledger, &mut FixedNodeProbe::disabled())
        .map_err(|error| {
            worker_error(
                DistributedResearchErrorCode::InvalidRequest,
                format!("bounded worker response decode failed: {error}"),
            )
        })
}

#[derive(Debug)]
struct ResponseHead {
    status: u16,
    content_length: usize,
    headers: BTreeMap<String, String>,
}

#[derive(Clone)]
struct ResearchHttpClient {
    address: SocketAddr,
    host: String,
    credential: Arc<WorkerCredential>,
}

struct WorkerCredential(Zeroizing<[u8; 43]>);

impl WorkerCredential {
    fn as_bytes(&self) -> &[u8; 43] {
        &self.0
    }
}

impl ResearchHttpClient {
    fn new(
        config: &ResearchWorkerLaunchConfig,
        credential: Arc<WorkerCredential>,
    ) -> Result<Self, LabError> {
        let url = reqwest::Url::parse(&config.endpoint).map_err(|error| {
            worker_error(
                DistributedResearchErrorCode::InvalidRequest,
                format!("worker endpoint is invalid: {error}"),
            )
        })?;
        let host = url.host_str().ok_or_else(|| {
            worker_error(
                DistributedResearchErrorCode::InvalidRequest,
                "worker endpoint host is absent",
            )
        })?;
        let port = url.port_or_known_default().ok_or_else(|| {
            worker_error(
                DistributedResearchErrorCode::InvalidRequest,
                "worker endpoint port is absent",
            )
        })?;
        let address = (host, port)
            .to_socket_addrs()
            .map_err(|error| io_error("worker endpoint resolution failed", error))?
            .find(|address| address.ip().is_loopback())
            .ok_or_else(|| {
                worker_error(
                    DistributedResearchErrorCode::InvalidRequest,
                    "worker endpoint did not resolve to loopback",
                )
            })?;
        let host = address.to_string();
        Ok(Self {
            address,
            host,
            credential,
        })
    }

    fn connect(&self, timeout: StdDuration) -> Result<TcpStream, LabError> {
        let stream = TcpStream::connect_timeout(&self.address, CONTROL_TIMEOUT)
            .map_err(|error| io_error("worker connect failed", error))?;
        stream
            .set_read_timeout(Some(timeout))
            .map_err(|error| io_error("worker read-timeout setup failed", error))?;
        stream
            .set_write_timeout(Some(timeout))
            .map_err(|error| io_error("worker write-timeout setup failed", error))?;
        Ok(stream)
    }

    fn write_start(
        &self,
        stream: &mut TcpStream,
        method: &str,
        path: &str,
        content_type: Option<&str>,
        content_length: usize,
        extra: &[(&str, String)],
    ) -> Result<(), LabError> {
        write!(stream, "{method} {path} HTTP/1.1\r\n")
            .map_err(|error| io_error("worker request start write failed", error))?;
        stream
            .write_all(b"Authorization: Bearer ")
            .and_then(|()| stream.write_all(self.credential.as_bytes()))
            .and_then(|()| stream.write_all(b"\r\n"))
            .map_err(|error| io_error("worker request authorization write failed", error))?;
        write!(stream, "Content-Length: {content_length}\r\n")
            .map_err(|error| io_error("worker request content-length write failed", error))?;
        if let Some(content_type) = content_type {
            write!(stream, "Content-Type: {content_type}\r\n")
                .map_err(|error| io_error("worker request content-type write failed", error))?;
        }
        write!(stream, "Host: {}\r\n", self.host)
            .map_err(|error| io_error("worker request host write failed", error))?;
        for (name, value) in extra {
            write!(stream, "{name}: {value}\r\n")
                .map_err(|error| io_error("worker request header write failed", error))?;
        }
        stream
            .write_all(b"\r\n")
            .map_err(|error| io_error("worker request header termination failed", error))
    }

    fn read_head(&self, stream: &mut TcpStream) -> Result<ResponseHead, LabError> {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(HEADER_BYTES).map_err(|_| {
            worker_error(
                DistributedResearchErrorCode::ResourceLimit,
                "worker response header reservation failed",
            )
        })?;
        while bytes.len() < HEADER_BYTES {
            let mut byte = [0u8; 1];
            let read = stream
                .read(&mut byte)
                .map_err(|error| io_error("worker response header read failed", error))?;
            if read == 0 {
                return Err(worker_error(
                    DistributedResearchErrorCode::InvalidRequest,
                    "worker response ended before its header",
                ));
            }
            bytes.push(byte[0]);
            if bytes.ends_with(b"\r\n\r\n") {
                break;
            }
        }
        if !bytes.ends_with(b"\r\n\r\n") {
            return Err(worker_error(
                DistributedResearchErrorCode::ResourceLimit,
                "worker response header exceeds its cap",
            ));
        }
        let text = std::str::from_utf8(&bytes).map_err(|_| {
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
        Ok(ResponseHead {
            status,
            content_length,
            headers,
        })
    }

    fn read_body(
        &self,
        stream: &mut TcpStream,
        head: &ResponseHead,
        maximum: usize,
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
        body.resize(head.content_length, 0);
        stream
            .read_exact(&mut body)
            .map_err(|error| io_error("worker response body read failed", error))?;
        Ok(body)
    }

    fn finish_json<T: DeserializeOwned>(
        &self,
        stream: &mut TcpStream,
        maximum: usize,
    ) -> Result<T, LabError> {
        let head = self.read_head(stream)?;
        let body = self.read_body(stream, &head, maximum)?;
        if head.status != 200 {
            let error: DistributedResearchErrorBody = decode_json(&body, ERROR_BYTES)?;
            return Err(worker_error(error.code, error.detail));
        }
        if head.headers.len() != 2
            || head.headers.get("content-type").map(String::as_str) != Some("application/json")
        {
            return Err(worker_error(
                DistributedResearchErrorCode::InvalidRequest,
                "worker JSON response header roster differs from the protocol",
            ));
        }
        decode_json(&body, maximum)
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
        let mut stream = self.connect(CONTROL_TIMEOUT)?;
        self.write_start(
            &mut stream,
            "POST",
            path,
            Some("application/json"),
            body.len(),
            &[],
        )?;
        stream
            .write_all(&body)
            .map_err(|error| io_error("worker request body write failed", error))?;
        stream
            .flush()
            .map_err(|error| io_error("worker request flush failed", error))?;
        self.finish_json(&mut stream, maximum)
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
        let mut stream = self.connect(BLOB_TIMEOUT)?;
        self.write_start(
            &mut stream,
            "GET",
            &path,
            None,
            0,
            &Self::authorization_headers(lease),
        )?;
        stream
            .flush()
            .map_err(|error| io_error("worker blob GET flush failed", error))?;
        let head = self.read_head(&mut stream)?;
        if head.status != 200 {
            let body = self.read_body(&mut stream, &head, ERROR_BYTES)?;
            let error: DistributedResearchErrorBody = decode_json(&body, ERROR_BYTES)?;
            return Err(worker_error(error.code, error.detail));
        }
        if head.content_length != usize::try_from(descriptor.byte_len).unwrap_or(usize::MAX)
            || head.headers.len() != 4
            || head.headers.get("content-type").map(String::as_str)
                != Some("application/octet-stream")
            || head.headers.get("x-alfars-sha256") != Some(&descriptor.sha256)
            || head.headers.get("x-alfars-media-type").map(String::as_str)
                != Some(media_name(descriptor.media_type))
        {
            return Err(worker_error(
                DistributedResearchErrorCode::Integrity,
                "worker blob response differs from its descriptor",
            ));
        }
        let mut body = (&mut stream).take(descriptor.byte_len);
        cache
            .admit(descriptor, &mut body)
            .map_err(super::distributed_research::distributed_persistence_error)?;
        Ok(())
    }

    fn upload(
        &self,
        lease: &ResearchTaskLease,
        descriptor: &ResearchTransferBlobDescriptor,
        bytes: &[u8],
    ) -> Result<ResearchBlobUploadReceipt, LabError> {
        if bytes.len() != usize::try_from(descriptor.byte_len).unwrap_or(usize::MAX)
            || format!("{:x}", Sha256::digest(bytes)) != descriptor.sha256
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
            media_name(descriptor.media_type).to_string(),
        ));
        extra.push(("X-Alfars-SHA256", descriptor.sha256.clone()));
        extra.sort_unstable_by(|left, right| left.0.cmp(right.0));
        let mut stream = self.connect(BLOB_TIMEOUT)?;
        self.write_start(
            &mut stream,
            "PUT",
            &path,
            Some("application/octet-stream"),
            bytes.len(),
            &extra,
        )?;
        stream
            .write_all(bytes)
            .map_err(|error| io_error("worker blob PUT body failed", error))?;
        stream
            .flush()
            .map_err(|error| io_error("worker blob PUT flush failed", error))?;
        self.finish_json(&mut stream, CONTROL_BYTES)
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
    #[cfg(unix)]
    let mut file = {
        use std::os::unix::fs::MetadataExt;

        let path_metadata = std::fs::symlink_metadata(path).map_err(|error| {
            worker_error(
                DistributedResearchErrorCode::InvalidRequest,
                format!("worker credential metadata failed: {error}"),
            )
        })?;
        if !path_metadata.is_file()
            || path_metadata.file_type().is_symlink()
            || path_metadata.mode() & 0o777 != 0o600
            || path_metadata.nlink() != 1
        {
            return Err(worker_error(
                DistributedResearchErrorCode::InvalidRequest,
                "worker credential must be a regular non-symlink mode-0600 file with one link",
            ));
        }

        let fd = rustix::fs::open(
            path,
            rustix::fs::OFlags::RDONLY | rustix::fs::OFlags::NOFOLLOW | rustix::fs::OFlags::CLOEXEC,
            rustix::fs::Mode::empty(),
        )
        .map_err(|error| {
            worker_error(
                DistributedResearchErrorCode::InvalidRequest,
                format!("worker credential no-follow open failed: {error}"),
            )
        })?;
        let file = File::from(fd);
        let opened_metadata = file.metadata().map_err(|error| {
            worker_error(
                DistributedResearchErrorCode::InvalidRequest,
                format!("worker credential opened-handle metadata failed: {error}"),
            )
        })?;
        if !opened_metadata.is_file()
            || opened_metadata.mode() & 0o777 != 0o600
            || opened_metadata.nlink() != 1
            || opened_metadata.dev() != path_metadata.dev()
            || opened_metadata.ino() != path_metadata.ino()
        {
            return Err(worker_error(
                DistributedResearchErrorCode::InvalidRequest,
                "worker credential changed between path admission and opened-handle binding",
            ));
        }
        file
    };
    #[cfg(all(not(unix), not(windows)))]
    let mut file = {
        let metadata = std::fs::symlink_metadata(path).map_err(|error| {
            worker_error(
                DistributedResearchErrorCode::InvalidRequest,
                format!("worker credential metadata failed: {error}"),
            )
        })?;
        if !metadata.is_file() || metadata.file_type().is_symlink() {
            return Err(worker_error(
                DistributedResearchErrorCode::InvalidRequest,
                "worker credential must be a regular non-symlink file",
            ));
        }
        File::open(path).map_err(|error| {
            worker_error(
                DistributedResearchErrorCode::InvalidRequest,
                format!("worker credential open failed: {error}"),
            )
        })?
    };
    #[cfg(windows)]
    let mut file =
        alfars_persistence::windows_worker_fs::open_credential(path).map_err(|error| {
            worker_error(
                DistributedResearchErrorCode::InvalidRequest,
                format!("worker credential protection failed: {error}"),
            )
        })?;
    let mut bytes = Zeroizing::new([0u8; 44]);
    let mut observed = 0usize;
    while observed < bytes.len() {
        let read = file.read(&mut bytes[observed..]).map_err(|error| {
            worker_error(
                DistributedResearchErrorCode::InvalidRequest,
                format!("worker credential read failed: {error}"),
            )
        })?;
        if read == 0 {
            break;
        }
        observed += read;
    }
    if observed != 43
        || !bytes[..43]
            .iter()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
        || base64url_index(bytes[42]).is_none_or(|value| value & 0b11 != 0)
    {
        return Err(worker_error(
            DistributedResearchErrorCode::InvalidRequest,
            "worker credential must be the canonical unpadded base64url encoding of 32 bytes",
        ));
    }
    let mut credential = Zeroizing::new([0u8; 43]);
    credential.copy_from_slice(&bytes[..43]);
    Ok(Arc::new(WorkerCredential(credential)))
}

fn sha256_reader(mut reader: impl Read) -> Result<String, LabError> {
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 65_536];
    loop {
        let read = reader
            .read(&mut buffer)
            .map_err(|error| io_error("worker identity read failed", error))?;
        if read == 0 {
            break;
        }
        hash.update(&buffer[..read]);
    }
    Ok(format!("{:x}", hash.finalize()))
}

fn worker_declaration(
    config: &ResearchWorkerLaunchConfig,
) -> Result<ResearchWorkerDeclaration, LabError> {
    let executable =
        std::env::current_exe().map_err(|error| io_error("current executable failed", error))?;
    let binary_sha256 = sha256_reader(
        File::open(executable).map_err(|error| io_error("worker binary open failed", error))?,
    )?;
    let cargo_lock_sha256 = format!(
        "{:x}",
        Sha256::digest(include_bytes!("../../../Cargo.lock"))
    );
    let mut feature = Sha256::new();
    feature.update(b"alfars.research-worker-features.v1\0");
    feature.update(b"cpu_mine_data_cache_v1\n");
    #[cfg(feature = "gpu")]
    feature.update(b"gpu\n");
    let feature_fingerprint = format!("{:x}", feature.finalize());
    let code_git_hash = alfars_core::build_info::git_hash().to_string();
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
            rustc_semver: alfars_core::build_info::rustc_semver().to_string(),
            feature_fingerprint,
            binary_sha256,
        },
        platform: ResearchWorkerPlatform {
            operating_system: if cfg!(target_os = "windows") {
                ResearchWorkerOperatingSystem::Windows
            } else {
                ResearchWorkerOperatingSystem::Linux
            },
            architecture: ResearchWorkerArchitecture::X86_64,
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

fn read_cached(
    cache: &ResearchTransferStore,
    descriptor: &ResearchTransferBlobDescriptor,
    maximum: usize,
) -> Result<Vec<u8>, LabError> {
    let length = usize::try_from(descriptor.byte_len).map_err(|_| {
        worker_error(
            DistributedResearchErrorCode::ResourceLimit,
            "cached owner length exceeds host width",
        )
    })?;
    if length > maximum {
        return Err(worker_error(
            DistributedResearchErrorCode::ResourceLimit,
            "cached owner exceeds its task cap",
        ));
    }
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(length).map_err(|_| {
        worker_error(
            DistributedResearchErrorCode::ResourceLimit,
            "cached owner reservation failed",
        )
    })?;
    cache
        .open_blob(descriptor)
        .map_err(super::distributed_research::distributed_persistence_error)?
        .read_to_end(&mut bytes)
        .map_err(|error| io_error("cached owner read failed", error))?;
    Ok(bytes)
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

fn execute_lease(
    client: ResearchHttpClient,
    cache: ResearchTransferStore,
    lease: ResearchTaskLease,
) -> Result<ExecutedResearchTask, LabError> {
    client.download(&lease, &lease.envelope.data_manifest, &cache)?;
    let manifest_bytes = read_cached(
        &cache,
        &lease.envelope.data_manifest,
        lease.envelope.limits.max_task_allocation_bytes,
    )?;
    let manifest = MiningDataSnapshotManifest::decode_canonical(
        &manifest_bytes,
        lease.envelope.limits.max_manifest_bytes,
        lease.envelope.limits.max_task_allocation_bytes,
    )
    .map_err(|error| {
        worker_error(
            DistributedResearchErrorCode::Integrity,
            format!("worker snapshot manifest failed validation: {error}"),
        )
    })?;
    for descriptor in required_members(&manifest, &lease.envelope.permitted_date_images)? {
        client.download(&lease, &descriptor, &cache)?;
    }
    client.download(&lease, &lease.envelope.payload, &cache)?;
    execute_cached_research_task(&lease, &cache, None)
}

struct ActiveTask {
    lease: ResearchTaskLease,
    renewed_at: Instant,
    handle: JoinHandle<Result<ExecutedResearchTask, LabError>>,
}

fn finish_task(client: &ResearchHttpClient, active: ActiveTask) -> Result<(), LabError> {
    let executed = active.handle.join().map_err(|_| {
        worker_error(
            DistributedResearchErrorCode::Internal,
            "distributed Mine task thread panicked",
        )
    })??;
    client.upload(
        &active.lease,
        &executed.checkpoint.payload,
        &executed.checkpoint_bytes,
    )?;
    let _: super::ResearchTaskCheckpointReceipt = client.post(
        "/v1/tasks/checkpoint",
        &ResearchTaskCheckpointRequest {
            format_version: FORMAT_VERSION,
            lease: active.lease.clone(),
            checkpoint: executed.checkpoint,
        },
        CONTROL_BYTES,
    )?;
    client.upload(
        &active.lease,
        &executed.result.payload,
        &executed.result_bytes,
    )?;
    let _: super::ResearchTaskReceipt = client.post(
        "/v1/tasks/commit",
        &ResearchTaskCommitRequest {
            format_version: FORMAT_VERSION,
            lease: active.lease,
            result: executed.result,
        },
        CONTROL_BYTES,
    )?;
    Ok(())
}

pub fn run_research_worker(config_path: &Path) -> Result<(), LabError> {
    let config = load_research_worker_config(config_path)?;
    let credential = read_credential(&config.credential_file)?;
    let client = ResearchHttpClient::new(&config, credential)?;
    let cache = ResearchTransferStore::open(&cache_config(&config))
        .map_err(super::distributed_research::distributed_persistence_error)?;
    let declaration = worker_declaration(&config)?;
    let session: ResearchWorkerSession =
        client.post("/v1/workers/register", &declaration, 65_536)?;
    let mut golden4 = Golden4WorkerControl::from_env(&declaration, &session)?;
    let mut active = Vec::<ActiveTask>::new();
    let mut draining = false;
    let mut last_poll = Instant::now()
        .checked_sub(IDLE_POLL)
        .unwrap_or_else(Instant::now);
    loop {
        let mut index = 0usize;
        while index < active.len() {
            if active[index].handle.is_finished() {
                let completed = active.swap_remove(index);
                finish_task(&client, completed)?;
            } else {
                index += 1;
            }
        }
        for task in &mut active {
            if task.renewed_at.elapsed() >= StdDuration::from_secs(95) {
                let response: ResearchTaskRenewResponse =
                    client.post("/v1/tasks/renew", &task.lease, CONTROL_BYTES)?;
                task.lease = response.lease;
                task.renewed_at = Instant::now();
                draining |= response.directive == ResearchWorkerLeaseDirective::Drain;
            }
        }
        if let Some(control) = golden4.as_mut() {
            match control.tick(&cache, active.is_empty())? {
                Golden4WorkerDirective::AllowNetwork => {}
                Golden4WorkerDirective::PollNetworkNow => {
                    last_poll = Instant::now()
                        .checked_sub(IDLE_POLL)
                        .unwrap_or_else(Instant::now);
                }
                Golden4WorkerDirective::HoldNetwork => {
                    std::thread::sleep(LOOP_TICK);
                    continue;
                }
            }
        }
        if last_poll.elapsed() >= IDLE_POLL
            && (draining || active.len() < config.max_concurrent_tasks)
        {
            let maximum = if draining {
                1
            } else {
                config.max_concurrent_tasks - active.len()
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
            if draining && active.is_empty() && response.drain_receipt.is_some() {
                return Ok(());
            }
            if !draining {
                for lease in response.leases {
                    let task_client = client.clone();
                    let task_cache = cache.clone();
                    let task_lease = lease.clone();
                    let handle = std::thread::spawn(move || {
                        execute_lease(task_client, task_cache, task_lease)
                    });
                    active.push(ActiveTask {
                        lease,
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
    use super::*;

    #[test]
    fn distributed_worker_media_names_are_closed() {
        assert_eq!(
            media_name(ResearchTransferMediaType::DataSnapshotManifest),
            "data_snapshot_manifest"
        );
        assert_eq!(
            media_name(ResearchTransferMediaType::MineDiscoveryResult),
            "mine_discovery_result"
        );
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
        alfars_persistence::windows_worker_fs::secure_test_credential(&credential).unwrap();
        alfars_persistence::windows_worker_fs::secure_test_cache_root_read_only(root.path())
            .unwrap();
        assert!(matches!(
            run_research_worker(&config_path),
            Err(LabError::DistributedResearch {
                code: DistributedResearchErrorCode::UnsupportedCapability,
                detail,
            }) if detail.contains("DACL is not the exact protected current-user grant")
        ));
        alfars_persistence::windows_worker_fs::secure_test_cache_root(root.path()).unwrap();
    }
}
