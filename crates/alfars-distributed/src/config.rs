//! Coordinator & worker TOML launch configuration loading and strict zero-`reqwest`
//! loopback `http://` URI parsing (Depth-2a module, ADR-021).

use std::collections::BTreeSet;
use std::net::{Ipv4Addr, Ipv6Addr, SocketAddr};
use std::path::{Component, Path, PathBuf};

use serde::Deserialize;

use alfars_contracts::domain_ids::distributed::DistributedResearchErrorCode;
use alfars_lab::LabError;
#[cfg(target_os = "linux")]
use alfars_persistence::{PersistenceLimits, ResearchLocalPersistenceConfig};

use crate::error::{FORMAT_VERSION, distributed_error, valid_sha256};
use crate::transfer::ResearchTransferStoreConfig;
use crate::types::{
    MAX_AUTHORITY_WORKERS, MAX_LEASE_BATCH, ResearchWorkerBinaryAdmission,
    ResearchWorkerCapability, ResearchWorkerCompatibilityPolicy,
};

const MAX_CONFIG_BYTES: usize = 1_048_576;

#[cfg(unix)]
fn read_toml_file_bounded(path: &Path, stage: &str) -> Result<String, LabError> {
    use std::fs::File;
    use std::io::{ErrorKind, Read};

    use alfars_persistence::fs::unix::{
        UnixOpenFlags, fstat_fd, is_symlink_loop, open_dir_nofollow, openat_fd,
    };

    let file_name = path.file_name().ok_or_else(|| {
        distributed_error(
            DistributedResearchErrorCode::InvalidRequest,
            format!("{stage} read failed: path has no file name"),
        )
    })?;
    let parent = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    let dir_fd = open_dir_nofollow(parent).map_err(|error| {
        distributed_error(
            DistributedResearchErrorCode::InvalidRequest,
            format!("{stage} parent directory open failed: {error}"),
        )
    })?;
    let file_fd = openat_fd(
        &dir_fd,
        file_name,
        UnixOpenFlags::RDONLY | UnixOpenFlags::NOFOLLOW | UnixOpenFlags::CLOEXEC,
        0,
    )
    .map_err(|error| {
        if is_symlink_loop(&error) {
            distributed_error(
                DistributedResearchErrorCode::InvalidRequest,
                format!("{stage} must not be a symlink"),
            )
        } else {
            distributed_error(
                DistributedResearchErrorCode::InvalidRequest,
                format!("{stage} read failed: {error}"),
            )
        }
    })?;
    let stat = fstat_fd(&file_fd).map_err(|error| {
        distributed_error(
            DistributedResearchErrorCode::InvalidRequest,
            format!("{stage} stat failed: {error}"),
        )
    })?;
    if !stat.is_file {
        return Err(distributed_error(
            DistributedResearchErrorCode::InvalidRequest,
            format!("{stage} must be a regular file"),
        ));
    }
    let mut file = File::from(file_fd);
    let mut limited = (&mut file).take((MAX_CONFIG_BYTES as u64).saturating_add(1));
    let mut bytes = Vec::new();
    let mut chunk = [0u8; 8_192];
    loop {
        match limited.read(&mut chunk) {
            Ok(0) => break,
            Ok(read) => {
                if bytes.len().saturating_add(read) > MAX_CONFIG_BYTES {
                    return Err(distributed_error(
                        DistributedResearchErrorCode::ResourceLimit,
                        format!("{stage} exceeds {MAX_CONFIG_BYTES}-byte limit"),
                    ));
                }
                bytes.extend_from_slice(&chunk[..read]);
            }
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            Err(error) => {
                return Err(distributed_error(
                    DistributedResearchErrorCode::InvalidRequest,
                    format!("{stage} read failed: {error}"),
                ));
            }
        }
    }
    String::from_utf8(bytes).map_err(|error| {
        distributed_error(
            DistributedResearchErrorCode::InvalidRequest,
            format!("{stage} is not valid UTF-8: {error}"),
        )
    })
}

#[cfg(windows)]
fn read_toml_file_bounded(path: &Path, stage: &str) -> Result<String, LabError> {
    let mut input =
        alfars_persistence::fs::windows::open_stable_input(path, MAX_CONFIG_BYTES as u64).map_err(
            |detail| {
                let code = if detail.contains("exceeds") {
                    DistributedResearchErrorCode::ResourceLimit
                } else {
                    DistributedResearchErrorCode::InvalidRequest
                };
                distributed_error(code, format!("{stage} read failed: {detail}"))
            },
        )?;
    let bytes = input.read_bytes().map_err(|detail| {
        distributed_error(
            DistributedResearchErrorCode::InvalidRequest,
            format!("{stage} read failed: {detail}"),
        )
    })?;
    String::from_utf8(bytes).map_err(|error| {
        distributed_error(
            DistributedResearchErrorCode::InvalidRequest,
            format!("{stage} is not valid UTF-8: {error}"),
        )
    })
}

#[cfg(all(not(unix), not(windows)))]
fn read_toml_file_bounded(path: &Path, stage: &str) -> Result<String, LabError> {
    use std::io::{ErrorKind, Read};

    let mut file = std::fs::File::open(path).map_err(|error| {
        distributed_error(
            DistributedResearchErrorCode::InvalidRequest,
            format!("{stage} read failed: {error}"),
        )
    })?;
    let mut limited = (&mut file).take((MAX_CONFIG_BYTES as u64).saturating_add(1));
    let mut bytes = Vec::new();
    let mut chunk = [0u8; 8_192];
    loop {
        match limited.read(&mut chunk) {
            Ok(0) => break,
            Ok(read) => {
                if bytes.len().saturating_add(read) > MAX_CONFIG_BYTES {
                    return Err(distributed_error(
                        DistributedResearchErrorCode::ResourceLimit,
                        format!("{stage} exceeds {MAX_CONFIG_BYTES}-byte limit"),
                    ));
                }
                bytes.extend_from_slice(&chunk[..read]);
            }
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            Err(error) => {
                return Err(distributed_error(
                    DistributedResearchErrorCode::InvalidRequest,
                    format!("{stage} read failed: {error}"),
                ));
            }
        }
    }
    String::from_utf8(bytes).map_err(|error| {
        distributed_error(
            DistributedResearchErrorCode::InvalidRequest,
            format!("{stage} is not valid UTF-8: {error}"),
        )
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LoopbackHost {
    Ipv4,
    Ipv6,
    Localhost,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LoopbackHttpEndpoint {
    pub(crate) host: LoopbackHost,
    pub(crate) port: u16,
}

impl LoopbackHttpEndpoint {
    pub(crate) fn socket_addrs(&self) -> Vec<SocketAddr> {
        match self.host {
            LoopbackHost::Ipv4 => vec![SocketAddr::from((Ipv4Addr::LOCALHOST, self.port))],
            LoopbackHost::Ipv6 => vec![SocketAddr::from((Ipv6Addr::LOCALHOST, self.port))],
            LoopbackHost::Localhost => vec![
                SocketAddr::from((Ipv4Addr::LOCALHOST, self.port)),
                SocketAddr::from((Ipv6Addr::LOCALHOST, self.port)),
            ],
        }
    }
}

fn parse_strict_port(raw: &str) -> Result<u16, LabError> {
    if raw.is_empty() || raw.starts_with('0') || !raw.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(distributed_error(
            DistributedResearchErrorCode::InvalidRequest,
            "worker endpoint port must be a canonical non-zero decimal port",
        ));
    }
    raw.parse::<u16>().map_err(|_| {
        distributed_error(
            DistributedResearchErrorCode::InvalidRequest,
            "worker endpoint port is out of range",
        )
    })
}

/// Parses a closed loopback HTTP endpoint of the form
/// `http://(127.0.0.1|localhost|[::1])[:<port>][/]` without `reqwest`.
pub(crate) fn parse_loopback_http_endpoint(raw: &str) -> Result<LoopbackHttpEndpoint, LabError> {
    if raw
        .bytes()
        .any(|byte| !(0x21..0x7f).contains(&byte) || matches!(byte, b'@' | b'?' | b'#'))
    {
        return Err(distributed_error(
            DistributedResearchErrorCode::InvalidRequest,
            "worker endpoint contains forbidden URI characters",
        ));
    }
    let Some(rest) = raw.strip_prefix("http://") else {
        return Err(distributed_error(
            DistributedResearchErrorCode::InvalidRequest,
            "worker endpoint must use lowercase http:// scheme",
        ));
    };
    let authority = match rest.split_once('/') {
        Some((authority, "")) => authority,
        Some(_) => {
            return Err(distributed_error(
                DistributedResearchErrorCode::InvalidRequest,
                "worker endpoint must not contain a non-root path",
            ));
        }
        None => rest,
    };
    if let Some(after_v6) = authority.strip_prefix("[::1]") {
        let port = if after_v6.is_empty() {
            80
        } else if let Some(port_str) = after_v6.strip_prefix(':') {
            parse_strict_port(port_str)?
        } else {
            return Err(distributed_error(
                DistributedResearchErrorCode::InvalidRequest,
                "invalid IPv6 loopback endpoint authority",
            ));
        };
        return Ok(LoopbackHttpEndpoint {
            host: LoopbackHost::Ipv6,
            port,
        });
    }
    if authority.starts_with('[') {
        return Err(distributed_error(
            DistributedResearchErrorCode::InvalidRequest,
            "worker IPv6 endpoint must be [::1]",
        ));
    }
    let (host_str, port) = match authority.split_once(':') {
        Some((host, port_str)) if !port_str.contains(':') => (host, parse_strict_port(port_str)?),
        Some(_) => {
            return Err(distributed_error(
                DistributedResearchErrorCode::InvalidRequest,
                "worker endpoint authority contains malformed colons",
            ));
        }
        None => (authority, 80),
    };
    let host = match host_str {
        "127.0.0.1" => LoopbackHost::Ipv4,
        "localhost" => LoopbackHost::Localhost,
        _ => {
            return Err(distributed_error(
                DistributedResearchErrorCode::InvalidRequest,
                "worker endpoint host must be loopback (127.0.0.1, localhost, or [::1])",
            ));
        }
    };
    Ok(LoopbackHttpEndpoint { host, port })
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ResearchWorkerCredentialAdmission {
    pub(crate) node_name: String,
    pub(crate) credential_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DistributedResearchLaunchConfig {
    pub(crate) format_version: u16,
    pub(crate) listen: String,
    pub(crate) journal_schema: String,
    pub(crate) journal_root: PathBuf,
    pub(crate) journal_max_key_bytes: usize,
    pub(crate) journal_max_record_bytes: u64,
    pub(crate) journal_max_records: usize,
    pub(crate) journal_max_state_bytes: u64,
    pub(crate) journal_max_stale_tmp_entries: usize,
    pub(crate) journal_max_task_allocation_bytes: usize,
    pub(crate) transfer_root: PathBuf,
    pub(crate) transfer_max_blob_bytes: u64,
    pub(crate) transfer_max_total_bytes: u64,
    pub(crate) transfer_max_blob_count: usize,
    pub(crate) transfer_buffer_bytes: usize,
    pub(crate) transfer_max_task_allocation_bytes: usize,
    pub(crate) credential_roster: Vec<ResearchWorkerCredentialAdmission>,
    pub(crate) code_git_hash: String,
    pub(crate) cargo_lock_sha256: String,
    pub(crate) rustc_semver: String,
    pub(crate) feature_fingerprint: String,
    pub(crate) allowed_binaries: Vec<ResearchWorkerBinaryAdmission>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ResearchWorkerLaunchConfig {
    pub(crate) format_version: u16,
    pub(crate) node_name: String,
    pub(crate) endpoint: String,
    pub(crate) credential_file: PathBuf,
    pub(crate) cache_root: PathBuf,
    pub(crate) cache_max_blob_bytes: u64,
    pub(crate) cache_max_total_bytes: u64,
    pub(crate) cache_max_blob_count: usize,
    pub(crate) cache_buffer_bytes: usize,
    pub(crate) cache_max_task_allocation_bytes: usize,
    pub(crate) max_concurrent_tasks: usize,
    pub(crate) capabilities: Vec<ResearchWorkerCapability>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DistributedSharedConfigFile {
    version: u32,
    env: toml::Value,
    instrument: Option<toml::Value>,
    data: toml::Value,
    tushare: Option<toml::Value>,
    paths: Option<toml::Value>,
    mine: Option<toml::Value>,
    factor_warehouse: Option<toml::Value>,
    distributed_research: Option<DistributedResearchLaunchConfig>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkerSharedConfigFile {
    distributed_worker: ResearchWorkerLaunchConfig,
}

pub(crate) fn normalized_node_name(value: &str) -> Option<String> {
    let normalized = value.trim().to_ascii_lowercase();
    (!normalized.is_empty()
        && normalized.len() <= 128
        && normalized.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'-' | b'_' | b'.')
        }))
    .then_some(normalized)
}

pub(crate) fn normalized_absolute(path: &Path) -> bool {
    path.is_absolute()
        && path != Path::new("/")
        && path.components().all(|component| {
            matches!(
                component,
                Component::Prefix(_) | Component::RootDir | Component::Normal(_)
            )
        })
}

impl DistributedResearchLaunchConfig {
    pub(crate) fn worker_policy(&self) -> Result<ResearchWorkerCompatibilityPolicy, LabError> {
        let mut value = ResearchWorkerCompatibilityPolicy {
            format_version: FORMAT_VERSION,
            code_git_hash: self.code_git_hash.clone(),
            cargo_lock_sha256: self.cargo_lock_sha256.clone(),
            rustc_semver: self.rustc_semver.clone(),
            feature_fingerprint: self.feature_fingerprint.clone(),
            allowed_binaries: self.allowed_binaries.clone(),
            deterministic_fingerprint: String::new(),
        };
        value.deterministic_fingerprint = value.identity()?;
        value.validate()?;
        Ok(value)
    }

    pub(crate) fn validate(&mut self) -> Result<(), LabError> {
        let listen = self
            .listen
            .parse::<std::net::SocketAddr>()
            .map_err(|error| {
                distributed_error(
                    DistributedResearchErrorCode::InvalidRequest,
                    format!("invalid distributed listen address: {error}"),
                )
            })?;
        for credential in &mut self.credential_roster {
            credential.node_name =
                normalized_node_name(&credential.node_name).ok_or_else(|| {
                    distributed_error(
                        DistributedResearchErrorCode::InvalidRequest,
                        "invalid credential node name",
                    )
                })?;
        }
        self.credential_roster
            .sort_unstable_by(|left, right| left.node_name.cmp(&right.node_name));
        self.allowed_binaries.sort_unstable();
        let mut unique_credentials = BTreeSet::new();
        let unique_digests = self
            .credential_roster
            .iter()
            .all(|credential| unique_credentials.insert(credential.credential_sha256.as_str()));
        if self.format_version != FORMAT_VERSION
            || !listen.ip().is_loopback()
            || self.journal_schema != "distributed-research-v1"
            || !normalized_absolute(&self.journal_root)
            || !normalized_absolute(&self.transfer_root)
            || self.journal_root == self.transfer_root
            || self.credential_roster.is_empty()
            || self.credential_roster.len() > MAX_AUTHORITY_WORKERS
            || !self
                .credential_roster
                .windows(2)
                .all(|pair| pair[0].node_name < pair[1].node_name)
            || !unique_digests
            || self
                .credential_roster
                .iter()
                .any(|credential| !valid_sha256(&credential.credential_sha256))
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::InvalidRequest,
                "invalid distributed research launch declaration",
            ));
        }
        let transfer = ResearchTransferStoreConfig {
            root: self.transfer_root.clone(),
            max_blob_bytes: self.transfer_max_blob_bytes,
            max_total_bytes: self.transfer_max_total_bytes,
            max_blob_count: self.transfer_max_blob_count,
            buffer_bytes: self.transfer_buffer_bytes,
            max_task_allocation_bytes: self.transfer_max_task_allocation_bytes,
        };
        if self.journal_max_key_bytes == 0
            || self.journal_max_record_bytes == 0
            || self.journal_max_records == 0
            || self.journal_max_state_bytes < self.journal_max_record_bytes
            || self.journal_max_stale_tmp_entries == 0
            || self.journal_max_task_allocation_bytes == 0
        {
            return Err(distributed_error(
                DistributedResearchErrorCode::ResourceLimit,
                "invalid research journal limits",
            ));
        }
        transfer.validate()?;
        self.worker_policy()?;
        Ok(())
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn journal_config(&self) -> ResearchLocalPersistenceConfig {
        ResearchLocalPersistenceConfig {
            root: self.journal_root.clone(),
            limits: PersistenceLimits {
                max_key_bytes: self.journal_max_key_bytes,
                max_record_bytes: self.journal_max_record_bytes,
                max_records: self.journal_max_records,
                max_state_bytes: self.journal_max_state_bytes,
                max_stale_tmp_entries: self.journal_max_stale_tmp_entries,
                max_task_allocation_bytes: self.journal_max_task_allocation_bytes,
            },
        }
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn transfer_config(&self) -> ResearchTransferStoreConfig {
        ResearchTransferStoreConfig {
            root: self.transfer_root.clone(),
            max_blob_bytes: self.transfer_max_blob_bytes,
            max_total_bytes: self.transfer_max_total_bytes,
            max_blob_count: self.transfer_max_blob_count,
            buffer_bytes: self.transfer_buffer_bytes,
            max_task_allocation_bytes: self.transfer_max_task_allocation_bytes,
        }
    }
}

pub(crate) fn load_distributed_research_config(
    path: &Path,
) -> Result<Option<DistributedResearchLaunchConfig>, LabError> {
    let text = read_toml_file_bounded(path, "distributed config")?;
    let shared: DistributedSharedConfigFile = toml::from_str(&text).map_err(|error| {
        distributed_error(
            DistributedResearchErrorCode::InvalidRequest,
            format!("distributed config decode failed: {error}"),
        )
    })?;
    let _ = (
        shared.env,
        shared.instrument,
        shared.data,
        shared.tushare,
        shared.paths,
        shared.mine,
        shared.factor_warehouse,
    );
    if shared.version != 1 {
        return Err(distributed_error(
            DistributedResearchErrorCode::UnsupportedVersion,
            "shared config version must be 1",
        ));
    }
    let Some(mut launch) = shared.distributed_research else {
        return Ok(None);
    };
    launch.validate()?;
    Ok(Some(launch))
}

pub(crate) fn load_research_worker_config(
    path: &Path,
) -> Result<ResearchWorkerLaunchConfig, LabError> {
    let text = read_toml_file_bounded(path, "worker config")?;
    let shared: WorkerSharedConfigFile = toml::from_str(&text).map_err(|error| {
        distributed_error(
            DistributedResearchErrorCode::InvalidRequest,
            format!("worker config decode failed: {error}"),
        )
    })?;
    let value = shared.distributed_worker;
    let endpoint_ok = parse_loopback_http_endpoint(&value.endpoint).is_ok();
    if value.format_version != FORMAT_VERSION
        || normalized_node_name(&value.node_name).as_deref() != Some(value.node_name.as_str())
        || !endpoint_ok
        || !value.credential_file.is_absolute()
        || !normalized_absolute(&value.cache_root)
        || value.max_concurrent_tasks == 0
        || value.max_concurrent_tasks > MAX_LEASE_BATCH
        || value.capabilities != [ResearchWorkerCapability::CpuMineDataCacheV1]
    {
        return Err(distributed_error(
            DistributedResearchErrorCode::InvalidRequest,
            "invalid distributed worker launch declaration",
        ));
    }
    ResearchTransferStoreConfig {
        root: value.cache_root.clone(),
        max_blob_bytes: value.cache_max_blob_bytes,
        max_total_bytes: value.cache_max_total_bytes,
        max_blob_count: value.cache_max_blob_count,
        buffer_bytes: value.cache_buffer_bytes,
        max_task_allocation_bytes: value.cache_max_task_allocation_bytes,
    }
    .validate()?;
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_http_endpoint_parser_accepts_ipv4_ipv6_localhost_and_rejects_invalid() {
        assert_eq!(
            parse_loopback_http_endpoint("http://127.0.0.1:8080/").unwrap(),
            LoopbackHttpEndpoint {
                host: LoopbackHost::Ipv4,
                port: 8080,
            }
        );
        assert_eq!(
            parse_loopback_http_endpoint("http://127.0.0.1").unwrap(),
            LoopbackHttpEndpoint {
                host: LoopbackHost::Ipv4,
                port: 80,
            }
        );
        assert_eq!(
            parse_loopback_http_endpoint("http://[::1]:9000/").unwrap(),
            LoopbackHttpEndpoint {
                host: LoopbackHost::Ipv6,
                port: 9000,
            }
        );
        assert_eq!(
            parse_loopback_http_endpoint("http://[::1]").unwrap(),
            LoopbackHttpEndpoint {
                host: LoopbackHost::Ipv6,
                port: 80,
            }
        );
        let localhost = parse_loopback_http_endpoint("http://localhost:7777/").unwrap();
        assert_eq!(localhost.host, LoopbackHost::Localhost);
        assert_eq!(localhost.port, 7777);
        assert_eq!(
            localhost.socket_addrs(),
            vec![
                SocketAddr::from((Ipv4Addr::LOCALHOST, 7777)),
                SocketAddr::from((Ipv6Addr::LOCALHOST, 7777)),
            ]
        );

        for invalid in [
            "https://127.0.0.1:8080/",
            "HTTP://127.0.0.1:8080/",
            "http://0.0.0.0:8080/",
            "http://127.0.0.2:8080/",
            "http://example.com:8080/",
            "http://::1:8080/",
            "http://[::2]:8080/",
            "http://127.0.0.1:0/",
            "http://127.0.0.1:080/",
            "http://127.0.0.1:99999/",
            "http://127.0.0.1:8080/v1",
            "http://127.0.0.1:8080//",
            "http://user@127.0.0.1:8080/",
            "http://127.0.0.1:8080/?q=1",
            "http://127.0.0.1:8080/#frag",
            "http://127.0.0.1:8080/\n",
        ] {
            assert!(
                parse_loopback_http_endpoint(invalid).is_err(),
                "unexpectedly accepted {invalid:?}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn bounded_toml_loader_rejects_symlink_and_oversize_config() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("real.toml");
        std::fs::write(&target, "version = 1\n[env]\n[data]\n").unwrap();
        assert!(load_distributed_research_config(&target).unwrap().is_none());

        let link = dir.path().join("link.toml");
        symlink(&target, &link).unwrap();
        assert!(matches!(
            load_distributed_research_config(&link),
            Err(LabError::DistributedResearch {
                code: DistributedResearchErrorCode::InvalidRequest,
                detail,
            }) if detail.contains("symlink")
        ));

        let huge = dir.path().join("huge.toml");
        let oversize = vec![b' '; MAX_CONFIG_BYTES + 1];
        std::fs::write(&huge, oversize).unwrap();
        assert!(matches!(
            load_distributed_research_config(&huge),
            Err(LabError::DistributedResearch {
                code: DistributedResearchErrorCode::ResourceLimit,
                ..
            })
        ));
    }
}
