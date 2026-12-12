//! Server configuration, strict `IpAddr` validation, operational bounds,
//! and fail-closed L1 `SecretBytes` authentication loading (Depth 0 leaf).

use std::fmt;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::time::Duration;

use alfars_persistence::fs::credential::SecretBytes;

pub(crate) const DEFAULT_BIND_IP: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);
pub(crate) const DEFAULT_PORT: u16 = 8000;
pub(crate) const MAX_BODY_BYTES: usize = 64 * 1024;
pub(crate) const MAX_JSON_DEPTH: usize = 32;
pub(crate) const MAX_CONCURRENT_REQUESTS: usize = 64;
pub(crate) const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
pub(crate) const MAX_TOKEN_BYTES: usize = 256;
pub(crate) const DEFAULT_TELEMETRY_LIMIT: usize = 100;
pub(crate) const MAX_TELEMETRY_LIMIT: usize = 1_000;
pub(crate) const DEFAULT_WAREHOUSE_LIMIT: usize = 50;
pub(crate) const MAX_WAREHOUSE_LIMIT: usize = 200;

/// Fail-closed startup configuration errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ConfigError {
    InvalidHost(String),
    InvalidPort(String),
    NonLoopbackRequiresToken,
    InvalidToken(&'static str),
    IncompleteWarehouseConfig,
    InvalidAuditWalPath(&'static str),
    InvalidAllowedHost(String),
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHost(msg) => write!(f, "invalid ALFARS_HOST: {msg}"),
            Self::InvalidPort(msg) => write!(f, "invalid ALFARS_PORT: {msg}"),
            Self::NonLoopbackRequiresToken => f.write_str(
                "non-loopback ALFARS_HOST requires ALFARS_SERVER_TOKEN to be configured",
            ),
            Self::InvalidToken(msg) => write!(f, "invalid ALFARS_SERVER_TOKEN: {msg}"),
            Self::IncompleteWarehouseConfig => f.write_str(
                "ALFARS_WAREHOUSE_ROOT and ALFARS_WAREHOUSE_ASSET_CLASS must both be set and non-empty",
            ),
            Self::InvalidAuditWalPath(msg) => write!(f, "invalid ALFARS_AUDIT_WAL_PATH: {msg}"),
            Self::InvalidAllowedHost(msg) => write!(f, "invalid ALFARS_ALLOWED_HOSTS: {msg}"),
        }
    }
}

impl std::error::Error for ConfigError {}

/// Optional read-only `DeclarativeFactorWarehouse` target configured at startup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct WarehouseConfig {
    pub(crate) root: PathBuf,
    pub(crate) asset_class: String,
}

/// Raw environment inputs captured prior to validation (enables deterministic unit testing
/// without mutating process-global environment variables).
#[derive(Default)]
pub(crate) struct RawEnvConfig {
    pub(crate) host: Option<String>,
    pub(crate) port: Option<String>,
    pub(crate) token: Option<String>,
    pub(crate) allowed_hosts: Option<String>,
    pub(crate) warehouse_root: Option<String>,
    pub(crate) warehouse_asset_class: Option<String>,
    pub(crate) audit_wal_path: Option<String>,
}

/// Validated runtime configuration for `alfars-server`.
pub(crate) struct ServerConfig {
    pub(crate) bind_addr: SocketAddr,
    pub(crate) auth_token: Option<SecretBytes>,
    pub(crate) allowed_hosts: Vec<String>,
    pub(crate) warehouse: Option<WarehouseConfig>,
    pub(crate) audit_wal_path: Option<PathBuf>,
    pub(crate) max_concurrent_requests: usize,
    pub(crate) request_timeout: Duration,
}

impl fmt::Debug for ServerConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ServerConfig")
            .field("bind_addr", &self.bind_addr)
            .field(
                "auth_token",
                &self.auth_token.as_ref().map(|_| "SecretBytes([REDACTED])"),
            )
            .field("allowed_hosts", &self.allowed_hosts)
            .field("warehouse", &self.warehouse)
            .field("audit_wal_path", &self.audit_wal_path)
            .field("max_concurrent_requests", &self.max_concurrent_requests)
            .field("request_timeout", &self.request_timeout)
            .finish()
    }
}

impl ServerConfig {
    /// Load and validate configuration from process environment variables.
    pub(crate) fn from_env() -> Result<Self, ConfigError> {
        let raw = RawEnvConfig {
            host: std::env::var("ALFARS_HOST").ok(),
            port: std::env::var("ALFARS_PORT").ok(),
            token: std::env::var("ALFARS_SERVER_TOKEN").ok(),
            allowed_hosts: std::env::var("ALFARS_ALLOWED_HOSTS").ok(),
            warehouse_root: std::env::var("ALFARS_WAREHOUSE_ROOT").ok(),
            warehouse_asset_class: std::env::var("ALFARS_WAREHOUSE_ASSET_CLASS").ok(),
            audit_wal_path: std::env::var("ALFARS_AUDIT_WAL_PATH").ok(),
        };
        Self::from_raw(raw)
    }

    /// Parse and validate explicit raw environment strings fail-closed.
    pub(crate) fn from_raw(raw: RawEnvConfig) -> Result<Self, ConfigError> {
        let ip = match raw.host {
            Some(ref h) => parse_bind_ip(h)?,
            None => DEFAULT_BIND_IP,
        };
        let port = match raw.port {
            Some(ref p) => parse_port(p)?,
            None => DEFAULT_PORT,
        };
        let auth_token = match raw.token {
            Some(tok) => Some(validate_and_wrap_token(tok)?),
            None => {
                if !ip.is_loopback() {
                    return Err(ConfigError::NonLoopbackRequiresToken);
                }
                None
            }
        };
        let allowed_hosts = match raw.allowed_hosts {
            Some(ref list) => parse_allowed_hosts(list)?,
            None => Vec::new(),
        };
        let warehouse = parse_warehouse_config(raw.warehouse_root, raw.warehouse_asset_class)?;
        let audit_wal_path = parse_audit_wal_path(raw.audit_wal_path)?;

        Ok(Self {
            bind_addr: SocketAddr::new(ip, port),
            auth_token,
            allowed_hosts,
            warehouse,
            audit_wal_path,
            max_concurrent_requests: MAX_CONCURRENT_REQUESTS,
            request_timeout: REQUEST_TIMEOUT,
        })
    }
}

pub(crate) fn is_valid_token_bytes(bytes: &[u8]) -> bool {
    !bytes.is_empty()
        && bytes.len() <= MAX_TOKEN_BYTES
        && bytes.iter().all(|&b| matches!(b, 0x21..=0x7e))
}

fn parse_bind_ip(raw: &str) -> Result<IpAddr, ConfigError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ConfigError::InvalidHost("must not be empty".into()));
    }
    if let Some(inner) = trimmed.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        let ip = inner.parse::<IpAddr>().map_err(|_| {
            ConfigError::InvalidHost(format!(
                "expected IPv6 literal inside brackets, got {raw:?}"
            ))
        })?;
        return match ip {
            IpAddr::V6(_) => Ok(ip),
            IpAddr::V4(_) => Err(ConfigError::InvalidHost(
                "brackets are only permitted around IPv6 literals".into(),
            )),
        };
    }
    trimmed
        .parse::<IpAddr>()
        .map_err(|_| ConfigError::InvalidHost(format!("expected valid IP literal, got {raw:?}")))
}

fn parse_port(raw: &str) -> Result<u16, ConfigError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return Err(ConfigError::InvalidPort(format!(
            "expected integer port 0..=65535, got {raw:?}"
        )));
    }
    trimmed
        .parse::<u16>()
        .map_err(|_| ConfigError::InvalidPort(format!("port out of range 0..=65535, got {raw:?}")))
}

fn validate_and_wrap_token(raw: String) -> Result<SecretBytes, ConfigError> {
    // Move bytes directly into zeroized storage before any inspection returns early.
    let secret = SecretBytes::from_bytes(raw.into_bytes());
    let bytes = secret.as_slice();
    if bytes.is_empty() {
        return Err(ConfigError::InvalidToken("must not be empty"));
    }
    if bytes.len() > MAX_TOKEN_BYTES {
        return Err(ConfigError::InvalidToken("exceeds 256 byte limit"));
    }
    if !bytes.iter().all(|&b| matches!(b, 0x21..=0x7e)) {
        return Err(ConfigError::InvalidToken(
            "must contain only printable non-whitespace ASCII bytes (0x21..=0x7e)",
        ));
    }
    Ok(secret)
}

fn parse_allowed_hosts(raw: &str) -> Result<Vec<String>, ConfigError> {
    let mut hosts = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.contains(':')
            || !trimmed
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-'))
        {
            return Err(ConfigError::InvalidAllowedHost(format!(
                "invalid hostname entry {trimmed:?}"
            )));
        }
        hosts.push(trimmed.to_ascii_lowercase());
    }
    Ok(hosts)
}

fn parse_warehouse_config(
    root: Option<String>,
    asset_class: Option<String>,
) -> Result<Option<WarehouseConfig>, ConfigError> {
    match (root, asset_class) {
        (None, None) => Ok(None),
        (Some(r), Some(a)) => {
            let r_trim = r.trim();
            let a_trim = a.trim();
            if r_trim.is_empty() || a_trim.is_empty() || r_trim.contains('\0') {
                return Err(ConfigError::IncompleteWarehouseConfig);
            }
            Ok(Some(WarehouseConfig {
                root: PathBuf::from(r_trim),
                asset_class: a_trim.to_string(),
            }))
        }
        _ => Err(ConfigError::IncompleteWarehouseConfig),
    }
}

fn parse_audit_wal_path(raw: Option<String>) -> Result<Option<PathBuf>, ConfigError> {
    let Some(path) = raw else {
        return Ok(None);
    };
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return Err(ConfigError::InvalidAuditWalPath("must not be empty"));
    }
    if trimmed.contains('\0') {
        return Err(ConfigError::InvalidAuditWalPath(
            "must not contain NUL bytes",
        ));
    }
    Ok(Some(PathBuf::from(trimmed)))
}
