//! Offline operator utility for the two-host Golden-4 control exchange.

use std::ffi::{OsStr, OsString};
#[cfg(not(windows))]
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use rand::{RngCore, rngs::OsRng};
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use sha2::{Digest, Sha256};
use zeroize::Zeroizing;

const FORMAT_VERSION: u16 = 1;
const MAX_CONTROL_BYTES: u64 = 67_108_864;
const MAX_ENVELOPE_BYTES: u64 = MAX_CONTROL_BYTES + 16_384;
const RELAY_MEDIA_TYPE: &str = "application/vnd.alfars.golden4-relay-v1+json";
const WORKER_SUPERVISION_TIMEOUT: Duration = Duration::from_secs(86_400);
const WORKER_POLL_INTERVAL: Duration = Duration::from_millis(25);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
enum RelayDirection {
    LinuxToWindows,
    WindowsToLinux,
}

impl RelayDirection {
    fn parse(value: &OsStr) -> Result<Self, String> {
        match value.to_str() {
            Some("linux-to-windows") => Ok(Self::LinuxToWindows),
            Some("windows-to-linux") => Ok(Self::WindowsToLinux),
            _ => Err("relay direction must be linux-to-windows or windows-to-linux".into()),
        }
    }
}

fn require_native_relay_direction(
    direction: RelayDirection,
    exporting: bool,
) -> Result<(), String> {
    let expected = if cfg!(windows) {
        if exporting {
            RelayDirection::WindowsToLinux
        } else {
            RelayDirection::LinuxToWindows
        }
    } else if cfg!(unix) {
        if exporting {
            RelayDirection::LinuxToWindows
        } else {
            RelayDirection::WindowsToLinux
        }
    } else {
        return Err("Golden-4 relay supports only Unix and Windows hosts".into());
    };
    if direction != expected {
        let operation = if exporting { "export" } else { "import" };
        return Err(format!(
            "Golden-4 relay {operation} direction is inconsistent with the native host role"
        ));
    }
    Ok(())
}

fn require_artifact_relay_direction(
    artifact_kind: &str,
    direction: RelayDirection,
) -> Result<(), String> {
    let expected = match artifact_kind {
        "plan"
        | "authority_request"
        | "authority_preflight"
        | "distributed_release"
        | "release"
        | "finalize" => RelayDirection::LinuxToWindows,
        "ready" | "preflight_ready" | "distributed_ready" | "offline" | "capture" | "exit" => {
            RelayDirection::WindowsToLinux
        }
        _ => return Err("Golden-4 artifact kind is outside the closed relay flow".into()),
    };
    if direction != expected {
        return Err(
            "Golden-4 artifact kind is inconsistent with the declared relay direction".into(),
        );
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RelayMetadata {
    capture_commit: String,
    run_challenge: Option<String>,
    ordinal: Option<u32>,
    worker_id: Option<String>,
    session_id: Option<String>,
    operating_system: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RelayManifest {
    format_version: u16,
    artifact_kind: String,
    direction: RelayDirection,
    source_relative: String,
    target_relative: String,
    payload_byte_len: u64,
    payload_sha256: String,
    metadata: RelayMetadata,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RelayEnvelope {
    format_version: u16,
    media_type: String,
    manifest: RelayManifest,
    payload: Box<RawValue>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ControlRelative {
    text: String,
    directory: Option<String>,
    file_name: String,
    artifact_kind: String,
    expected_ordinal: Option<u32>,
    expected_worker: Option<String>,
}

#[derive(Serialize)]
struct RelayReceipt<'a> {
    format_version: u16,
    operation: &'a str,
    artifact_kind: &'a str,
    direction: RelayDirection,
    source_relative: &'a str,
    target_relative: &'a str,
    envelope_relative: &'a str,
    payload_byte_len: u64,
    payload_sha256: &'a str,
    envelope_byte_len: u64,
    envelope_sha256: String,
}

#[derive(Serialize)]
struct WorkerExitEvidence {
    format_version: u16,
    capture_commit: String,
    worker_id: String,
    session_id: String,
    process_exit_code: i32,
}

#[derive(Serialize)]
struct WorkerReceipt<'a> {
    format_version: u16,
    operation: &'a str,
    capture_commit: &'a str,
    worker_id: &'a str,
    session_id: &'a str,
    process_exit_code: i32,
    binary_sha256: &'a str,
    config_sha256: &'a str,
    plan_sha256: &'a str,
    evidence_relative: &'a str,
    evidence_sha256: String,
}

#[derive(Serialize)]
struct OperationReceipt<'a> {
    format_version: u16,
    operation: &'a str,
    byte_len: u64,
    sha256: String,
}

fn receipt(operation: &str, byte_len: u64, sha256: String) -> Result<String, String> {
    serde_json::to_string(&OperationReceipt {
        format_version: FORMAT_VERSION,
        operation,
        byte_len,
        sha256,
    })
    .map_err(|error| format!("receipt encoding failed: {error}"))
}

fn canonical_bytes<T: Serialize>(value: &T, label: &str) -> Result<Vec<u8>, String> {
    serde_json::to_vec(value).map_err(|error| format!("{label} encoding failed: {error}"))
}

fn valid_lower_hex(value: &str, length: usize) -> bool {
    value.len() == length
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn validate_typed_artifact(
    artifact_kind: &str,
    bytes: &[u8],
) -> Result<super::distributed_golden4_worker::Golden4ArtifactMetadata, String> {
    super::distributed_golden4_worker::validate_golden4_control_artifact(artifact_kind, bytes)
        .map_err(|error| format!("Golden-4 {artifact_kind} validation failed: {error}"))
}

fn relay_metadata(
    value: &super::distributed_golden4_worker::Golden4ArtifactMetadata,
) -> RelayMetadata {
    RelayMetadata {
        capture_commit: value.capture_commit.clone(),
        run_challenge: value.run_challenge.clone(),
        ordinal: value.ordinal,
        worker_id: value.worker_id.clone(),
        session_id: value.session_id.clone(),
        operating_system: value.operating_system.clone(),
    }
}

fn require_artifact_platform(
    artifact_kind: &str,
    direction: RelayDirection,
    metadata: &super::distributed_golden4_worker::Golden4ArtifactMetadata,
) -> Result<(), String> {
    let expected = match artifact_kind {
        "plan" => Some("windows"),
        "ready" | "preflight_ready" | "distributed_ready" | "offline" | "capture" => {
            Some("windows")
        }
        _ => None,
    };
    if expected.is_some_and(|expected| metadata.operating_system.as_deref() != Some(expected)) {
        return Err(
            "Golden-4 relay artifact operating system differs from its closed two-host route"
                .into(),
        );
    }
    if expected.is_some()
        && !matches!(
            (artifact_kind, direction),
            ("plan", RelayDirection::LinuxToWindows)
                | (
                    "ready" | "preflight_ready" | "distributed_ready" | "offline" | "capture",
                    RelayDirection::WindowsToLinux
                )
        )
    {
        return Err("Golden-4 relay artifact platform is inconsistent with direction".into());
    }
    Ok(())
}

fn raw_json(bytes: &[u8], label: &str) -> Result<Box<RawValue>, String> {
    let text = String::from_utf8(bytes.to_vec())
        .map_err(|_| format!("{label} is not canonical UTF-8 JSON"))?;
    RawValue::from_string(text).map_err(|error| format!("{label} JSON failed: {error}"))
}

fn bounded_envelope_preflight(bytes: &[u8]) -> Result<(), String> {
    const MAX_DEPTH: usize = 130;
    const MAX_ITEMS: usize = 33_554_500;
    if bytes.is_empty() || bytes.len() as u64 > MAX_ENVELOPE_BYTES {
        return Err("Golden-4 relay envelope is empty or exceeds its bounded cap".into());
    }
    let mut depth = 0_usize;
    let mut items = 1_usize;
    let mut in_string = false;
    let mut escaped = false;
    for byte in bytes {
        if in_string {
            if escaped {
                escaped = false;
            } else if *byte == b'\\' {
                escaped = true;
            } else if *byte == b'"' {
                in_string = false;
            }
            continue;
        }
        match *byte {
            b'"' => in_string = true,
            b'{' | b'[' => {
                depth = depth
                    .checked_add(1)
                    .ok_or_else(|| "Golden-4 relay JSON depth overflow".to_string())?;
                if depth > MAX_DEPTH {
                    return Err("Golden-4 relay JSON exceeds the depth cap".into());
                }
                items = items
                    .checked_add(1)
                    .ok_or_else(|| "Golden-4 relay JSON item count overflow".to_string())?;
            }
            b'}' | b']' => {
                depth = depth
                    .checked_sub(1)
                    .ok_or_else(|| "Golden-4 relay JSON closes above its root".to_string())?;
            }
            b',' => {
                items = items
                    .checked_add(1)
                    .ok_or_else(|| "Golden-4 relay JSON item count overflow".to_string())?;
            }
            _ => {}
        }
        if items > MAX_ITEMS {
            return Err("Golden-4 relay JSON exceeds the item cap".into());
        }
    }
    if in_string || escaped || depth != 0 {
        return Err("Golden-4 relay JSON preflight found an unterminated structure".into());
    }
    Ok(())
}

fn parse_ordinal(value: &str) -> Result<u32, String> {
    if value.is_empty()
        || (value.len() > 1 && value.starts_with('0'))
        || !value.bytes().all(|byte| byte.is_ascii_digit())
    {
        return Err("Golden-4 ordinal is not canonical decimal".into());
    }
    let ordinal = value
        .parse::<u32>()
        .map_err(|_| "Golden-4 ordinal exceeds u32".to_string())?;
    if ordinal > 7 {
        return Err("Golden-4 control ordinal must be in 0..=7".into());
    }
    Ok(ordinal)
}

fn strip_json<'a>(name: &'a str, prefix: &str) -> Result<&'a str, String> {
    name.strip_prefix(prefix)
        .and_then(|value| value.strip_suffix(".json"))
        .ok_or_else(|| "Golden-4 control file name is outside the closed grammar".into())
}

fn worker_ordinal_name(name: &str) -> Result<(String, u32), String> {
    let body = name
        .strip_suffix(".json")
        .ok_or_else(|| "Golden-4 control file must end in .json".to_string())?;
    if body.len() < 66 {
        return Err("Golden-4 worker control file name is too short".into());
    }
    let (worker, ordinal) = body.split_at(64);
    let ordinal = ordinal
        .strip_prefix('-')
        .ok_or_else(|| "Golden-4 worker control name lacks its separator".to_string())?;
    if !valid_lower_hex(worker, 64) {
        return Err("Golden-4 worker control name has an invalid worker id".into());
    }
    Ok((worker.to_owned(), parse_ordinal(ordinal)?))
}

fn parse_control_relative(value: &OsStr) -> Result<ControlRelative, String> {
    let text = value
        .to_str()
        .ok_or_else(|| "Golden-4 relative path must be UTF-8".to_string())?;
    if text == "plan.json" {
        return Ok(ControlRelative {
            text: text.into(),
            directory: None,
            file_name: text.into(),
            artifact_kind: "plan".into(),
            expected_ordinal: None,
            expected_worker: None,
        });
    }
    if let Some(worker) = text.strip_suffix(".json")
        && valid_lower_hex(worker, 64)
    {
        return Ok(ControlRelative {
            text: text.into(),
            directory: None,
            file_name: text.into(),
            artifact_kind: "exit".into(),
            expected_ordinal: None,
            expected_worker: Some(worker.into()),
        });
    }
    let mut members = text.split('/');
    let directory = members
        .next()
        .ok_or_else(|| "Golden-4 relative path is empty".to_string())?;
    let file_name = members
        .next()
        .ok_or_else(|| "Golden-4 relative path lacks a file member".to_string())?;
    if members.next().is_some() || directory.is_empty() || file_name.is_empty() {
        return Err("Golden-4 relative path must have exactly two normalized members".into());
    }
    let (artifact_kind, expected_worker, expected_ordinal) = match directory {
        "requests" => (
            "authority_request",
            None,
            Some(parse_ordinal(strip_json(file_name, "authority-request-")?)?),
        ),
        "preflight" => (
            "authority_preflight",
            None,
            Some(parse_ordinal(strip_json(
                file_name,
                "authority-preflight-",
            )?)?),
        ),
        "captures" => (
            "capture",
            None,
            Some(parse_ordinal(strip_json(file_name, "batch-")?)?),
        ),
        "ready" | "preflight_ready" | "releases" | "offline" | "finalize" => {
            let (worker, ordinal) = worker_ordinal_name(file_name)?;
            let kind = match directory {
                "ready" => "ready",
                "preflight_ready" => "preflight_ready",
                "releases" => "release",
                "offline" => "offline",
                "finalize" => "finalize",
                _ => unreachable!(),
            };
            (kind, Some(worker), Some(ordinal))
        }
        "distributed_release" | "distributed_ready" => {
            let (worker, ordinal) = worker_ordinal_name(file_name)?;
            if !matches!(ordinal, 2 | 4 | 6) {
                return Err("Golden-4 distributed-phase ordinal must be 2, 4, or 6".into());
            }
            let kind = if directory == "distributed_release" {
                "distributed_release"
            } else {
                "distributed_ready"
            };
            (kind, Some(worker), Some(ordinal))
        }
        _ => return Err("Golden-4 relative path directory is outside the closed grammar".into()),
    };
    Ok(ControlRelative {
        text: text.into(),
        directory: Some(directory.into()),
        file_name: file_name.into(),
        artifact_kind: artifact_kind.into(),
        expected_ordinal,
        expected_worker,
    })
}

fn parse_envelope_relative(value: &OsStr) -> Result<ControlRelative, String> {
    let text = value
        .to_str()
        .ok_or_else(|| "relay envelope relative path must be UTF-8".to_string())?;
    let Some(name) = text.strip_prefix("relay/") else {
        return Err("relay envelope path must begin with relay/".into());
    };
    let stem = name
        .strip_suffix(".json")
        .ok_or_else(|| "relay envelope name must end in .json".to_string())?;
    if stem.is_empty()
        || stem.len() > 96
        || stem.starts_with("exit-")
        || !stem
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
    {
        return Err("relay envelope name is outside the closed lowercase grammar".into());
    }
    Ok(ControlRelative {
        text: text.into(),
        directory: Some("relay".into()),
        file_name: name.into(),
        artifact_kind: "relay_envelope".into(),
        expected_ordinal: None,
        expected_worker: None,
    })
}

fn validate_path_binding(metadata: &RelayMetadata, path: &ControlRelative) -> Result<(), String> {
    if path
        .expected_ordinal
        .is_some_and(|expected| metadata.ordinal != Some(expected))
        || path
            .expected_worker
            .as_deref()
            .is_some_and(|expected| metadata.worker_id.as_deref() != Some(expected))
    {
        return Err("Golden-4 payload metadata differs from its closed relative path".into());
    }
    Ok(())
}

fn require_absolute(path: &OsStr, label: &str) -> Result<PathBuf, String> {
    let path = PathBuf::from(path);
    if !path.is_absolute()
        || path.components().any(|part| {
            !matches!(
                part,
                Component::Prefix(_) | Component::RootDir | Component::Normal(_)
            )
        })
    {
        return Err(format!("{label} must be an absolute normalized path"));
    }
    Ok(path)
}

#[cfg(unix)]
fn directory_flags() -> rustix::fs::OFlags {
    rustix::fs::OFlags::RDONLY
        | rustix::fs::OFlags::DIRECTORY
        | rustix::fs::OFlags::NOFOLLOW
        | rustix::fs::OFlags::CLOEXEC
}

#[cfg(unix)]
fn reject_nonlocal_filesystem(fd: &impl std::os::fd::AsFd) -> Result<(), String> {
    let stats = rustix::fs::fstatfs(fd)
        .map_err(|error| format!("Golden-4 root fstatfs failed: {error}"))?;
    let kind = stats.f_type as i64 as u64;
    // A denylist cannot establish locality. Admit only persistent Linux
    // filesystems with native inode, hard-link, and fsync semantics.
    if ![
        0x0000_ef53, // ext2/ext3/ext4
        0x5846_5342, // XFS
        0x9123_683e, // Btrfs
        0xf2f5_2010, // F2FS
        0x3153_464a, // JFS
        0x5265_4973, // ReiserFS
        0x2fc1_2fc1, // ZFS
        0xca45_1a4e, // bcachefs
    ]
    .contains(&kind)
    {
        return Err(format!(
            "Golden-4 root filesystem magic 0x{kind:x} is not an admitted real local filesystem"
        ));
    }
    Ok(())
}

#[cfg(unix)]
fn random_temp_name() -> String {
    let mut random = [0_u8; 16];
    OsRng.fill_bytes(&mut random);
    let mut name = String::with_capacity(14 + random.len() * 2);
    name.push_str(".golden4-");
    for byte in random {
        use std::fmt::Write as _;
        write!(&mut name, "{byte:02x}").expect("writing into a String cannot fail");
    }
    name.push_str(".part");
    name
}

fn is_reserved_temp_name(name: &str) -> bool {
    let Some(hex) = name
        .strip_prefix(".golden4-")
        .and_then(|value| value.strip_suffix(".part"))
    else {
        return false;
    };
    valid_lower_hex(hex, 32)
}

fn is_reserved_credential_temp_name(name: &str) -> bool {
    let Some(hex) = name
        .strip_prefix(".credential-")
        .and_then(|value| value.strip_suffix(".tmp"))
    else {
        return false;
    };
    valid_lower_hex(hex, 32)
}

fn random_credential_temp_name() -> String {
    let mut random = [0_u8; 16];
    OsRng.fill_bytes(&mut random);
    let mut name = String::with_capacity(48);
    name.push_str(".credential-");
    for byte in random {
        use std::fmt::Write as _;
        write!(&mut name, "{byte:02x}").expect("writing into a String cannot fail");
    }
    name.push_str(".tmp");
    name
}

#[cfg(unix)]
#[allow(clippy::unnecessary_cast)]
#[inline]
fn stat_dev(stat: &rustix::fs::Stat) -> u64 {
    stat.st_dev as u64
}

#[cfg(unix)]
#[allow(clippy::unnecessary_cast)]
#[inline]
fn stat_identity(stat: &rustix::fs::Stat) -> (u64, u64) {
    (stat.st_dev as u64, stat.st_ino as u64)
}

#[cfg(unix)]
#[allow(clippy::unnecessary_cast)]
#[inline]
fn stat_mode_u32(stat: &rustix::fs::Stat) -> u32 {
    stat.st_mode as u32
}

#[cfg(unix)]
#[allow(clippy::unnecessary_cast)]
#[inline]
fn stat_bound_identity(stat: &rustix::fs::Stat) -> (u64, u64, i64, i64, i64, i64, i64) {
    (
        stat.st_dev as u64,
        stat.st_ino as u64,
        stat.st_size as i64,
        stat.st_mtime as i64,
        stat.st_mtime_nsec as i64,
        stat.st_ctime as i64,
        stat.st_ctime_nsec as i64,
    )
}

#[cfg(unix)]
fn cleanup_created_leaf(
    parent: &impl std::os::fd::AsFd,
    leaf_name: &OsStr,
    retained: &File,
    created_identity: (u64, u64),
    label: &str,
) -> Result<(), String> {
    let observed = rustix::fs::statat(parent, leaf_name, rustix::fs::AtFlags::SYMLINK_NOFOLLOW)
        .map_err(|error| format!("{label} cleanup stat failed: {error}"))?;
    if rustix::fs::FileType::from_raw_mode(observed.st_mode) != rustix::fs::FileType::RegularFile
        || stat_identity(&observed) != created_identity
    {
        return Err(format!(
            "{label} cleanup found a substituted leaf; residue is preserved and the root is poisoned"
        ));
    }
    rustix::fs::unlinkat(parent, leaf_name, rustix::fs::AtFlags::empty())
        .map_err(|error| format!("{label} exact cleanup unlink failed: {error}"))?;
    let after = rustix::fs::fstat(retained)
        .map_err(|error| format!("{label} cleanup retained fstat failed: {error}"))?;
    if stat_identity(&after) != created_identity || after.st_nlink != 0 {
        return Err(format!(
            "{label} cleanup identity proof failed; root is poisoned"
        ));
    }
    match rustix::fs::statat(parent, leaf_name, rustix::fs::AtFlags::SYMLINK_NOFOLLOW) {
        Err(error) if error == rustix::io::Errno::NOENT => {}
        Err(error) => {
            return Err(format!("{label} cleanup absence proof failed: {error}"));
        }
        Ok(_) => {
            return Err(format!(
                "{label} cleanup leaf was rebound; root is poisoned"
            ));
        }
    }
    rustix::fs::fsync(parent)
        .map_err(|error| format!("{label} cleanup parent sync failed: {error}"))
}

#[cfg(unix)]
struct UnixRoot {
    path: PathBuf,
    guards: Vec<std::os::fd::OwnedFd>,
    identities: Vec<(u64, u64)>,
    device: u64,
}

#[cfg(unix)]
#[derive(Debug)]
struct UnixBoundFile {
    bytes: Vec<u8>,
    identity: (u64, u64, i64, i64, i64, i64, i64),
    file: File,
}

#[cfg(unix)]
impl UnixRoot {
    fn open(path: &Path) -> Result<Self, String> {
        if fs::canonicalize(path)
            .map_err(|error| format!("Golden-4 root canonicalization failed: {error}"))?
            != path
        {
            return Err("Golden-4 root must already be canonical".into());
        }
        let mut guards = Vec::new();
        let mut identities = Vec::new();
        let anchor = rustix::fs::openat(
            rustix::fs::CWD,
            "/",
            directory_flags(),
            rustix::fs::Mode::empty(),
        )
        .map_err(|error| format!("Golden-4 root anchor open failed: {error}"))?;
        let stat = rustix::fs::fstat(&anchor)
            .map_err(|error| format!("Golden-4 root anchor fstat failed: {error}"))?;
        identities.push(stat_identity(&stat));
        guards.push(anchor);
        for component in path.components() {
            match component {
                Component::RootDir => {}
                Component::Normal(name) => {
                    let next = rustix::fs::openat(
                        guards.last().expect("root anchor exists"),
                        name,
                        directory_flags(),
                        rustix::fs::Mode::empty(),
                    )
                    .map_err(|error| format!("Golden-4 root component open failed: {error}"))?;
                    let stat = rustix::fs::fstat(&next).map_err(|error| {
                        format!("Golden-4 root component fstat failed: {error}")
                    })?;
                    identities.push(stat_identity(&stat));
                    guards.push(next);
                }
                _ => return Err("Golden-4 root is not lexically normalized".into()),
            }
        }
        let root = guards.last().expect("root anchor exists");
        let stat = rustix::fs::fstat(root)
            .map_err(|error| format!("Golden-4 root fstat failed: {error}"))?;
        if rustix::fs::FileType::from_raw_mode(stat.st_mode) != rustix::fs::FileType::Directory
            || stat.st_uid != rustix::process::geteuid().as_raw()
            || stat.st_mode & 0o777 != 0o700
        {
            return Err("Golden-4 root must be a current-user mode-0700 real directory".into());
        }
        reject_nonlocal_filesystem(root)?;
        let context = Self {
            path: path.to_owned(),
            guards,
            identities,
            device: stat_dev(&stat),
        };
        context.revalidate()?;
        Ok(context)
    }

    fn root_fd(&self) -> &std::os::fd::OwnedFd {
        self.guards.last().expect("root anchor exists")
    }

    fn overlaps(&self, other: &Self) -> bool {
        let own = *self.identities.last().expect("root identity exists");
        let other_root = *other.identities.last().expect("root identity exists");
        own == other_root
            || self.identities.contains(&other_root)
            || other.identities.contains(&own)
    }

    fn revalidate(&self) -> Result<(), String> {
        for (guard, expected) in self.guards.iter().zip(&self.identities) {
            let stat = rustix::fs::fstat(guard)
                .map_err(|error| format!("Golden-4 retained root fstat failed: {error}"))?;
            if stat_identity(&stat) != *expected {
                return Err("Golden-4 retained root identity changed".into());
            }
        }
        let reopened = Self::open_chain(&self.path)?;
        if reopened != self.identities {
            return Err("Golden-4 root path rebound during operation".into());
        }
        Ok(())
    }

    fn open_chain(path: &Path) -> Result<Vec<(u64, u64)>, String> {
        let mut current = rustix::fs::openat(
            rustix::fs::CWD,
            "/",
            directory_flags(),
            rustix::fs::Mode::empty(),
        )
        .map_err(|error| format!("Golden-4 root rebind anchor failed: {error}"))?;
        let mut identities = Vec::new();
        let stat = rustix::fs::fstat(&current)
            .map_err(|error| format!("Golden-4 root rebind fstat failed: {error}"))?;
        identities.push(stat_identity(&stat));
        for component in path.components() {
            if let Component::Normal(name) = component {
                current = rustix::fs::openat(
                    &current,
                    name,
                    directory_flags(),
                    rustix::fs::Mode::empty(),
                )
                .map_err(|error| format!("Golden-4 root rebind component failed: {error}"))?;
                let stat = rustix::fs::fstat(&current)
                    .map_err(|error| format!("Golden-4 root rebind fstat failed: {error}"))?;
                identities.push(stat_identity(&stat));
            }
        }
        Ok(identities)
    }

    fn child_directory(&self, name: &str, create: bool) -> Result<std::os::fd::OwnedFd, String> {
        if create {
            match rustix::fs::mkdirat(
                self.root_fd(),
                name,
                rustix::fs::Mode::RUSR | rustix::fs::Mode::WUSR | rustix::fs::Mode::XUSR,
            ) {
                Ok(()) => rustix::fs::fsync(self.root_fd()).map_err(|error| {
                    format!("Golden-4 relay directory parent sync failed: {error}")
                })?,
                Err(error) if error == rustix::io::Errno::EXIST => {}
                Err(error) => {
                    return Err(format!("Golden-4 relay directory creation failed: {error}"));
                }
            }
        }
        let directory = rustix::fs::openat(
            self.root_fd(),
            name,
            directory_flags(),
            rustix::fs::Mode::empty(),
        )
        .map_err(|error| format!("Golden-4 control directory open failed: {error}"))?;
        let stat = rustix::fs::fstat(&directory)
            .map_err(|error| format!("Golden-4 control directory fstat failed: {error}"))?;
        if rustix::fs::FileType::from_raw_mode(stat.st_mode) != rustix::fs::FileType::Directory
            || stat_dev(&stat) != self.device
            || stat.st_uid != rustix::process::geteuid().as_raw()
            || stat.st_mode & 0o777 != 0o700
        {
            return Err("Golden-4 control directory violates root ownership/mode/device".into());
        }
        Ok(directory)
    }

    fn parent(
        &self,
        relative: &ControlRelative,
        create_relay: bool,
    ) -> Result<std::os::fd::OwnedFd, String> {
        match relative.directory.as_deref() {
            None => rustix::fs::openat(
                self.root_fd(),
                ".",
                directory_flags(),
                rustix::fs::Mode::empty(),
            )
            .map_err(|error| format!("Golden-4 root duplicate open failed: {error}")),
            Some(name) => self.child_directory(name, create_relay && name == "relay"),
        }
    }

    fn try_read_bound(
        &self,
        relative: &ControlRelative,
        cap: u64,
    ) -> Result<Option<UnixBoundFile>, String> {
        self.revalidate()?;
        let parent = self.parent(relative, false)?;
        let fd = match rustix::fs::openat(
            &parent,
            relative.file_name.as_str(),
            rustix::fs::OFlags::RDONLY
                | rustix::fs::OFlags::NOFOLLOW
                | rustix::fs::OFlags::NONBLOCK
                | rustix::fs::OFlags::CLOEXEC,
            rustix::fs::Mode::empty(),
        ) {
            Ok(fd) => fd,
            Err(error) if error == rustix::io::Errno::NOENT => {
                self.revalidate()?;
                return Ok(None);
            }
            Err(error) => return Err(format!("Golden-4 stable file open failed: {error}")),
        };
        let before = rustix::fs::fstat(&fd)
            .map_err(|error| format!("Golden-4 stable file fstat failed: {error}"))?;
        let length = u64::try_from(before.st_size)
            .map_err(|_| "Golden-4 stable file reports a negative size".to_string())?;
        if rustix::fs::FileType::from_raw_mode(before.st_mode) != rustix::fs::FileType::RegularFile
            || before.st_nlink != 1
            || stat_dev(&before) != self.device
            || before.st_uid != rustix::process::geteuid().as_raw()
            || before.st_mode & 0o777 != 0o600
            || length == 0
            || length > cap
        {
            return Err("Golden-4 stable file violates shape, owner, mode, device, or size".into());
        }
        let mut file = File::from(fd);
        let mut first = Vec::new();
        first
            .try_reserve_exact(length as usize)
            .map_err(|_| "Golden-4 stable read allocation failed".to_string())?;
        Read::by_ref(&mut file)
            .take(length + 1)
            .read_to_end(&mut first)
            .map_err(|error| format!("Golden-4 stable read failed: {error}"))?;
        file.seek(SeekFrom::Start(0))
            .map_err(|error| format!("Golden-4 stable rewind failed: {error}"))?;
        let mut second = Vec::new();
        second
            .try_reserve_exact(length as usize)
            .map_err(|_| "Golden-4 stable reread allocation failed".to_string())?;
        Read::by_ref(&mut file)
            .take(length + 1)
            .read_to_end(&mut second)
            .map_err(|error| format!("Golden-4 stable reread failed: {error}"))?;
        let after = rustix::fs::fstat(&file)
            .map_err(|error| format!("Golden-4 stable post-read fstat failed: {error}"))?;
        if first != second
            || first.len() as u64 != length
            || (
                before.st_dev,
                before.st_ino,
                before.st_size,
                before.st_mtime,
                before.st_mtime_nsec,
                before.st_ctime,
                before.st_ctime_nsec,
            ) != (
                after.st_dev,
                after.st_ino,
                after.st_size,
                after.st_mtime,
                after.st_mtime_nsec,
                after.st_ctime,
                after.st_ctime_nsec,
            )
        {
            return Err("Golden-4 source changed during stable read".into());
        }
        self.revalidate()?;
        Ok(Some(UnixBoundFile {
            bytes: first,
            identity: stat_bound_identity(&after),
            file,
        }))
    }

    fn revalidate_bound(
        &self,
        relative: &ControlRelative,
        cap: u64,
        bound: &UnixBoundFile,
    ) -> Result<(), String> {
        let held = rustix::fs::fstat(&bound.file)
            .map_err(|error| format!("Golden-4 retained file fstat failed: {error}"))?;
        let held_identity = stat_bound_identity(&held);
        let observed = self
            .try_read_bound(relative, cap)?
            .ok_or_else(|| "Golden-4 retained control file became absent".to_string())?;
        if held_identity != bound.identity
            || observed.identity != bound.identity
            || observed.bytes != bound.bytes
        {
            return Err("Golden-4 retained control file changed or was substituted".into());
        }
        Ok(())
    }

    fn read(&self, relative: &ControlRelative, cap: u64) -> Result<Vec<u8>, String> {
        self.try_read_bound(relative, cap)?
            .map(|value| value.bytes)
            .ok_or_else(|| "Golden-4 stable file is absent".into())
    }

    fn cleanup_created(
        &self,
        parent: &impl std::os::fd::AsFd,
        leaf_name: &OsStr,
        retained: &File,
        created_identity: (u64, u64),
        label: &str,
    ) -> Result<(), String> {
        let cleanup = cleanup_created_leaf(parent, leaf_name, retained, created_identity, label);
        aggregate_revalidations(cleanup, [self.revalidate()])
    }

    fn recover_stale_temps(
        &self,
        parent: &impl std::os::fd::AsFd,
        is_reserved: fn(&str) -> bool,
        label: &str,
    ) -> Result<(), String> {
        const MAX_DIRECTORY_ENTRIES: usize = 512;
        let scan_fd = rustix::fs::openat(parent, ".", directory_flags(), rustix::fs::Mode::empty())
            .map_err(|error| format!("Golden-4 stale-temp scan open failed: {error}"))?;
        let mut directory = rustix::fs::Dir::read_from(scan_fd)
            .map_err(|error| format!("Golden-4 stale-temp scan failed: {error}"))?;
        let mut reserved = Vec::new();
        let mut entries = 0_usize;
        for entry in &mut directory {
            let entry =
                entry.map_err(|error| format!("Golden-4 stale-temp scan entry failed: {error}"))?;
            let name = entry
                .file_name()
                .to_str()
                .map_err(|_| "Golden-4 control directory contains a non-UTF-8 entry".to_string())?;
            if matches!(name, "." | "..") {
                continue;
            }
            entries = entries
                .checked_add(1)
                .ok_or_else(|| "Golden-4 control directory entry count overflow".to_string())?;
            if entries > MAX_DIRECTORY_ENTRIES {
                return Err("Golden-4 control directory exceeds its bounded entry cap".into());
            }
            if is_reserved(name) {
                reserved.push(name.to_owned());
            }
        }
        for name in reserved {
            let fd = rustix::fs::openat(
                parent,
                name.as_str(),
                rustix::fs::OFlags::RDWR
                    | rustix::fs::OFlags::NOFOLLOW
                    | rustix::fs::OFlags::NONBLOCK
                    | rustix::fs::OFlags::CLOEXEC,
                rustix::fs::Mode::empty(),
            )
            .map_err(|error| format!("{label} stale temp nofollow open failed: {error}"))?;
            let file = File::from(fd);
            rustix::fs::flock(&file, rustix::fs::FlockOperation::NonBlockingLockExclusive)
                .map_err(|error| {
                    if error == rustix::io::Errno::WOULDBLOCK {
                        format!("{label} reserved temp is owned by an active publisher")
                    } else {
                        format!("{label} stale temp lock failed: {error}")
                    }
                })?;
            let stat = rustix::fs::fstat(&file)
                .map_err(|error| format!("{label} stale temp fstat failed: {error}"))?;
            if rustix::fs::FileType::from_raw_mode(stat.st_mode)
                != rustix::fs::FileType::RegularFile
                || stat.st_nlink != 1
                || stat_dev(&stat) != self.device
                || stat.st_uid != rustix::process::geteuid().as_raw()
                || stat.st_mode & 0o777 != 0o600
            {
                return Err(format!(
                    "{label} reserved temp violates its closed physical contract"
                ));
            }
            self.cleanup_created(
                parent,
                OsStr::new(&name),
                &file,
                stat_identity(&stat),
                &format!("{label} stale temp"),
            )?;
        }
        self.revalidate()
    }

    fn publish(&self, relative: &ControlRelative, bytes: &[u8], cap: u64) -> Result<(), String> {
        if bytes.is_empty() || bytes.len() as u64 > cap {
            return Err("Golden-4 publication bytes are outside the bounded cap".into());
        }
        self.revalidate()?;
        let parent = self.parent(relative, false)?;
        rustix::fs::flock(&parent, rustix::fs::FlockOperation::LockExclusive)
            .map_err(|error| format!("Golden-4 publication directory lock failed: {error}"))?;
        self.recover_stale_temps(&parent, is_reserved_temp_name, "Golden-4 publication")?;
        let temp_name = random_temp_name();
        let fd = rustix::fs::openat(
            &parent,
            temp_name.as_str(),
            rustix::fs::OFlags::RDWR
                | rustix::fs::OFlags::CREATE
                | rustix::fs::OFlags::EXCL
                | rustix::fs::OFlags::NOFOLLOW
                | rustix::fs::OFlags::CLOEXEC,
            rustix::fs::Mode::RUSR | rustix::fs::Mode::WUSR,
        )
        .map_err(|error| format!("Golden-4 create-new temp failed: {error}"))?;
        let mut file = File::from(fd);
        let created = match rustix::fs::fstat(&file) {
            Ok(created) => created,
            Err(error) => {
                return Err(format!(
                    "Golden-4 created temp fstat failed: {error}; exact cleanup is impossible and the root is poisoned"
                ));
            }
        };
        let created_identity = stat_identity(&created);
        if rustix::fs::FileType::from_raw_mode(created.st_mode) != rustix::fs::FileType::RegularFile
            || created.st_nlink != 1
            || stat_dev(&created) != self.device
            || created.st_uid != rustix::process::geteuid().as_raw()
            || created.st_mode & 0o777 != 0o600
            || created.st_size != 0
        {
            let cleanup = self.cleanup_created(
                &parent,
                OsStr::new(&temp_name),
                &file,
                created_identity,
                "Golden-4 temp",
            );
            return Err(match cleanup {
                Ok(()) => "Golden-4 created temp violates its exact file contract".into(),
                Err(cleanup) => {
                    format!("Golden-4 created temp violates its exact file contract; {cleanup}")
                }
            });
        }
        if let Err(error) = file.write_all(bytes).and_then(|()| file.sync_all()) {
            let cleanup = self.cleanup_created(
                &parent,
                OsStr::new(&temp_name),
                &file,
                created_identity,
                "Golden-4 temp",
            );
            return Err(match cleanup {
                Ok(()) => format!("Golden-4 temp write/sync failed: {error}"),
                Err(cleanup) => {
                    format!("Golden-4 temp write/sync failed: {error}; {cleanup}")
                }
            });
        }
        let publication = rustix::fs::renameat_with(
            &parent,
            temp_name.as_str(),
            &parent,
            relative.file_name.as_str(),
            rustix::fs::RenameFlags::NOREPLACE,
        );
        if let Err(error) = publication {
            let cleanup = self.cleanup_created(
                &parent,
                OsStr::new(&temp_name),
                &file,
                created_identity,
                "Golden-4 temp",
            );
            let primary = if error == rustix::io::Errno::EXIST {
                "Golden-4 immutable target already exists".to_string()
            } else {
                format!("Golden-4 atomic no-replace rename failed: {error}")
            };
            return Err(match cleanup {
                Ok(()) => primary,
                Err(cleanup) => format!("{primary}; {cleanup}"),
            });
        }
        let sync = rustix::fs::fsync(&parent).map_err(|error| {
            format!("Golden-4 final may be visible but publication parent sync failed: {error}")
        });
        let observed = self.try_read_bound(relative, cap).map_err(|error| {
            format!("Golden-4 final is visible but reopened verification failed: {error}")
        });
        let retained = rustix::fs::fstat(&file).map_err(|error| {
            format!("Golden-4 final is visible but retained creation fd fstat failed: {error}")
        });
        let observed_check = match &observed {
            Ok(Some(_)) => Ok(()),
            Ok(None) => Err("Golden-4 final is visible but absent on reopen".to_string()),
            Err(error) => Err(error.clone()),
        };
        let retained_check = retained.as_ref().map(|_| ()).map_err(Clone::clone);
        let identity_check = match (observed.as_ref(), retained.as_ref()) {
            (Ok(Some(observed)), Ok(retained))
                if stat_identity(retained) == created_identity
                    && retained.st_nlink == 1
                    && (observed.identity.0, observed.identity.1) == created_identity
                    && observed.bytes == bytes =>
            {
                Ok(())
            }
            (Ok(Some(_)), Ok(_)) => Err(
                "Golden-4 final is visible but reopened identity/bytes differ; root is poisoned"
                    .into(),
            ),
            _ => Ok(()),
        };
        aggregate_revalidations(
            Ok(()),
            [
                sync,
                observed_check,
                retained_check,
                identity_check,
                self.revalidate().map_err(|error| {
                    format!("Golden-4 final is visible but root revalidation failed: {error}")
                }),
            ],
        )
    }
}

#[cfg(windows)]
struct WindowsRoot {
    path: PathBuf,
    context: alfars_persistence::windows_worker_fs::WindowsCacheContext,
}

#[cfg(unix)]
type OperatorRoot = UnixRoot;

#[cfg(windows)]
type OperatorRoot = WindowsRoot;

#[cfg(windows)]
impl WindowsRoot {
    fn open(path: &Path) -> Result<Self, String> {
        Ok(Self {
            path: path.to_owned(),
            context: alfars_persistence::windows_worker_fs::WindowsCacheContext::open(path)?,
        })
    }

    fn admit_parent(&mut self, relative: &ControlRelative) -> Result<(), String> {
        if let Some(directory) = relative.directory.as_deref() {
            self.context
                .admit_existing_directory(&self.path.join(directory))?;
        }
        Ok(())
    }

    fn revalidate(&self) -> Result<(), String> {
        self.context
            .same_physical_root(&self.context)
            .and_then(|same| {
                if same {
                    Ok(())
                } else {
                    Err("Golden-4 Windows root failed self-identity revalidation".into())
                }
            })
    }

    fn overlaps(&self, other: &Self) -> Result<bool, String> {
        self.context.roots_overlap(&other.context)
    }

    fn recover_stale_temps(&mut self, parent: &Path) -> Result<(), String> {
        let mut reserved = Vec::new();
        for (index, entry) in self.context.read_directory(parent)?.enumerate() {
            if index >= 512 {
                return Err("Golden-4 control directory exceeds its bounded entry cap".into());
            }
            let entry = entry
                .map_err(|error| format!("Golden-4 stale-temp directory entry failed: {error}"))?;
            let name = entry
                .file_name()
                .to_str()
                .ok_or_else(|| "Golden-4 control directory contains a non-UTF-8 entry".to_string())?
                .to_owned();
            if is_reserved_temp_name(&name) {
                reserved.push(name);
            }
        }
        for name in reserved {
            self.context.remove_file(&parent.join(name))?;
        }
        if self.context.cleanup_poisoned() {
            return Err("Golden-4 Windows stale-temp recovery poisoned the root".into());
        }
        self.revalidate()
    }

    fn file_exists(&mut self, relative: &ControlRelative) -> Result<bool, String> {
        self.admit_parent(relative)?;
        self.context
            .try_open_file(&self.path.join(&relative.text))
            .map(|file| file.is_some())
    }

    fn read(&mut self, relative: &ControlRelative, cap: u64) -> Result<Vec<u8>, String> {
        self.admit_parent(relative)?;
        let path = self.path.join(&relative.text);
        let mut file = self.context.open_file(&path)?;
        let length = file
            .metadata()
            .map_err(|error| format!("Golden-4 Windows stable metadata failed: {error}"))?
            .len();
        if length == 0 || length > cap {
            return Err("Golden-4 Windows stable file is outside the bounded cap".into());
        }
        let mut first = Vec::new();
        first
            .try_reserve_exact(length as usize)
            .map_err(|_| "Golden-4 Windows stable read allocation failed".to_string())?;
        Read::by_ref(&mut file)
            .take(length + 1)
            .read_to_end(&mut first)
            .map_err(|error| format!("Golden-4 Windows stable read failed: {error}"))?;
        file.seek(SeekFrom::Start(0))
            .map_err(|error| format!("Golden-4 Windows stable rewind failed: {error}"))?;
        let mut second = Vec::new();
        second
            .try_reserve_exact(length as usize)
            .map_err(|_| "Golden-4 Windows stable reread allocation failed".to_string())?;
        Read::by_ref(&mut file)
            .take(length + 1)
            .read_to_end(&mut second)
            .map_err(|error| format!("Golden-4 Windows stable reread failed: {error}"))?;
        if first != second || first.len() as u64 != length {
            return Err("Golden-4 Windows source changed during stable read".into());
        }
        Ok(first)
    }

    fn publish(
        &mut self,
        relative: &ControlRelative,
        bytes: &[u8],
        cap: u64,
    ) -> Result<(), String> {
        if bytes.is_empty() || bytes.len() as u64 > cap {
            return Err("Golden-4 Windows publication bytes are outside the bounded cap".into());
        }
        self.admit_parent(relative)?;
        let final_path = self.path.join(&relative.text);
        let final_parent = final_path
            .parent()
            .ok_or_else(|| "Golden-4 Windows target has no parent".to_string())?;
        self.recover_stale_temps(final_parent)?;
        let mut random = [0_u8; 16];
        OsRng.fill_bytes(&mut random);
        let mut temp_name = String::with_capacity(46);
        temp_name.push_str(".golden4-");
        for byte in random {
            use std::fmt::Write as _;
            write!(&mut temp_name, "{byte:02x}").expect("writing into a String cannot fail");
        }
        temp_name.push_str(".part");
        let temp_path = final_parent.join(temp_name);
        let mut temp = self.context.create_temp(&temp_path)?;
        if let Err(error) = temp.write_all(bytes).and_then(|()| temp.sync_all()) {
            drop(temp);
            let cleanup = self.context.remove_file(&temp_path);
            return match cleanup {
                Ok(()) => Err(format!("Golden-4 Windows temp write/sync failed: {error}")),
                Err(cleanup) => Err(format!(
                    "Golden-4 Windows temp write/sync failed: {error}; cleanup failed: {cleanup}"
                )),
            };
        }
        drop(temp);
        if let Err(error) = self.context.publish_no_replace(&temp_path, &final_path) {
            if error.final_may_be_visible() {
                return Err(format!(
                    "Golden-4 Windows final may be visible; publication state is indeterminate: {error}"
                ));
            }
            let cleanup = self.context.remove_file(&temp_path);
            return match cleanup {
                Ok(()) => Err(format!(
                    "Golden-4 Windows no-replace publication failed: {error}"
                )),
                Err(cleanup) => Err(format!(
                    "Golden-4 Windows no-replace publication failed: {error}; cleanup failed: {cleanup}"
                )),
            };
        }
        let observed = self.read(relative, cap)?;
        if observed != bytes {
            return Err("Golden-4 Windows reopened publication bytes differ".into());
        }
        Ok(())
    }
}

fn relay_prepare(root: &Path) -> Result<String, String> {
    #[cfg(unix)]
    {
        let context = UnixRoot::open(root)?;
        let relay = context.child_directory("relay", true)?;
        rustix::fs::flock(&relay, rustix::fs::FlockOperation::LockExclusive)
            .map_err(|error| format!("relay directory lock failed: {error}"))?;
        context.recover_stale_temps(&relay, is_reserved_temp_name, "Golden-4 relay")?;
        let mut directory = rustix::fs::Dir::read_from(&relay)
            .map_err(|error| format!("relay directory enumeration failed: {error}"))?;
        for entry in &mut directory {
            let entry =
                entry.map_err(|error| format!("relay directory entry read failed: {error}"))?;
            let name = entry
                .file_name()
                .to_str()
                .map_err(|_| "relay directory entry name is not UTF-8".to_string())?;
            if !matches!(name, "." | "..") {
                return Err("relay directory must be empty when prepared".into());
            }
        }
        context.revalidate()?;
    }
    #[cfg(windows)]
    {
        let mut context = WindowsRoot::open(root)?;
        let relay = root.join("relay");
        context.context.create_or_open_directory(&relay)?;
        let mut reserved = Vec::new();
        for (index, entry) in context.context.read_directory(&relay)?.enumerate() {
            if index >= 512 {
                return Err("relay directory exceeds its bounded entry cap".into());
            }
            let entry = entry
                .map_err(|error| format!("relay directory entry enumeration failed: {error}"))?;
            let name = entry
                .file_name()
                .to_str()
                .ok_or_else(|| "relay directory contains a non-UTF-8 entry".to_string())?
                .to_owned();
            if !is_reserved_temp_name(&name) {
                return Err("relay directory contains a foreign non-temp entry".into());
            }
            reserved.push(name);
        }
        for name in reserved {
            context.context.remove_file(&relay.join(name))?;
        }
        let mut entries = context.context.read_directory(&relay)?;
        match entries.next() {
            None => {}
            Some(Ok(_)) => {
                return Err("relay stale-temp recovery did not leave an empty directory".into());
            }
            Some(Err(error)) => {
                return Err(format!(
                    "relay stale-temp post-recovery entry read failed: {error}"
                ));
            }
        }
        if context.context.cleanup_poisoned() {
            return Err("relay stale-temp recovery poisoned the Windows root".into());
        }
        context.revalidate()?;
    }
    #[cfg(not(any(unix, windows)))]
    return Err("Golden-4 operator supports only Unix and Windows".into());
    receipt(
        "relay_prepare",
        0,
        format!("{:x}", Sha256::digest(root.as_os_str().as_encoded_bytes())),
    )
}

fn encode_base64url_32(bytes: &[u8; 32]) -> [u8; 43] {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut encoded = [0_u8; 43];
    let mut source = 0;
    let mut target = 0;
    while source + 3 <= bytes.len() {
        let word = (u32::from(bytes[source]) << 16)
            | (u32::from(bytes[source + 1]) << 8)
            | u32::from(bytes[source + 2]);
        encoded[target] = ALPHABET[((word >> 18) & 63) as usize];
        encoded[target + 1] = ALPHABET[((word >> 12) & 63) as usize];
        encoded[target + 2] = ALPHABET[((word >> 6) & 63) as usize];
        encoded[target + 3] = ALPHABET[(word & 63) as usize];
        source += 3;
        target += 4;
    }
    let word = (u32::from(bytes[30]) << 16) | (u32::from(bytes[31]) << 8);
    encoded[40] = ALPHABET[((word >> 18) & 63) as usize];
    encoded[41] = ALPHABET[((word >> 12) & 63) as usize];
    encoded[42] = ALPHABET[((word >> 6) & 63) as usize];
    encoded
}

fn base64url_value(byte: u8) -> Option<u8> {
    match byte {
        b'A'..=b'Z' => Some(byte - b'A'),
        b'a'..=b'z' => Some(byte - b'a' + 26),
        b'0'..=b'9' => Some(byte - b'0' + 52),
        b'-' => Some(62),
        b'_' => Some(63),
        _ => None,
    }
}

fn is_canonical_credential(bytes: &[u8]) -> bool {
    bytes.len() == 43
        && bytes
            .iter()
            .copied()
            .all(|byte| base64url_value(byte).is_some())
        && base64url_value(bytes[42]).is_some_and(|value| value & 0b11 == 0)
}

#[cfg(unix)]
#[derive(Debug, PartialEq, Eq)]
enum ExistingCredentialState {
    Absent,
    Valid {
        sha256: String,
        identity: (u64, u64),
    },
    ProvenInvalid {
        identity: (u64, u64),
    },
    Uncertain(String),
}

#[cfg(unix)]
fn read_existing_credential(parent: &UnixRoot, file_name: &OsStr) -> ExistingCredentialState {
    let fd = match rustix::fs::openat(
        parent.root_fd(),
        file_name,
        rustix::fs::OFlags::RDONLY
            | rustix::fs::OFlags::NOFOLLOW
            | rustix::fs::OFlags::NONBLOCK
            | rustix::fs::OFlags::CLOEXEC,
        rustix::fs::Mode::empty(),
    ) {
        Ok(fd) => fd,
        Err(error) if error == rustix::io::Errno::NOENT => {
            return match parent.revalidate() {
                Ok(()) => ExistingCredentialState::Absent,
                Err(error) => ExistingCredentialState::Uncertain(format!(
                    "credential absence could not be bound to the retained root: {error}"
                )),
            };
        }
        Err(error) => {
            return ExistingCredentialState::Uncertain(format!(
                "existing credential nofollow open failed: {error}"
            ));
        }
    };
    let before = match rustix::fs::fstat(&fd) {
        Ok(before) => before,
        Err(error) => {
            return ExistingCredentialState::Uncertain(format!(
                "existing credential fstat failed: {error}"
            ));
        }
    };
    if rustix::fs::FileType::from_raw_mode(before.st_mode) != rustix::fs::FileType::RegularFile
        || before.st_nlink != 1
        || stat_dev(&before) != parent.device
        || before.st_uid != rustix::process::geteuid().as_raw()
        || before.st_mode & 0o777 != 0o600
    {
        return ExistingCredentialState::Uncertain(
            "existing credential violates the safely recoverable physical contract".into(),
        );
    }
    let mut file = File::from(fd);
    let mut first = Zeroizing::new(Vec::with_capacity(44));
    if let Err(error) = Read::by_ref(&mut file).take(44).read_to_end(&mut first) {
        return ExistingCredentialState::Uncertain(format!(
            "existing credential read failed: {error}"
        ));
    }
    if let Err(error) = file.seek(SeekFrom::Start(0)) {
        return ExistingCredentialState::Uncertain(format!(
            "existing credential rewind failed: {error}"
        ));
    }
    let mut second = Zeroizing::new(Vec::with_capacity(44));
    if let Err(error) = Read::by_ref(&mut file).take(44).read_to_end(&mut second) {
        return ExistingCredentialState::Uncertain(format!(
            "existing credential reread failed: {error}"
        ));
    }
    let after = match rustix::fs::fstat(&file) {
        Ok(after) => after,
        Err(error) => {
            return ExistingCredentialState::Uncertain(format!(
                "existing credential post-read fstat failed: {error}"
            ));
        }
    };
    let rebound = match rustix::fs::statat(
        parent.root_fd(),
        file_name,
        rustix::fs::AtFlags::SYMLINK_NOFOLLOW,
    ) {
        Ok(rebound) => rebound,
        Err(error) => {
            return ExistingCredentialState::Uncertain(format!(
                "existing credential path revalidation failed: {error}"
            ));
        }
    };
    if let Err(error) = parent.revalidate() {
        return ExistingCredentialState::Uncertain(format!(
            "existing credential root revalidation failed: {error}"
        ));
    }
    if first.as_slice() != second.as_slice()
        || (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime,
            before.st_mtime_nsec,
            before.st_ctime,
            before.st_ctime_nsec,
        ) != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime,
            after.st_mtime_nsec,
            after.st_ctime,
            after.st_ctime_nsec,
        )
        || rustix::fs::FileType::from_raw_mode(rebound.st_mode) != rustix::fs::FileType::RegularFile
        || (
            rebound.st_dev,
            rebound.st_ino,
            rebound.st_size,
            rebound.st_mtime,
            rebound.st_mtime_nsec,
            rebound.st_ctime,
            rebound.st_ctime_nsec,
        ) != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime,
            after.st_mtime_nsec,
            after.st_ctime,
            after.st_ctime_nsec,
        )
    {
        return ExistingCredentialState::Uncertain(
            "existing credential changed or was rebound during verification".into(),
        );
    }
    let identity = stat_identity(&after);
    if is_canonical_credential(&first) && after.st_size == 43 {
        ExistingCredentialState::Valid {
            sha256: format!("{:x}", Sha256::digest(&first)),
            identity,
        }
    } else {
        ExistingCredentialState::ProvenInvalid { identity }
    }
}

#[cfg(unix)]
fn validate_unix_root(path: &Path, require_empty: bool) -> Result<(), String> {
    let root = UnixRoot::open(path)?;
    if require_empty {
        let mut directory = rustix::fs::Dir::read_from(root.root_fd())
            .map_err(|error| format!("control root enumeration failed: {error}"))?;
        for entry in &mut directory {
            let entry =
                entry.map_err(|error| format!("control root entry read failed: {error}"))?;
            let name = entry
                .file_name()
                .to_str()
                .map_err(|_| "control root entry name is not UTF-8".to_string())?;
            if !matches!(name, "." | "..") {
                return Err("control root must be empty".into());
            }
        }
    }
    root.revalidate()?;
    Ok(())
}

#[cfg(not(unix))]
fn validate_unix_root(_path: &Path, _require_empty: bool) -> Result<(), String> {
    Err("Unix root validation is unavailable on this platform".into())
}

fn seal_root(path: &Path) -> Result<String, String> {
    #[cfg(windows)]
    {
        let _context = alfars_persistence::windows_worker_fs::seal_worker_root(path)?;
    }
    #[cfg(not(windows))]
    validate_unix_root(path, true)?;
    receipt(
        "seal_root",
        0,
        format!("{:x}", Sha256::digest(path.as_os_str().as_encoded_bytes())),
    )
}

fn credential_generate(root: &Path) -> Result<String, String> {
    let mut random = Zeroizing::new([0_u8; 32]);
    OsRng.fill_bytes(&mut *random);
    let encoded = Zeroizing::new(encode_base64url_32(&random));
    #[cfg(windows)]
    let provisioning =
        alfars_persistence::windows_worker_fs::provision_worker_credential(root, &encoded);
    #[cfg(not(windows))]
    let provisioning = (|| -> Result<String, String> {
        let file_name = OsStr::new("credential");
        let parent = UnixRoot::open(root)?;
        rustix::fs::flock(parent.root_fd(), rustix::fs::FlockOperation::LockExclusive)
            .map_err(|error| format!("credential root lock failed: {error}"))?;
        parent.recover_stale_temps(
            parent.root_fd(),
            is_reserved_credential_temp_name,
            "credential",
        )?;
        match read_existing_credential(&parent, file_name) {
            ExistingCredentialState::Valid { sha256, .. } => return Ok(sha256),
            ExistingCredentialState::Absent => {}
            ExistingCredentialState::Uncertain(error) => {
                return Err(format!(
                    "existing credential state is uncertain and was preserved: {error}"
                ));
            }
            ExistingCredentialState::ProvenInvalid { identity } => {
                let fd = rustix::fs::openat(
                    parent.root_fd(),
                    file_name,
                    rustix::fs::OFlags::RDWR
                        | rustix::fs::OFlags::NOFOLLOW
                        | rustix::fs::OFlags::NONBLOCK
                        | rustix::fs::OFlags::CLOEXEC,
                    rustix::fs::Mode::empty(),
                )
                .map_err(|error| {
                    format!(
                        "proven-invalid existing credential could not be safely reopened and was preserved: {error}"
                    )
                })?;
                let file = File::from(fd);
                let stat = rustix::fs::fstat(&file).map_err(|error| {
                    format!(
                        "proven-invalid existing credential recovery fstat failed and was preserved: {error}"
                    )
                })?;
                if rustix::fs::FileType::from_raw_mode(stat.st_mode)
                    != rustix::fs::FileType::RegularFile
                    || stat.st_nlink != 1
                    || stat_dev(&stat) != parent.device
                    || stat.st_uid != rustix::process::geteuid().as_raw()
                    || stat.st_mode & 0o777 != 0o600
                    || stat_identity(&stat) != identity
                {
                    return Err(
                        "proven-invalid existing credential changed before recovery and was preserved"
                            .into(),
                    );
                }
                parent
                    .cleanup_created(
                        parent.root_fd(),
                        file_name,
                        &file,
                        identity,
                        "invalid credential",
                    )
                    .map_err(|cleanup| {
                        format!("proven-invalid existing credential was preserved: {cleanup}")
                    })?;
            }
        }
        let temp_name = random_credential_temp_name();
        let fd = match rustix::fs::openat(
            parent.root_fd(),
            temp_name.as_str(),
            rustix::fs::OFlags::RDWR
                | rustix::fs::OFlags::CREATE
                | rustix::fs::OFlags::EXCL
                | rustix::fs::OFlags::NOFOLLOW
                | rustix::fs::OFlags::CLOEXEC,
            rustix::fs::Mode::RUSR | rustix::fs::Mode::WUSR,
        ) {
            Ok(fd) => fd,
            Err(error) => return Err(format!("credential temp create-new failed: {error}")),
        };
        let mut file = File::from(fd);
        let created = match rustix::fs::fstat(&file) {
            Ok(created) => created,
            Err(error) => {
                let primary = format!("credential created-handle fstat failed: {error}");
                let checks = [
                    rustix::fs::fsync(parent.root_fd())
                        .map_err(|sync| format!("credential parent sync failed: {sync}")),
                    parent.revalidate(),
                ];
                return Err(
                    match aggregate_revalidations(Err::<(), _>(primary), checks) {
                        Ok(()) => unreachable!("the primary credential error is retained"),
                        Err(error) => format!(
                            "{error}; unbound credential leaf was preserved and the root is poisoned"
                        ),
                    },
                );
            }
        };
        let created_identity = stat_identity(&created);
        let cleanup = |primary: String, retained: &File| -> String {
            match parent.cleanup_created(
                parent.root_fd(),
                OsStr::new(&temp_name),
                retained,
                created_identity,
                "credential temp",
            ) {
                Ok(()) => primary,
                Err(cleanup) => format!("{primary}; {cleanup}"),
            }
        };
        if rustix::fs::FileType::from_raw_mode(created.st_mode) != rustix::fs::FileType::RegularFile
            || created.st_nlink != 1
            || stat_dev(&created) != parent.device
            || created.st_uid != rustix::process::geteuid().as_raw()
            || created.st_mode & 0o777 != 0o600
            || created.st_size != 0
        {
            return Err(cleanup(
                "credential created handle violates the mode-0600 contract".into(),
                &file,
            ));
        }
        if let Err(error) = file.write_all(&*encoded).and_then(|()| file.sync_all()) {
            return Err(cleanup(
                format!("credential durable write failed: {error}"),
                &file,
            ));
        }
        if let Err(error) = rustix::fs::fsync(parent.root_fd()) {
            return Err(cleanup(
                format!("credential parent sync failed: {error}"),
                &file,
            ));
        }
        if let Err(error) = file.seek(SeekFrom::Start(0)) {
            return Err(cleanup(
                format!("credential verification rewind failed: {error}"),
                &file,
            ));
        }
        let mut verified = Zeroizing::new(Vec::with_capacity(44));
        if let Err(error) = Read::by_ref(&mut file).take(44).read_to_end(&mut verified) {
            return Err(cleanup(
                format!("credential verification read failed: {error}"),
                &file,
            ));
        }
        let after = match rustix::fs::fstat(&file) {
            Ok(after) => after,
            Err(error) => {
                return Err(cleanup(
                    format!("credential verification fstat failed: {error}"),
                    &file,
                ));
            }
        };
        if verified.as_slice() != encoded.as_slice()
            || after.st_size != 43
            || (
                after.st_dev,
                after.st_ino,
                after.st_nlink,
                after.st_uid,
                after.st_mode & 0o777,
            ) != (created.st_dev, created.st_ino, 1, created.st_uid, 0o600)
        {
            return Err(cleanup(
                "credential same-handle verification failed".into(),
                &file,
            ));
        }
        let digest = format!("{:x}", Sha256::digest(&verified));
        let publication = rustix::fs::renameat_with(
            parent.root_fd(),
            temp_name.as_str(),
            parent.root_fd(),
            file_name,
            rustix::fs::RenameFlags::NOREPLACE,
        );
        if let Err(error) = publication {
            let primary = if error == rustix::io::Errno::EXIST {
                "credential final already exists".to_string()
            } else {
                format!("credential atomic no-replace publication failed: {error}")
            };
            let cleanup_result = parent.cleanup_created(
                parent.root_fd(),
                OsStr::new(&temp_name),
                &file,
                created_identity,
                "credential temp",
            );
            if let Err(cleanup) = cleanup_result {
                return Err(format!("{primary}; {cleanup}"));
            }
            if error == rustix::io::Errno::EXIST {
                return match read_existing_credential(&parent, file_name) {
                    ExistingCredentialState::Valid { sha256, .. } => Ok(sha256),
                    ExistingCredentialState::Absent => {
                        Err("credential final disappeared after collision".into())
                    }
                    ExistingCredentialState::ProvenInvalid { .. } => {
                        Err("credential collision final is proven invalid and was preserved".into())
                    }
                    ExistingCredentialState::Uncertain(error) => Err(format!(
                        "credential collision final is uncertain and was preserved: {error}"
                    )),
                };
            }
            return Err(primary);
        }
        let sync = rustix::fs::fsync(parent.root_fd()).map_err(|error| {
            format!("credential final may be visible but root sync failed: {error}")
        });
        let retained = rustix::fs::fstat(&file).map_err(|error| {
            format!("credential final is visible but retained fstat failed: {error}")
        });
        let observed = read_existing_credential(&parent, file_name);
        let observed_check = match (retained.as_ref(), &observed) {
            (
                Ok(retained),
                ExistingCredentialState::Valid {
                    sha256: observed_sha256,
                    identity: observed_identity,
                },
            ) if stat_identity(retained) == created_identity
                && retained.st_nlink == 1
                && *observed_identity == created_identity
                && observed_sha256 == &digest =>
            {
                Ok(())
            }
            (Ok(_), ExistingCredentialState::Valid { .. }) => Err(
                "credential final is visible but identity or digest differs; root is poisoned"
                    .into(),
            ),
            (Err(_), ExistingCredentialState::Valid { .. }) => Ok(()),
            (_, ExistingCredentialState::Absent) => {
                Err("credential final is visible but absent on reopen".into())
            }
            (_, ExistingCredentialState::ProvenInvalid { .. }) => {
                Err("credential final is visible but proven invalid; root is poisoned".into())
            }
            (_, ExistingCredentialState::Uncertain(error)) => Err(format!(
                "credential final is visible but uncertain; root is poisoned: {error}"
            )),
        };
        aggregate_revalidations(
            Ok(()),
            [
                sync,
                retained.as_ref().map(|_| ()).map_err(Clone::clone),
                observed_check,
                parent.revalidate(),
            ],
        )?;
        Ok(digest)
    })();
    let actual_sha256 = provisioning?;
    if !valid_lower_hex(&actual_sha256, 64) {
        return Err("credential provisioning returned a noncanonical SHA-256 receipt".into());
    }
    receipt("credential_generate", 43, actual_sha256)
}

fn relay_export(
    root: &Path,
    source: ControlRelative,
    target: ControlRelative,
    direction: RelayDirection,
    envelope_relative: ControlRelative,
) -> Result<String, String> {
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (root, source, target, direction, envelope_relative);
        return Err("Golden-4 operator supports only Unix and Windows".into());
    }
    #[cfg(unix)]
    let context = OperatorRoot::open(root)?;
    #[cfg(windows)]
    let mut context = OperatorRoot::open(root)?;
    require_native_relay_direction(direction, true)?;
    require_artifact_relay_direction(&source.artifact_kind, direction)?;
    #[cfg(any(unix, windows))]
    let payload_bytes = context.read(&source, MAX_CONTROL_BYTES)?;
    let validated = validate_typed_artifact(&source.artifact_kind, &payload_bytes)?;
    require_artifact_platform(&source.artifact_kind, direction, &validated)?;
    let metadata = relay_metadata(&validated);
    validate_path_binding(&metadata, &source)?;
    validate_path_binding(&metadata, &target)?;
    if source.artifact_kind != target.artifact_kind {
        return Err("Golden-4 relay source and target artifact kinds differ".into());
    }
    let payload_sha256 = format!("{:x}", Sha256::digest(&payload_bytes));
    let manifest = RelayManifest {
        format_version: FORMAT_VERSION,
        artifact_kind: source.artifact_kind,
        direction,
        source_relative: source.text,
        target_relative: target.text.clone(),
        payload_byte_len: payload_bytes.len() as u64,
        payload_sha256: payload_sha256.clone(),
        metadata,
    };
    let envelope = RelayEnvelope {
        format_version: FORMAT_VERSION,
        media_type: RELAY_MEDIA_TYPE.into(),
        manifest,
        payload: raw_json(&payload_bytes, "Golden-4 relay payload")?,
    };
    let envelope_bytes = canonical_bytes(&envelope, "Golden-4 relay envelope")?;
    if envelope_bytes.len() as u64 > MAX_ENVELOPE_BYTES {
        return Err("Golden-4 relay envelope exceeds its bounded cap".into());
    }
    #[cfg(any(unix, windows))]
    context.publish(&envelope_relative, &envelope_bytes, MAX_ENVELOPE_BYTES)?;
    #[cfg(any(unix, windows))]
    context.revalidate()?;
    serde_json::to_string(&RelayReceipt {
        format_version: FORMAT_VERSION,
        operation: "relay_export",
        artifact_kind: &envelope.manifest.artifact_kind,
        direction,
        source_relative: &envelope.manifest.source_relative,
        target_relative: &target.text,
        envelope_relative: &envelope_relative.text,
        payload_byte_len: payload_bytes.len() as u64,
        payload_sha256: &payload_sha256,
        envelope_byte_len: envelope_bytes.len() as u64,
        envelope_sha256: format!("{:x}", Sha256::digest(&envelope_bytes)),
    })
    .map_err(|error| format!("relay export receipt encoding failed: {error}"))
}

fn relay_import(
    root: &Path,
    expected_source: ControlRelative,
    expected_target: ControlRelative,
    expected_direction: RelayDirection,
    expected_envelope_byte_len: u64,
    expected_envelope_sha256: &str,
    envelope_relative: ControlRelative,
) -> Result<String, String> {
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (
            root,
            expected_source,
            expected_target,
            expected_direction,
            expected_envelope_byte_len,
            expected_envelope_sha256,
            envelope_relative,
        );
        return Err("Golden-4 operator supports only Unix and Windows".into());
    }
    #[cfg(unix)]
    let context = OperatorRoot::open(root)?;
    #[cfg(windows)]
    let mut context = OperatorRoot::open(root)?;
    require_native_relay_direction(expected_direction, false)?;
    require_artifact_relay_direction(&expected_target.artifact_kind, expected_direction)?;
    #[cfg(any(unix, windows))]
    let envelope_bytes = context.read(&envelope_relative, MAX_ENVELOPE_BYTES)?;
    let envelope_sha256 = format!("{:x}", Sha256::digest(&envelope_bytes));
    if envelope_bytes.len() as u64 != expected_envelope_byte_len
        || envelope_sha256 != expected_envelope_sha256
    {
        return Err("Golden-4 relay envelope differs from the caller-pinned byte evidence".into());
    }
    bounded_envelope_preflight(&envelope_bytes)?;
    let envelope: RelayEnvelope = serde_json::from_slice(&envelope_bytes)
        .map_err(|error| format!("Golden-4 relay envelope JSON failed: {error}"))?;
    if canonical_bytes(&envelope, "Golden-4 relay envelope")? != envelope_bytes {
        return Err("Golden-4 relay envelope is not canonical compact JSON".into());
    }
    if envelope.format_version != FORMAT_VERSION
        || envelope.media_type != RELAY_MEDIA_TYPE
        || envelope.manifest.format_version != FORMAT_VERSION
        || envelope.manifest.artifact_kind != expected_target.artifact_kind
        || envelope.manifest.direction != expected_direction
        || envelope.manifest.source_relative != expected_source.text
        || envelope.manifest.target_relative != expected_target.text
    {
        return Err(
            "Golden-4 relay envelope differs from expected version/direction/target".into(),
        );
    }
    let source = parse_control_relative(OsStr::new(&envelope.manifest.source_relative))?;
    let declared_target = parse_control_relative(OsStr::new(&envelope.manifest.target_relative))?;
    if source != expected_source || declared_target != expected_target {
        return Err("Golden-4 relay manifest source/target is not the exact parsed route".into());
    }
    let payload_bytes = envelope.payload.get().as_bytes();
    let payload_sha256 = format!("{:x}", Sha256::digest(payload_bytes));
    let validated = validate_typed_artifact(&envelope.manifest.artifact_kind, payload_bytes)?;
    require_artifact_platform(
        &envelope.manifest.artifact_kind,
        expected_direction,
        &validated,
    )?;
    let metadata = relay_metadata(&validated);
    if envelope.manifest.payload_byte_len != payload_bytes.len() as u64
        || envelope.manifest.payload_sha256 != payload_sha256
        || envelope.manifest.metadata != metadata
        || source.artifact_kind != envelope.manifest.artifact_kind
    {
        return Err("Golden-4 relay manifest differs from recomputed payload evidence".into());
    }
    validate_path_binding(&metadata, &source)?;
    validate_path_binding(&metadata, &expected_target)?;
    #[cfg(any(unix, windows))]
    context.publish(&expected_target, payload_bytes, MAX_CONTROL_BYTES)?;
    #[cfg(any(unix, windows))]
    context.revalidate()?;
    serde_json::to_string(&RelayReceipt {
        format_version: FORMAT_VERSION,
        operation: "relay_import",
        artifact_kind: &envelope.manifest.artifact_kind,
        direction: expected_direction,
        source_relative: &expected_source.text,
        target_relative: &expected_target.text,
        envelope_relative: &envelope_relative.text,
        payload_byte_len: payload_bytes.len() as u64,
        payload_sha256: &payload_sha256,
        envelope_byte_len: envelope_bytes.len() as u64,
        envelope_sha256,
    })
    .map_err(|error| format!("relay import receipt encoding failed: {error}"))
}

fn parse_expected_envelope_byte_len(value: &OsStr) -> Result<u64, String> {
    let value = value
        .to_str()
        .ok_or_else(|| "expected envelope byte length must be UTF-8 decimal".to_string())?;
    if value.is_empty()
        || (value.len() > 1 && value.starts_with('0'))
        || !value.bytes().all(|byte| byte.is_ascii_digit())
    {
        return Err("expected envelope byte length is not canonical decimal".into());
    }
    let length = value
        .parse::<u64>()
        .map_err(|_| "expected envelope byte length exceeds u64".to_string())?;
    if length == 0 || length > MAX_ENVELOPE_BYTES {
        return Err("expected envelope byte length is outside the bounded cap".into());
    }
    Ok(length)
}

fn parse_expected_sha256(value: &OsStr) -> Result<&str, String> {
    let value = value
        .to_str()
        .ok_or_else(|| "expected envelope SHA-256 must be UTF-8".to_string())?;
    if !valid_lower_hex(value, 64) {
        return Err("expected envelope SHA-256 must be exact lowercase hex".into());
    }
    Ok(value)
}

fn validate_worker_plan_metadata(
    value: &super::distributed_golden4_worker::Golden4ArtifactMetadata,
    binary_sha256: &str,
) -> Result<WorkerExitEvidence, String> {
    let worker_id = value
        .worker_id
        .as_deref()
        .ok_or_else(|| "Golden-4 worker plan lacks its worker id".to_string())?;
    let session_id = value
        .session_id
        .as_deref()
        .ok_or_else(|| "Golden-4 worker plan lacks its session id".to_string())?;
    let build_binary = value
        .binary_sha256
        .as_deref()
        .ok_or_else(|| "Golden-4 worker plan lacks its binary digest".to_string())?;
    let operating_system = value
        .operating_system
        .as_deref()
        .ok_or_else(|| "Golden-4 worker plan lacks its operating system".to_string())?;
    let expected_os = if cfg!(windows) { "windows" } else { "linux" };
    if value.run_challenge.is_none()
        || !valid_lower_hex(worker_id, 64)
        || !valid_lower_hex(session_id, 64)
        || build_binary != binary_sha256
        || operating_system != expected_os
    {
        return Err("Golden-4 worker plan is stale or differs from binary/platform binding".into());
    }
    Ok(WorkerExitEvidence {
        format_version: FORMAT_VERSION,
        capture_commit: value.capture_commit.clone(),
        worker_id: worker_id.into(),
        session_id: session_id.into(),
        process_exit_code: 0,
    })
}

#[cfg(unix)]
#[derive(Debug, Clone, PartialEq, Eq)]
struct StableInputEvidence {
    byte_len: u64,
    sha256: String,
    device: u64,
    inode: u64,
    modified_seconds: i64,
    modified_nanoseconds: i64,
    changed_seconds: i64,
    changed_nanoseconds: i64,
}

#[cfg(unix)]
#[derive(Debug)]
struct UnixStableInput {
    evidence: StableInputEvidence,
    file: File,
    ancestor_guards: Vec<std::os::fd::OwnedFd>,
    ancestor_identities: Vec<(u64, u64)>,
}

#[cfg(unix)]
fn hash_unix_input(file: &mut File, length: u64) -> Result<String, String> {
    file.seek(SeekFrom::Start(0))
        .map_err(|error| format!("operator input rewind failed: {error}"))?;
    let mut remaining = length;
    let mut buffer = [0_u8; 65_536];
    let mut hash = Sha256::new();
    while remaining != 0 {
        let limit = usize::try_from(remaining.min(buffer.len() as u64))
            .map_err(|_| "operator input read length exceeds usize".to_string())?;
        let read = file
            .read(&mut buffer[..limit])
            .map_err(|error| format!("operator input read failed: {error}"))?;
        if read == 0 {
            return Err("operator input ended before its admitted length".into());
        }
        hash.update(&buffer[..read]);
        remaining -= read as u64;
    }
    let mut extra = [0_u8; 1];
    if file
        .read(&mut extra)
        .map_err(|error| format!("operator input trailing read failed: {error}"))?
        != 0
    {
        return Err("operator input grew during read".into());
    }
    Ok(format!("{:x}", hash.finalize()))
}

#[cfg(unix)]
fn validate_elf_shape(file: &mut File, length: u64) -> Result<(), String> {
    if length < 20 {
        return Err("worker binary is shorter than an ELF identification header".into());
    }
    file.seek(SeekFrom::Start(0))
        .map_err(|error| format!("worker ELF rewind failed: {error}"))?;
    let mut header = [0_u8; 20];
    file.read_exact(&mut header)
        .map_err(|error| format!("worker ELF header read failed: {error}"))?;
    let expected_class = if cfg!(target_pointer_width = "64") {
        2
    } else {
        1
    };
    let expected_machine = if cfg!(target_arch = "x86_64") {
        62
    } else if cfg!(target_arch = "aarch64") {
        183
    } else if cfg!(target_arch = "x86") {
        3
    } else if cfg!(target_arch = "arm") {
        40
    } else if cfg!(target_arch = "riscv64") {
        243
    } else {
        return Err("Golden-4 worker ELF architecture is unsupported".into());
    };
    let object_type = u16::from_le_bytes([header[16], header[17]]);
    let machine = u16::from_le_bytes([header[18], header[19]]);
    if &header[..4] != b"\x7fELF"
        || header[4] != expected_class
        || header[5] != 1
        || header[6] != 1
        || !matches!(object_type, 2 | 3)
        || machine != expected_machine
    {
        return Err("worker binary is not a native little-endian ELF executable".into());
    }
    Ok(())
}

#[cfg(unix)]
fn unix_input_evidence(
    file: &mut File,
    cap: u64,
    executable: bool,
) -> Result<StableInputEvidence, String> {
    use std::os::unix::fs::MetadataExt;

    let metadata = file
        .metadata()
        .map_err(|error| format!("operator input metadata failed: {error}"))?;
    if !metadata.is_file()
        || metadata.nlink() != 1
        || metadata.uid() != rustix::process::geteuid().as_raw()
        || metadata.mode() & 0o022 != 0
        || metadata.len() == 0
        || metadata.len() > cap
        || (executable && metadata.mode() & 0o111 == 0)
    {
        return Err("operator input violates regular/single-link/size/executable shape".into());
    }
    if executable {
        validate_elf_shape(file, metadata.len())?;
    }
    let first = hash_unix_input(file, metadata.len())?;
    let second = hash_unix_input(file, metadata.len())?;
    let after = file
        .metadata()
        .map_err(|error| format!("operator input post-read metadata failed: {error}"))?;
    if first != second
        || (
            metadata.dev(),
            metadata.ino(),
            metadata.len(),
            metadata.mtime(),
            metadata.mtime_nsec(),
            metadata.ctime(),
            metadata.ctime_nsec(),
        ) != (
            after.dev(),
            after.ino(),
            after.len(),
            after.mtime(),
            after.mtime_nsec(),
            after.ctime(),
            after.ctime_nsec(),
        )
    {
        return Err("operator input changed during stable hash".into());
    }
    Ok(StableInputEvidence {
        byte_len: after.len(),
        sha256: first,
        device: after.dev(),
        inode: after.ino(),
        modified_seconds: after.mtime(),
        modified_nanoseconds: after.mtime_nsec(),
        changed_seconds: after.ctime(),
        changed_nanoseconds: after.ctime_nsec(),
    })
}

#[cfg(unix)]
fn unix_ancestor_permissions_admitted(owner: u32, mode: u32, current_uid: u32) -> bool {
    (owner == 0 || owner == current_uid) && (mode & 0o022 == 0 || owner == 0 && mode & 0o1000 != 0)
}

#[cfg(unix)]
fn open_unix_stable_input(
    path: &Path,
    cap: u64,
    executable: bool,
) -> Result<UnixStableInput, String> {
    if fs::canonicalize(path)
        .map_err(|error| format!("operator input canonicalization failed: {error}"))?
        != path
    {
        return Err("operator input path must already be canonical".into());
    }
    let components = path
        .components()
        .filter_map(|component| match component {
            Component::Normal(name) => Some(name),
            _ => None,
        })
        .collect::<Vec<_>>();
    let (file_name, directories) = components
        .split_last()
        .ok_or_else(|| "operator input path has no file member".to_string())?;
    let mut current = rustix::fs::openat(
        rustix::fs::CWD,
        "/",
        directory_flags(),
        rustix::fs::Mode::empty(),
    )
    .map_err(|error| format!("operator input root anchor open failed: {error}"))?;
    let mut ancestor_guards = Vec::with_capacity(directories.len() + 1);
    let mut ancestor_identities = Vec::with_capacity(directories.len() + 1);
    for directory in std::iter::once(None).chain(directories.iter().copied().map(Some)) {
        if let Some(directory) = directory {
            current = rustix::fs::openat(
                &current,
                directory,
                directory_flags(),
                rustix::fs::Mode::empty(),
            )
            .map_err(|error| format!("operator input ancestor open failed: {error}"))?;
        }
        let stat = rustix::fs::fstat(&current)
            .map_err(|error| format!("operator input ancestor fstat failed: {error}"))?;
        let current_uid = rustix::process::geteuid().as_raw();
        if rustix::fs::FileType::from_raw_mode(stat.st_mode) != rustix::fs::FileType::Directory
            || !unix_ancestor_permissions_admitted(stat.st_uid, stat_mode_u32(&stat), current_uid)
        {
            return Err(
                "operator input ancestor must be root/current-user owned and non-writable, except for a root-owned sticky directory"
                    .into(),
            );
        }
        ancestor_identities.push(stat_identity(&stat));
        ancestor_guards.push(current);
        current = rustix::fs::openat(
            ancestor_guards
                .last()
                .expect("the current ancestor guard was retained"),
            ".",
            directory_flags(),
            rustix::fs::Mode::empty(),
        )
        .map_err(|error| format!("operator input ancestor duplicate failed: {error}"))?;
    }
    let parent = ancestor_guards
        .last()
        .ok_or_else(|| "operator input lacks a retained parent".to_string())?;
    let fd = rustix::fs::openat(
        parent,
        *file_name,
        rustix::fs::OFlags::RDONLY
            | rustix::fs::OFlags::NOFOLLOW
            | rustix::fs::OFlags::NONBLOCK
            | rustix::fs::OFlags::CLOEXEC,
        rustix::fs::Mode::empty(),
    )
    .map_err(|error| format!("operator input nofollow open failed: {error}"))?;
    let mut file = File::from(fd);
    let evidence = unix_input_evidence(&mut file, cap, executable)?;
    Ok(UnixStableInput {
        evidence,
        file,
        ancestor_guards,
        ancestor_identities,
    })
}

#[cfg(unix)]
fn stable_absolute_evidence(
    path: &Path,
    cap: u64,
    executable: bool,
) -> Result<StableInputEvidence, String> {
    Ok(open_unix_stable_input(path, cap, executable)?.evidence)
}

#[cfg(all(test, unix))]
fn require_stable_input(
    path: &Path,
    expected: &StableInputEvidence,
    cap: u64,
    executable: bool,
    label: &str,
) -> Result<(), String> {
    let observed = stable_absolute_evidence(path, cap, executable)?;
    if &observed != expected {
        return Err(format!("{label} changed while the supervised process ran"));
    }
    Ok(())
}

#[cfg(unix)]
fn revalidate_unix_stable_input(
    input: &mut UnixStableInput,
    path: &Path,
    cap: u64,
    executable: bool,
    label: &str,
) -> Result<(), String> {
    for (guard, expected) in input.ancestor_guards.iter().zip(&input.ancestor_identities) {
        let stat = rustix::fs::fstat(guard)
            .map_err(|error| format!("{label} retained ancestor fstat failed: {error}"))?;
        let current_uid = rustix::process::geteuid().as_raw();
        if stat_identity(&stat) != *expected
            || rustix::fs::FileType::from_raw_mode(stat.st_mode) != rustix::fs::FileType::Directory
            || !unix_ancestor_permissions_admitted(stat.st_uid, stat_mode_u32(&stat), current_uid)
        {
            return Err(format!(
                "{label} retained ancestor changed its identity or permission contract"
            ));
        }
    }
    let held = unix_input_evidence(&mut input.file, cap, executable)?;
    let rebound = stable_absolute_evidence(path, cap, executable)?;
    if held != input.evidence || rebound != input.evidence {
        return Err(format!(
            "{label} changed or was substituted while supervised"
        ));
    }
    Ok(())
}

fn worker_command(worker_binary: &Path, config: &Path, control_root: &Path) -> Command {
    let mut command = Command::new(worker_binary);
    command.env_clear();
    #[cfg(windows)]
    for name in ["SystemRoot", "WINDIR", "TEMP", "TMP"] {
        if let Some(value) = std::env::var_os(name) {
            command.env(name, value);
        }
    }
    command
        .arg("--config")
        .arg(config)
        .env("ALFARS_GOLDEN4_CONTROL_ROOT", control_root)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit());
    command
}

fn aggregate_revalidations<T>(
    primary: Result<T, String>,
    checks: impl IntoIterator<Item = Result<(), String>>,
) -> Result<T, String> {
    let errors = checks
        .into_iter()
        .filter_map(Result::err)
        .collect::<Vec<_>>();
    match (primary, errors.is_empty()) {
        (Ok(value), true) => Ok(value),
        (Err(primary), true) => Err(primary),
        (Ok(_), false) => Err(format!(
            "Golden-4 supervisor revalidation failed: {}",
            errors.join("; ")
        )),
        (Err(primary), false) => Err(format!(
            "{primary}; Golden-4 supervisor revalidation also failed: {}",
            errors.join("; ")
        )),
    }
}

#[cfg(any(windows, test))]
fn admit_spawn_after_revalidation(
    spawn: Result<std::process::Child, String>,
    checks: impl IntoIterator<Item = Result<(), String>>,
) -> Result<std::process::Child, String> {
    let checked = aggregate_revalidations(Ok(()), checks);
    match (spawn, checked) {
        (Ok(child), Ok(())) => Ok(child),
        (Ok(mut child), Err(error)) => Err(cleanup_child_after_error(&mut child, error)),
        (Err(spawn), Ok(())) => Err(spawn),
        (Err(spawn), Err(checks)) => Err(format!("{spawn}; {checks}")),
    }
}

fn terminate_and_reap(child: &mut std::process::Child, primary: String) -> String {
    let kill = child
        .kill()
        .map_err(|error| format!("supervised child termination failed: {error}"));
    let wait = child
        .wait()
        .map(|_| ())
        .map_err(|error| format!("supervised child reap failed: {error}"));
    let cleanup = [kill, wait]
        .into_iter()
        .filter_map(Result::err)
        .collect::<Vec<_>>();
    if cleanup.is_empty() {
        primary
    } else {
        format!("{primary}; {}", cleanup.join("; "))
    }
}

fn cleanup_child_after_error(child: &mut std::process::Child, primary: String) -> String {
    match child.try_wait() {
        Ok(Some(_)) => primary,
        Ok(None) => terminate_and_reap(child, primary),
        Err(error) => terminate_and_reap(
            child,
            format!("{primary}; supervised child cleanup poll failed: {error}"),
        ),
    }
}

#[cfg(unix)]
fn take_proven_plan_pair<B, M>(bound: &mut Option<B>, metadata: &mut Option<M>) -> Option<(B, M)> {
    if bound.is_none() || metadata.is_none() {
        return None;
    }
    Some((
        bound.take().expect("bound plan presence was checked"),
        metadata
            .take()
            .expect("bound plan metadata presence was checked"),
    ))
}

fn require_exact_zero(status: &std::process::ExitStatus) -> Result<(), String> {
    if status.code() == Some(0) {
        Ok(())
    } else {
        Err("alfars-worker did not exit with the exact code 0".into())
    }
}

#[cfg(unix)]
fn inherited_fd_path(file: &File) -> PathBuf {
    use std::os::fd::AsRawFd;
    PathBuf::from(format!("/proc/self/fd/{}", file.as_raw_fd()))
}

#[cfg(unix)]
fn run_worker_unix(
    worker_binary: &Path,
    config: &Path,
    control_root: &Path,
    exit_root: &Path,
) -> Result<String, String> {
    let binary_name = worker_binary
        .file_name()
        .and_then(OsStr::to_str)
        .ok_or_else(|| "worker binary has no UTF-8 file name".to_string())?;
    let expected_name = if cfg!(windows) {
        "alfars-worker.exe"
    } else {
        "alfars-worker"
    };
    if binary_name != expected_name {
        return Err(format!(
            "worker binary file name must be exactly {expected_name}"
        ));
    }
    if !cfg!(target_os = "linux") {
        return Err(
            "Golden-4 Unix worker supervision requires Linux /proc descriptor paths".into(),
        );
    }
    let mut binary = open_unix_stable_input(worker_binary, 1_073_741_824, true)?;
    let mut config_input = open_unix_stable_input(config, 1_048_576, false)?;
    let control = UnixRoot::open(control_root)?;
    let exit = UnixRoot::open(exit_root)?;
    if control.overlaps(&exit) {
        return Err(
            "worker control root and exit root must be physically disjoint and non-nested".into(),
        );
    }
    let plan_relative = parse_control_relative(OsStr::new("plan.json"))?;
    if control
        .try_read_bound(&plan_relative, MAX_CONTROL_BYTES)?
        .is_some()
    {
        return Err("Golden-4 worker control root contains a stale pre-spawn plan".into());
    }
    config_input
        .file
        .seek(SeekFrom::Start(0))
        .map_err(|error| format!("worker config retained-handle rewind failed: {error}"))?;
    rustix::io::fcntl_setfd(&config_input.file, rustix::io::FdFlags::empty())
        .map_err(|error| format!("worker config descriptor inheritance failed: {error}"))?;
    let binary_exec_path = inherited_fd_path(&binary.file);
    let config_read_path = inherited_fd_path(&config_input.file);
    let child = worker_command(&binary_exec_path, &config_read_path, control_root)
        .spawn()
        .map_err(|error| format!("alfars-worker spawn/wait failed: {error}"));
    let inheritance_restore =
        rustix::io::fcntl_setfd(&config_input.file, rustix::io::FdFlags::CLOEXEC).map_err(
            |error| format!("supervisor descriptor inheritance restoration failed: {error}"),
        );
    let mut child = match (child, inheritance_restore) {
        (Ok(child), Ok(())) => child,
        (Err(spawn), Ok(())) => return Err(spawn),
        (Err(spawn), Err(restore)) => return Err(format!("{spawn}; {restore}")),
        (Ok(mut child), Err(restore)) => {
            return Err(cleanup_child_after_error(&mut child, restore));
        }
    };
    let deadline = Instant::now() + WORKER_SUPERVISION_TIMEOUT;
    let mut retained_plan = None;
    let mut retained_plan_metadata = None;
    let execution = (|| -> Result<(WorkerExitEvidence, UnixBoundFile, String), String> {
        let status = loop {
            if Instant::now() >= deadline {
                return Err("alfars-worker exceeded the bounded supervision timeout".into());
            }
            match child
                .try_wait()
                .map_err(|error| format!("alfars-worker status poll failed: {error}"))?
            {
                Some(status) => break status,
                None if retained_plan.is_none() => {
                    if let Some(candidate) =
                        control.try_read_bound(&plan_relative, MAX_CONTROL_BYTES)?
                    {
                        retained_plan = Some(candidate);
                        let plan = validate_typed_artifact(
                            "plan",
                            &retained_plan.as_ref().expect("retained plan exists").bytes,
                        )?;
                        if child
                            .try_wait()
                            .map_err(|error| {
                                format!("alfars-worker live-plan status poll failed: {error}")
                            })?
                            .is_none()
                        {
                            retained_plan_metadata = Some(plan);
                        }
                    }
                }
                None => {}
            }
            std::thread::sleep(WORKER_POLL_INTERVAL);
        };
        require_exact_zero(&status)?;
        let (bound, plan) = take_proven_plan_pair(
            &mut retained_plan,
            &mut retained_plan_metadata,
        )
        .ok_or_else(|| {
            "alfars-worker plan bytes and metadata were not both proven while the supervised child was live"
                .to_string()
        })?;
        control.revalidate_bound(&plan_relative, MAX_CONTROL_BYTES, &bound)?;
        let evidence = validate_worker_plan_metadata(&plan, &binary.evidence.sha256)?;
        let plan_sha256 = format!("{:x}", Sha256::digest(&bound.bytes));
        Ok((evidence, bound, plan_sha256))
    })()
    .map_err(|error| cleanup_child_after_error(&mut child, error));
    let mut checks = vec![
        revalidate_unix_stable_input(&mut config_input, config, 1_048_576, false, "worker config"),
        revalidate_unix_stable_input(
            &mut binary,
            worker_binary,
            1_073_741_824,
            true,
            "worker binary",
        ),
        control.revalidate(),
        exit.revalidate(),
    ];
    if let Some(bound) = retained_plan.as_ref() {
        checks.push(control.revalidate_bound(&plan_relative, MAX_CONTROL_BYTES, bound));
    }
    let checked = aggregate_revalidations(execution, checks);
    let (evidence, bound_plan, plan_sha256) = checked?;
    let evidence_relative =
        parse_control_relative(OsStr::new(&format!("{}.json", evidence.worker_id)))?;
    let evidence_bytes = canonical_bytes(&evidence, "Golden-4 worker exit evidence")?;
    let publication = exit.publish(&evidence_relative, &evidence_bytes, MAX_CONTROL_BYTES);
    let final_visible = publication.is_ok();
    aggregate_revalidations(
        publication,
        [
            control.revalidate_bound(&plan_relative, MAX_CONTROL_BYTES, &bound_plan),
            control.revalidate(),
            exit.revalidate(),
            revalidate_unix_stable_input(
                &mut config_input,
                config,
                1_048_576,
                false,
                "worker config",
            ),
            revalidate_unix_stable_input(
                &mut binary,
                worker_binary,
                1_073_741_824,
                true,
                "worker binary",
            ),
        ],
    )
    .map_err(|error| {
        if final_visible {
            format!("Golden-4 exit evidence is visible; {error}")
        } else {
            error
        }
    })?;
    serde_json::to_string(&WorkerReceipt {
        format_version: FORMAT_VERSION,
        operation: "run_worker",
        capture_commit: &evidence.capture_commit,
        worker_id: &evidence.worker_id,
        session_id: &evidence.session_id,
        process_exit_code: 0,
        binary_sha256: &binary.evidence.sha256,
        config_sha256: &config_input.evidence.sha256,
        plan_sha256: &plan_sha256,
        evidence_relative: &evidence_relative.text,
        evidence_sha256: format!("{:x}", Sha256::digest(&evidence_bytes)),
    })
    .map_err(|error| format!("worker receipt encoding failed: {error}"))
}

#[cfg(windows)]
struct WindowsBoundPlan {
    bytes: Vec<u8>,
    sha256: String,
    input: alfars_persistence::windows_worker_fs::WindowsStableInput,
}

#[cfg(windows)]
fn windows_stable_input_check(
    input: &mut alfars_persistence::windows_worker_fs::WindowsStableInput,
    expected_sha256: &str,
    label: &str,
) -> Result<(), String> {
    let observed = input.sha256()?;
    input.revalidate()?;
    if observed != expected_sha256 {
        return Err(format!(
            "{label} bytes changed while the supervised process ran"
        ));
    }
    Ok(())
}

#[cfg(windows)]
fn windows_bound_plan_check(
    control: &mut WindowsRoot,
    relative: &ControlRelative,
    bound: &mut WindowsBoundPlan,
) -> Result<(), String> {
    windows_stable_input_check(&mut bound.input, &bound.sha256, "worker plan")?;
    let bytes = control.read(relative, MAX_CONTROL_BYTES)?;
    if bytes != bound.bytes || format!("{:x}", Sha256::digest(&bytes)) != bound.sha256 {
        return Err("Golden-4 retained worker plan changed or was substituted".into());
    }
    Ok(())
}

#[cfg(windows)]
fn run_worker_windows(
    worker_binary: &Path,
    config: &Path,
    control_root: &Path,
    exit_root: &Path,
) -> Result<String, String> {
    if worker_binary.file_name().and_then(OsStr::to_str) != Some("alfars-worker.exe") {
        return Err("worker binary file name must be exactly alfars-worker.exe".into());
    }
    let mut binary_input = alfars_persistence::windows_worker_fs::open_stable_input(
        worker_binary,
        1_073_741_824,
        true,
    )?;
    let binary_sha256 = binary_input.sha256()?;
    let mut config_input =
        alfars_persistence::windows_worker_fs::open_stable_input(config, 1_048_576, false)?;
    let config_sha256 = config_input.sha256()?;
    let mut control = WindowsRoot::open(control_root)?;
    let mut exit = WindowsRoot::open(exit_root)?;
    if control.overlaps(&exit)? {
        return Err(
            "worker control root and exit root must be physically disjoint and non-nested".into(),
        );
    }
    let plan_relative = parse_control_relative(OsStr::new("plan.json"))?;
    if control.file_exists(&plan_relative)? {
        return Err("Golden-4 worker control root contains a stale pre-spawn plan".into());
    }
    let spawn = worker_command(worker_binary, config, control_root)
        .spawn()
        .map_err(|error| format!("alfars-worker spawn/wait failed: {error}"));
    let mut child = admit_spawn_after_revalidation(
        spawn,
        [
            windows_stable_input_check(&mut config_input, &config_sha256, "worker config"),
            windows_stable_input_check(&mut binary_input, &binary_sha256, "worker binary"),
            control.revalidate(),
            exit.revalidate(),
        ],
    )?;
    let deadline = Instant::now() + WORKER_SUPERVISION_TIMEOUT;
    let mut retained_plan = None;
    let mut retained_evidence = None;
    let execution = (|| -> Result<(WorkerExitEvidence, WindowsBoundPlan), String> {
        let status = loop {
            if Instant::now() >= deadline {
                return Err("alfars-worker exceeded the bounded supervision timeout".into());
            }
            match child
                .try_wait()
                .map_err(|error| format!("alfars-worker status poll failed: {error}"))?
            {
                Some(status) => break status,
                None if retained_plan.is_none() && control.file_exists(&plan_relative)? => {
                    let plan_path = control.path.join(&plan_relative.text);
                    let mut input = alfars_persistence::windows_worker_fs::open_stable_input(
                        &plan_path,
                        MAX_CONTROL_BYTES,
                        false,
                    )?;
                    let sha256 = input.sha256()?;
                    let bytes = control.read(&plan_relative, MAX_CONTROL_BYTES)?;
                    if format!("{:x}", Sha256::digest(&bytes)) != sha256 {
                        return Err(
                            "Golden-4 live plan differs between its retained input and root read"
                                .into(),
                        );
                    }
                    retained_plan = Some(WindowsBoundPlan {
                        bytes,
                        sha256,
                        input,
                    });
                    let plan = validate_typed_artifact(
                        "plan",
                        &retained_plan.as_ref().expect("retained plan exists").bytes,
                    )?;
                    if child
                        .try_wait()
                        .map_err(|error| {
                            format!("alfars-worker live-plan status poll failed: {error}")
                        })?
                        .is_none()
                    {
                        let evidence = validate_worker_plan_metadata(&plan, &binary_sha256)?;
                        retained_evidence = Some(evidence);
                    }
                }
                None => {}
            }
            std::thread::sleep(WORKER_POLL_INTERVAL);
        };
        require_exact_zero(&status)?;
        let evidence = retained_evidence.take().ok_or_else(|| {
            "alfars-worker plan was not bound while the supervised child was live".to_string()
        })?;
        let mut bound = retained_plan.take().ok_or_else(|| {
            "alfars-worker retained plan disappeared before exact exit".to_string()
        })?;
        windows_bound_plan_check(&mut control, &plan_relative, &mut bound)?;
        Ok((evidence, bound))
    })()
    .map_err(|error| cleanup_child_after_error(&mut child, error));
    let mut checks = Vec::new();
    checks.push(windows_stable_input_check(
        &mut config_input,
        &config_sha256,
        "worker config",
    ));
    checks.push(windows_stable_input_check(
        &mut binary_input,
        &binary_sha256,
        "worker binary",
    ));
    checks.push(control.revalidate());
    checks.push(exit.revalidate());
    if let Some(bound) = retained_plan.as_mut() {
        checks.push(windows_bound_plan_check(
            &mut control,
            &plan_relative,
            bound,
        ));
    }
    let (evidence, mut bound_plan) = aggregate_revalidations(execution, checks)?;
    let evidence_relative =
        parse_control_relative(OsStr::new(&format!("{}.json", evidence.worker_id)))?;
    let evidence_bytes = canonical_bytes(&evidence, "Golden-4 worker exit evidence")?;
    let publication = exit.publish(&evidence_relative, &evidence_bytes, MAX_CONTROL_BYTES);
    let final_visible = publication.is_ok();
    let mut postchecks = Vec::new();
    postchecks.push(windows_bound_plan_check(
        &mut control,
        &plan_relative,
        &mut bound_plan,
    ));
    postchecks.push(control.revalidate());
    postchecks.push(exit.revalidate());
    postchecks.push(windows_stable_input_check(
        &mut config_input,
        &config_sha256,
        "worker config",
    ));
    postchecks.push(windows_stable_input_check(
        &mut binary_input,
        &binary_sha256,
        "worker binary",
    ));
    aggregate_revalidations(publication, postchecks).map_err(|error| {
        if final_visible {
            format!("Golden-4 exit evidence is visible; {error}")
        } else {
            error
        }
    })?;
    serde_json::to_string(&WorkerReceipt {
        format_version: FORMAT_VERSION,
        operation: "run_worker",
        capture_commit: &evidence.capture_commit,
        worker_id: &evidence.worker_id,
        session_id: &evidence.session_id,
        process_exit_code: 0,
        binary_sha256: &binary_sha256,
        config_sha256: &config_sha256,
        plan_sha256: &bound_plan.sha256,
        evidence_relative: &evidence_relative.text,
        evidence_sha256: format!("{:x}", Sha256::digest(&evidence_bytes)),
    })
    .map_err(|error| format!("worker receipt encoding failed: {error}"))
}

fn run_worker(
    worker_binary: &Path,
    config: &Path,
    control_root: &Path,
    exit_root: &Path,
) -> Result<String, String> {
    #[cfg(unix)]
    return run_worker_unix(worker_binary, config, control_root, exit_root);
    #[cfg(windows)]
    return run_worker_windows(worker_binary, config, control_root, exit_root);
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (worker_binary, config, control_root, exit_root);
        Err("Golden-4 operator supports only Unix and Windows".into())
    }
}

fn parse_named_options<'a>(
    arguments: &'a [OsString],
    expected: &[&str],
) -> Result<std::collections::BTreeMap<String, &'a OsStr>, String> {
    if arguments.len() != expected.len() * 2 {
        return Err("operator command has a missing or extra option".into());
    }
    let mut options = std::collections::BTreeMap::new();
    for pair in arguments.chunks_exact(2) {
        let flag = pair[0]
            .to_str()
            .ok_or_else(|| "operator option name must be UTF-8".to_string())?;
        if !expected.contains(&flag)
            || options
                .insert(flag.to_owned(), pair[1].as_os_str())
                .is_some()
        {
            return Err("operator command has an unknown or duplicate option".into());
        }
    }
    if expected.iter().any(|flag| !options.contains_key(*flag)) {
        return Err("operator command lacks a required option".into());
    }
    Ok(options)
}

fn option<'a>(options: &'a std::collections::BTreeMap<String, &'a OsStr>, name: &str) -> &'a OsStr {
    options.get(name).copied().expect("required option parsed")
}

/// Execute one exact offline Golden-4 operator command.
pub fn run_golden4_operator<I, S>(arguments: I) -> Result<String, String>
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    let arguments = arguments.into_iter().map(Into::into).collect::<Vec<_>>();
    let Some(command) = arguments.first().and_then(|value| value.to_str()) else {
        return Err("alfars-golden4 requires one UTF-8 subcommand".into());
    };
    let values = &arguments[1..];
    match command {
        "seal-root" => {
            let options = parse_named_options(values, &["--path"])?;
            seal_root(&require_absolute(option(&options, "--path"), "root path")?)
        }
        "credential-generate" => {
            let options = parse_named_options(values, &["--root"])?;
            credential_generate(&require_absolute(option(&options, "--root"), "credential root")?)
        }
        "relay-prepare" => {
            let options = parse_named_options(values, &["--root"])?;
            relay_prepare(&require_absolute(option(&options, "--root"), "relay root")?)
        }
        "relay-export" => {
            let options = parse_named_options(
                values,
                &[
                    "--root",
                    "--source-relative",
                    "--target-relative",
                    "--direction",
                    "--envelope-relative",
                ],
            )?;
            relay_export(
                &require_absolute(option(&options, "--root"), "relay root")?,
                parse_control_relative(option(&options, "--source-relative"))?,
                parse_control_relative(option(&options, "--target-relative"))?,
                RelayDirection::parse(option(&options, "--direction"))?,
                parse_envelope_relative(option(&options, "--envelope-relative"))?,
            )
        }
        "relay-import" => {
            let options = parse_named_options(
                values,
                &[
                    "--root",
                    "--expected-source-relative",
                    "--expected-target-relative",
                    "--expected-direction",
                    "--expected-envelope-byte-len",
                    "--expected-envelope-sha256",
                    "--envelope-relative",
                ],
            )?;
            relay_import(
                &require_absolute(option(&options, "--root"), "relay root")?,
                parse_control_relative(option(&options, "--expected-source-relative"))?,
                parse_control_relative(option(&options, "--expected-target-relative"))?,
                RelayDirection::parse(option(&options, "--expected-direction"))?,
                parse_expected_envelope_byte_len(option(
                    &options,
                    "--expected-envelope-byte-len",
                ))?,
                parse_expected_sha256(option(&options, "--expected-envelope-sha256"))?,
                parse_envelope_relative(option(&options, "--envelope-relative"))?,
            )
        }
        "run-worker" => {
            let options = parse_named_options(
                values,
                &[
                    "--worker-binary",
                    "--config",
                    "--control-root",
                    "--exit-root",
                ],
            )?;
            run_worker(
                &require_absolute(option(&options, "--worker-binary"), "worker binary")?,
                &require_absolute(option(&options, "--config"), "worker config")?,
                &require_absolute(option(&options, "--control-root"), "control root")?,
                &require_absolute(option(&options, "--exit-root"), "exit root")?,
            )
        }
        _ => Err(concat!(
            "usage: alfars-golden4 seal-root --path ABS | ",
            "credential-generate --root ABS | ",
            "relay-prepare --root ABS | ",
            "relay-export --root ABS --source-relative REL --target-relative REL ",
            "--direction linux-to-windows|windows-to-linux --envelope-relative relay/NAME | ",
            "relay-import --root ABS --expected-source-relative REL --expected-target-relative REL ",
            "--expected-direction linux-to-windows|windows-to-linux ",
            "--expected-envelope-byte-len N --expected-envelope-sha256 HEX64 ",
            "--envelope-relative relay/NAME | ",
            "run-worker --worker-binary ABS --config ABS --control-root ABS --exit-root ABS"
        )
        .into()),
    }
}

#[cfg(all(test, unix))]
mod tests {
    use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
    use std::sync::{Arc, Barrier};

    use super::*;

    fn private_root() -> tempfile::TempDir {
        let root =
            tempfile::tempdir_in(Path::new(env!("CARGO_MANIFEST_DIR")).join("target")).unwrap();
        fs::set_permissions(root.path(), fs::Permissions::from_mode(0o700)).unwrap();
        root
    }

    fn secure_input_root() -> tempfile::TempDir {
        let home = fs::canonicalize(
            std::env::var_os("HOME").expect("the Unix test runner must declare its home"),
        )
        .unwrap();
        let root = tempfile::tempdir_in(home).unwrap();
        fs::set_permissions(root.path(), fs::Permissions::from_mode(0o700)).unwrap();
        root
    }

    fn private_directory(path: &Path) {
        fs::DirBuilder::new().mode(0o700).create(path).unwrap();
    }

    fn private_file(path: &Path, bytes: &[u8]) {
        let mut options = fs::OpenOptions::new();
        options.write(true).create_new(true).mode(0o600);
        let mut file = options.open(path).unwrap();
        file.write_all(bytes).unwrap();
        file.sync_all().unwrap();
        let parent = File::open(path.parent().unwrap()).unwrap();
        parent.sync_all().unwrap();
    }

    #[derive(Serialize)]
    struct NodeBindingFixture {
        worker_id: String,
        session_id: String,
        coordinator_generation: u64,
        plan_sha256: String,
        binary_sha256: String,
    }

    #[derive(Serialize)]
    struct AuthorityRequestFixture {
        format_version: u16,
        capture_commit: String,
        run_challenge: String,
        ordinal: u32,
        execution_order: String,
        pre_lease_graph_fingerprint: String,
        operational_graph_fingerprint: String,
        cold_receipt_roster_sha256: String,
        predecessor_request_sha256: Option<String>,
        frozen_timeout_micros: Option<u64>,
        node_bindings: Vec<NodeBindingFixture>,
    }

    fn request_bytes(ordinal: u32) -> Vec<u8> {
        serde_json::to_vec(&AuthorityRequestFixture {
            format_version: FORMAT_VERSION,
            capture_commit: "a".repeat(40),
            run_challenge: "b".repeat(64),
            ordinal,
            execution_order: if ordinal == 0 || ordinal % 2 == 1 {
                "offline_then_distributed".into()
            } else {
                "distributed_then_offline".into()
            },
            pre_lease_graph_fingerprint: "c".repeat(64),
            operational_graph_fingerprint: "d".repeat(64),
            cold_receipt_roster_sha256: "e".repeat(64),
            predecessor_request_sha256: (ordinal != 0).then(|| "f".repeat(64)),
            frozen_timeout_micros: (ordinal != 0).then_some(1_000_000),
            node_bindings: ["1", "2"]
                .into_iter()
                .map(|digit| NodeBindingFixture {
                    worker_id: digit.repeat(64),
                    session_id: "3".repeat(64),
                    coordinator_generation: 1,
                    plan_sha256: "4".repeat(64),
                    binary_sha256: "5".repeat(64),
                })
                .collect(),
        })
        .unwrap()
    }

    fn exit_bytes(worker: &str) -> Vec<u8> {
        format!(
            "{{\"format_version\":1,\"capture_commit\":\"{}\",\"worker_id\":\"{worker}\",\"session_id\":\"{}\",\"process_exit_code\":0}}",
            "f".repeat(40),
            "e".repeat(64),
        )
        .into_bytes()
    }

    fn prepare_request_root(root: &Path, ordinal: u32) -> PathBuf {
        private_directory(&root.join("requests"));
        relay_prepare(root).unwrap();
        let source = root
            .join("requests")
            .join(format!("authority-request-{ordinal}.json"));
        private_file(&source, &request_bytes(ordinal));
        source
    }

    fn inbound_envelope(
        payload_bytes: &[u8],
        source_relative: &str,
        target_relative: &str,
    ) -> Vec<u8> {
        let source = parse_control_relative(OsStr::new(source_relative)).unwrap();
        let target = parse_control_relative(OsStr::new(target_relative)).unwrap();
        assert_eq!(source.artifact_kind, target.artifact_kind);
        let validated = validate_typed_artifact(&source.artifact_kind, payload_bytes).unwrap();
        let metadata = relay_metadata(&validated);
        serde_json::to_vec(&RelayEnvelope {
            format_version: FORMAT_VERSION,
            media_type: RELAY_MEDIA_TYPE.into(),
            manifest: RelayManifest {
                format_version: FORMAT_VERSION,
                artifact_kind: source.artifact_kind,
                direction: RelayDirection::WindowsToLinux,
                source_relative: source.text,
                target_relative: target.text,
                payload_byte_len: payload_bytes.len() as u64,
                payload_sha256: format!("{:x}", Sha256::digest(payload_bytes)),
                metadata,
            },
            payload: raw_json(payload_bytes, "inbound test payload").unwrap(),
        })
        .unwrap()
    }

    fn relay_import_from_file(
        root: &Path,
        source: ControlRelative,
        target: ControlRelative,
        direction: RelayDirection,
        envelope: ControlRelative,
    ) -> Result<String, String> {
        let bytes = fs::read(root.join(&envelope.text)).unwrap();
        let sha256 = format!("{:x}", Sha256::digest(&bytes));
        relay_import(
            root,
            source,
            target,
            direction,
            bytes.len() as u64,
            &sha256,
            envelope,
        )
    }

    #[test]
    fn golden4_operator_parser_and_closed_relative_grammar_exact() {
        let worker = "c".repeat(64);
        let flat = parse_control_relative(OsStr::new(&format!("{worker}.json"))).unwrap();
        assert_eq!(flat.artifact_kind, "exit");
        assert_eq!(flat.expected_worker.as_deref(), Some(worker.as_str()));
        assert!(parse_control_relative(OsStr::new(&format!("relay/exit-{worker}.json"))).is_err());
        assert!(parse_control_relative(OsStr::new("requests/authority-request-00.json")).is_err());
        assert!(parse_control_relative(OsStr::new("requests/../plan.json")).is_err());
        assert!(parse_control_relative(OsStr::new("distributed_ready/c-1.json")).is_err());
        assert!(parse_envelope_relative(OsStr::new("relay/exit-a.json")).is_err());
        assert!(run_golden4_operator(["relay-export", "--root", "/tmp"]).is_err());

        let encoded = encode_base64url_32(&[0_u8; 32]);
        assert_eq!(&encoded, b"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA");
        let increasing = std::array::from_fn::<_, 32, _>(|index| index as u8);
        assert_eq!(
            &encode_base64url_32(&increasing),
            b"AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8"
        );

        let value = |byte: u8| -> u8 {
            match byte {
                b'A'..=b'Z' => byte - b'A',
                b'a'..=b'z' => byte - b'a' + 26,
                b'0'..=b'9' => byte - b'0' + 52,
                b'-' => 62,
                b'_' => 63,
                _ => panic!("invalid base64url byte"),
            }
        };
        for tail in 0..=u16::MAX {
            let mut bytes = [0_u8; 32];
            bytes[30] = (tail >> 8) as u8;
            bytes[31] = tail as u8;
            let encoded = encode_base64url_32(&bytes);
            let a = value(encoded[40]);
            let b = value(encoded[41]);
            let c = value(encoded[42]);
            assert_eq!((a << 2) | (b >> 4), bytes[30]);
            assert_eq!((b << 4) | (c >> 2), bytes[31]);
            assert_eq!(c & 0b11, 0, "unpadded 32-byte tail must be canonical");
        }
    }

    #[test]
    fn golden4_operator_credential_create_new_same_handle_exact() {
        let root = private_root();
        let credential = root.path().join("credential");
        let receipt = credential_generate(root.path()).unwrap();
        let receipt: serde_json::Value = serde_json::from_str(&receipt).unwrap();
        let bytes = fs::read(&credential).unwrap();
        assert_eq!(bytes.len(), 43);
        assert!(
            bytes
                .iter()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
        );
        assert!(!bytes.contains(&b'\n'));
        assert_eq!(
            receipt["sha256"].as_str().unwrap(),
            format!("{:x}", Sha256::digest(&bytes))
        );
        assert_eq!(receipt["byte_len"], 43);
        assert!(
            !receipt
                .to_string()
                .contains(std::str::from_utf8(&bytes).unwrap())
        );
        let metadata = fs::symlink_metadata(&credential).unwrap();
        assert_eq!(metadata.mode() & 0o777, 0o600);
        assert_eq!(metadata.nlink(), 1);
        let recovered: serde_json::Value =
            serde_json::from_str(&credential_generate(root.path()).unwrap()).unwrap();
        assert_eq!(recovered["sha256"], receipt["sha256"]);
        assert_eq!(fs::read(&credential).unwrap(), bytes);
    }

    #[test]
    fn golden4_operator_credential_recovers_reserved_temp_and_partial_final() {
        let absent = private_root();
        let absent_parent = UnixRoot::open(absent.path()).unwrap();
        assert_eq!(
            read_existing_credential(&absent_parent, OsStr::new("credential")),
            ExistingCredentialState::Absent
        );

        let stale = private_root();
        let stale_name = format!(".credential-{}.tmp", "a".repeat(32));
        private_file(&stale.path().join(&stale_name), b"partial");
        credential_generate(stale.path()).unwrap();
        assert!(!stale.path().join(stale_name).exists());
        assert!(is_canonical_credential(
            &fs::read(stale.path().join("credential")).unwrap()
        ));

        let partial = private_root();
        private_file(&partial.path().join("credential"), b"partial");
        let partial_parent = UnixRoot::open(partial.path()).unwrap();
        assert!(matches!(
            read_existing_credential(&partial_parent, OsStr::new("credential")),
            ExistingCredentialState::ProvenInvalid { .. }
        ));
        drop(partial_parent);
        credential_generate(partial.path()).unwrap();
        assert!(is_canonical_credential(
            &fs::read(partial.path().join("credential")).unwrap()
        ));
        assert!(
            fs::read_dir(partial.path())
                .unwrap()
                .map(|entry| entry.unwrap().file_name())
                .all(|name| !name.to_string_lossy().starts_with(".credential-"))
        );

        let uncertain = private_root();
        private_directory(&uncertain.path().join("credential"));
        let uncertain_parent = UnixRoot::open(uncertain.path()).unwrap();
        assert!(matches!(
            read_existing_credential(&uncertain_parent, OsStr::new("credential")),
            ExistingCredentialState::Uncertain(_)
        ));
        drop(uncertain_parent);
        assert!(
            credential_generate(uncertain.path())
                .unwrap_err()
                .contains("uncertain and was preserved")
        );
        assert!(uncertain.path().join("credential").is_dir());
    }

    #[test]
    fn golden4_operator_failed_spawn_revalidation_reaps_child_and_aggregates_spawn_error() {
        let child = Command::new("/usr/bin/sleep").arg("30").spawn().unwrap();
        let pid = child.id();
        let error = admit_spawn_after_revalidation(
            Ok(child),
            [Err("immediate input revalidation failed".into())],
        )
        .unwrap_err();
        assert!(error.contains("immediate input revalidation failed"));
        assert!(!Path::new(&format!("/proc/{pid}")).exists());

        let error = admit_spawn_after_revalidation(
            Err("spawn failed".into()),
            [Err("root revalidation failed".into())],
        )
        .unwrap_err();
        assert!(error.contains("spawn failed"));
        assert!(error.contains("root revalidation failed"));
    }

    #[test]
    fn golden4_operator_incomplete_live_plan_pair_remains_retained_for_error_checks() {
        let mut bound = Some("bound bytes");
        let mut metadata: Option<&str> = None;
        assert!(take_proven_plan_pair(&mut bound, &mut metadata).is_none());
        assert_eq!(bound, Some("bound bytes"));

        metadata = Some("proven metadata");
        assert_eq!(
            take_proven_plan_pair(&mut bound, &mut metadata),
            Some(("bound bytes", "proven metadata"))
        );
        assert!(bound.is_none());
        assert!(metadata.is_none());
    }

    #[test]
    fn golden4_operator_relay_manifest_payload_and_collision_exact() {
        let source = private_root();
        seal_root(source.path()).unwrap();
        prepare_request_root(source.path(), 0);
        let source_relative =
            parse_control_relative(OsStr::new("requests/authority-request-0.json")).unwrap();
        let target_relative = source_relative.clone();
        let envelope_relative =
            parse_envelope_relative(OsStr::new("relay/request-zero.json")).unwrap();
        let stale_temp = source
            .path()
            .join("relay")
            .join(format!(".golden4-{}.part", "a".repeat(32)));
        private_file(&stale_temp, b"partial");
        let export_receipt = relay_export(
            source.path(),
            source_relative,
            target_relative.clone(),
            RelayDirection::LinuxToWindows,
            envelope_relative.clone(),
        )
        .unwrap();
        assert!(!stale_temp.exists());
        assert!(export_receipt.contains("\"operation\":\"relay_export\""));
        let envelope_bytes = fs::read(source.path().join("relay/request-zero.json")).unwrap();
        assert!(
            std::str::from_utf8(&envelope_bytes)
                .unwrap()
                .contains("\"payload\":{\"format_version\":1")
        );
        assert!(
            relay_export(
                source.path(),
                parse_control_relative(OsStr::new("requests/authority-request-0.json")).unwrap(),
                parse_control_relative(OsStr::new("requests/authority-request-0.json")).unwrap(),
                RelayDirection::WindowsToLinux,
                parse_envelope_relative(OsStr::new("relay/wrong-role.json")).unwrap(),
            )
            .unwrap_err()
            .contains("native host role")
        );

        let inbound_worker = "9".repeat(64);
        let inbound_relative = format!("{inbound_worker}.json");
        let inbound_payload = exit_bytes(&inbound_worker);
        let inbound = inbound_envelope(&inbound_payload, &inbound_relative, &inbound_relative);

        let tampered = private_root();
        seal_root(tampered.path()).unwrap();
        relay_prepare(tampered.path()).unwrap();
        let mut envelope: RelayEnvelope = serde_json::from_slice(&inbound).unwrap();
        envelope.manifest.payload_sha256 = "0".repeat(64);
        private_file(
            &tampered.path().join("relay/request-zero.json"),
            &serde_json::to_vec(&envelope).unwrap(),
        );
        assert!(
            relay_import_from_file(
                tampered.path(),
                parse_control_relative(OsStr::new(&inbound_relative)).unwrap(),
                parse_control_relative(OsStr::new(&inbound_relative)).unwrap(),
                RelayDirection::WindowsToLinux,
                parse_envelope_relative(OsStr::new("relay/request-zero.json")).unwrap(),
            )
            .is_err()
        );
        assert!(!tampered.path().join(&inbound_relative).exists());

        let destination = private_root();
        seal_root(destination.path()).unwrap();
        relay_prepare(destination.path()).unwrap();
        private_file(
            &destination.path().join("relay/request-zero.json"),
            &inbound,
        );
        let inbound_target = parse_control_relative(OsStr::new(&inbound_relative)).unwrap();
        let pinned_error = relay_import(
            destination.path(),
            inbound_target.clone(),
            inbound_target.clone(),
            RelayDirection::WindowsToLinux,
            inbound.len() as u64,
            &"0".repeat(64),
            envelope_relative.clone(),
        )
        .unwrap_err();
        assert!(pinned_error.contains("caller-pinned"));
        let import_receipt = relay_import_from_file(
            destination.path(),
            inbound_target.clone(),
            inbound_target.clone(),
            RelayDirection::WindowsToLinux,
            envelope_relative.clone(),
        )
        .unwrap();
        assert!(import_receipt.contains("\"operation\":\"relay_import\""));
        assert_eq!(
            fs::read(destination.path().join(&inbound_relative)).unwrap(),
            inbound_payload
        );
        let collision = relay_import_from_file(
            destination.path(),
            inbound_target.clone(),
            inbound_target,
            RelayDirection::WindowsToLinux,
            envelope_relative,
        )
        .unwrap_err();
        assert!(collision.contains("already exists"));
        assert!(
            fs::read_dir(destination.path())
                .unwrap()
                .map(|entry| entry.unwrap().file_name())
                .all(|name| !name.to_string_lossy().starts_with(".golden4-"))
        );
    }

    #[test]
    fn golden4_operator_relay_direction_metadata_and_exit_mapping_exact() {
        let mut metadata = super::super::distributed_golden4_worker::Golden4ArtifactMetadata {
            capture_commit: "a".repeat(40),
            run_challenge: Some("b".repeat(64)),
            ordinal: None,
            worker_id: Some("c".repeat(64)),
            session_id: Some("d".repeat(64)),
            binary_sha256: Some("e".repeat(64)),
            operating_system: Some("linux".into()),
        };
        assert!(
            require_artifact_platform("plan", RelayDirection::LinuxToWindows, &metadata).is_err()
        );
        assert!(
            require_artifact_platform("ready", RelayDirection::WindowsToLinux, &metadata).is_err()
        );
        metadata.operating_system = Some("windows".into());
        require_artifact_platform("plan", RelayDirection::LinuxToWindows, &metadata).unwrap();
        require_artifact_platform("ready", RelayDirection::WindowsToLinux, &metadata).unwrap();

        let source = private_root();
        seal_root(source.path()).unwrap();
        relay_prepare(source.path()).unwrap();
        let worker = "d".repeat(64);
        let exit_source = format!("{worker}.json");
        let exit_bytes = exit_bytes(&worker);
        private_file(&source.path().join(&exit_source), &exit_bytes);
        assert!(
            relay_export(
                source.path(),
                parse_control_relative(OsStr::new(&exit_source)).unwrap(),
                parse_control_relative(OsStr::new(&format!("{worker}.json"))).unwrap(),
                RelayDirection::WindowsToLinux,
                parse_envelope_relative(OsStr::new("relay/worker-exit.json")).unwrap(),
            )
            .unwrap_err()
            .contains("native host role")
        );

        let exit_root = private_root();
        seal_root(exit_root.path()).unwrap();
        relay_prepare(exit_root.path()).unwrap();
        private_file(
            &exit_root.path().join("relay/worker-exit.json"),
            &inbound_envelope(&exit_bytes, &exit_source, &exit_source),
        );
        let target = parse_control_relative(OsStr::new(&format!("{worker}.json"))).unwrap();
        let envelope = parse_envelope_relative(OsStr::new("relay/worker-exit.json")).unwrap();
        assert!(
            relay_import_from_file(
                exit_root.path(),
                target.clone(),
                target.clone(),
                RelayDirection::LinuxToWindows,
                envelope.clone(),
            )
            .is_err()
        );
        relay_import_from_file(
            exit_root.path(),
            target.clone(),
            target.clone(),
            RelayDirection::WindowsToLinux,
            envelope,
        )
        .unwrap();
        assert_eq!(
            fs::read(exit_root.path().join(target.text)).unwrap(),
            exit_bytes
        );
    }

    #[test]
    fn golden4_operator_concurrent_import_has_one_no_replace_winner() {
        let destination = private_root();
        seal_root(destination.path()).unwrap();
        relay_prepare(destination.path()).unwrap();
        let worker = "8".repeat(64);
        let relative = format!("{worker}.json");
        let payload = exit_bytes(&worker);
        private_file(
            &destination.path().join("relay/concurrent-request.json"),
            &inbound_envelope(&payload, &relative, &relative),
        );
        let root = Arc::new(destination.path().to_owned());
        let barrier = Arc::new(Barrier::new(3));
        let mut threads = Vec::new();
        for _ in 0..2 {
            let root = Arc::clone(&root);
            let barrier = Arc::clone(&barrier);
            threads.push(std::thread::spawn(move || {
                barrier.wait();
                relay_import_from_file(
                    &root,
                    parse_control_relative(OsStr::new(&format!("{}.json", "8".repeat(64))))
                        .unwrap(),
                    parse_control_relative(OsStr::new(&format!("{}.json", "8".repeat(64))))
                        .unwrap(),
                    RelayDirection::WindowsToLinux,
                    parse_envelope_relative(OsStr::new("relay/concurrent-request.json")).unwrap(),
                )
            }));
        }
        barrier.wait();
        let results = threads
            .into_iter()
            .map(|thread| thread.join().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(results.iter().filter(|result| result.is_ok()).count(), 1);
        assert_eq!(results.iter().filter(|result| result.is_err()).count(), 1);
        assert_eq!(fs::read(root.join(relative)).unwrap(), payload);
    }

    #[test]
    fn golden4_operator_plan_validator_and_nonzero_child_leave_no_exit() {
        let binary_sha256 = "1".repeat(64);
        let plan = super::super::distributed_golden4_worker::Golden4ArtifactMetadata {
            capture_commit: "2".repeat(40),
            run_challenge: Some("3".repeat(64)),
            ordinal: None,
            worker_id: Some("4".repeat(64)),
            session_id: Some("5".repeat(64)),
            binary_sha256: Some(binary_sha256.clone()),
            operating_system: Some("linux".into()),
        };
        let evidence = validate_worker_plan_metadata(&plan, &binary_sha256).unwrap();
        assert_eq!(evidence.capture_commit, "2".repeat(40));
        assert!(validate_worker_plan_metadata(&plan, &"6".repeat(64)).is_err());

        let current_uid = rustix::process::geteuid().as_raw();
        assert!(unix_ancestor_permissions_admitted(0, 0o1777, current_uid));
        assert!(!unix_ancestor_permissions_admitted(0, 0o0777, current_uid));
        assert!(!unix_ancestor_permissions_admitted(
            current_uid,
            0o1777,
            current_uid,
        ));

        let tools = secure_input_root();
        let worker = tools.path().join("alfars-worker");
        fs::copy(fs::canonicalize("/usr/bin/false").unwrap(), &worker).unwrap();
        fs::set_permissions(&worker, fs::Permissions::from_mode(0o700)).unwrap();
        let config = tools.path().join("worker.toml");
        private_file(&config, b"nonzero-child-test");
        let original = stable_absolute_evidence(&config, 1_048_576, false).unwrap();
        let mut mutated = fs::OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(&config)
            .unwrap();
        mutated.write_all(b"mutated-child-test").unwrap();
        mutated.sync_all().unwrap();
        drop(mutated);
        assert!(
            require_stable_input(&config, &original, 1_048_576, false, "worker config")
                .unwrap_err()
                .contains("changed")
        );
        let replacement_preimage = fs::read(&config).unwrap();
        let replacement_evidence = stable_absolute_evidence(&config, 1_048_576, false).unwrap();
        fs::rename(&config, tools.path().join("worker.toml.retained")).unwrap();
        private_file(&config, &replacement_preimage);
        assert!(
            require_stable_input(
                &config,
                &replacement_evidence,
                1_048_576,
                false,
                "worker config",
            )
            .unwrap_err()
            .contains("changed")
        );
        let control = private_root();
        let exit = private_root();
        let error = run_worker(&worker, &config, control.path(), exit.path()).unwrap_err();
        assert!(error.contains("exact code 0"));
        assert!(fs::read_dir(exit.path()).unwrap().next().is_none());
    }
}
