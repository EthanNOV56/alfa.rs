//! Dormant worker-side control seam for the authentic distributed Golden-4 run.
//!
//! The seam is part of the normal worker executable so the already registered
//! process performs both timed halves. It is inactive unless the exact control
//! root environment variable is present.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use rand::{RngCore, rngs::OsRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use alfars_lab::LabError;

use super::research::execute_cached_research_task;
use super::{
    DistributedResearchErrorCode, ResearchTaskKind, ResearchTaskLease, ResearchWorkerArchitecture,
    ResearchWorkerCapability, ResearchWorkerCompute, ResearchWorkerDeclaration,
    ResearchWorkerOperatingSystem, ResearchWorkerSession, ResearchWorkerState,
};
use alfars_persistence::legacy::research_transfer::{
    ResearchTransferBlobDescriptor, ResearchTransferMediaType, ResearchTransferStore,
};

const FORMAT_VERSION: u16 = 1;
const TRIAL_COUNT: usize = 7;
const GOLDEN4_WORKLOAD_COUNT: usize = 32;
const MAX_CONTROL_BYTES: u64 = 67_108_864;
#[cfg(windows)]
const MAX_PROBE_BYTES: u64 = 1_048_576;
const CONTROL_ROOT_ENV: &str = "ALFARS_GOLDEN4_CONTROL_ROOT";

fn deserialize_bounded_vec<'de, D, T, const MAX: usize>(deserializer: D) -> Result<Vec<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    struct BoundedVecVisitor<T, const MAX: usize>(std::marker::PhantomData<T>);

    impl<'de, T, const MAX: usize> serde::de::Visitor<'de> for BoundedVecVisitor<T, MAX>
    where
        T: Deserialize<'de>,
    {
        type Value = Vec<T>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(formatter, "an array with at most {MAX} members")
        }

        fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            let hinted = sequence.size_hint().unwrap_or(0);
            if hinted > MAX {
                return Err(serde::de::Error::custom("array size hint exceeds its cap"));
            }
            let mut values = Vec::new();
            values
                .try_reserve_exact(hinted)
                .map_err(|_| serde::de::Error::custom("bounded array reservation failed"))?;
            while let Some(value) = sequence.next_element()? {
                if values.len() == MAX {
                    return Err(serde::de::Error::custom("array exceeds its bounded cap"));
                }
                values
                    .try_reserve(1)
                    .map_err(|_| serde::de::Error::custom("bounded array growth failed"))?;
                values.push(value);
            }
            Ok(values)
        }
    }

    deserializer.deserialize_seq(BoundedVecVisitor::<T, MAX>(std::marker::PhantomData))
}

fn deserialize_vec_1<'de, D, T>(deserializer: D) -> Result<Vec<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    deserialize_bounded_vec::<D, T, 1>(deserializer)
}

fn deserialize_vec_2<'de, D, T>(deserializer: D) -> Result<Vec<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    deserialize_bounded_vec::<D, T, 2>(deserializer)
}

fn deserialize_vec_8<'de, D, T>(deserializer: D) -> Result<Vec<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    deserialize_bounded_vec::<D, T, 8>(deserializer)
}

fn deserialize_vec_31<'de, D, T>(deserializer: D) -> Result<Vec<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    deserialize_bounded_vec::<D, T, 31>(deserializer)
}

fn deserialize_vec_4096<'de, D, T>(deserializer: D) -> Result<Vec<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    deserialize_bounded_vec::<D, T, 4096>(deserializer)
}

fn deserialize_payload_bytes<'de, D>(deserializer: D) -> Result<Vec<u8>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserialize_bounded_vec::<D, u8, { MAX_CONTROL_BYTES as usize }>(deserializer)
}

fn deserialize_optional_cpu_vec<'de, D>(deserializer: D) -> Result<Option<Vec<u16>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct OptionalCpuVisitor;

    impl<'de> serde::de::Visitor<'de> for OptionalCpuVisitor {
        type Value = Option<Vec<u16>>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("null or an array of at most 4096 CPU indices")
        }

        fn visit_none<E>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_unit<E>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
        where
            D: serde::Deserializer<'de>,
        {
            deserialize_vec_4096(deserializer).map(Some)
        }
    }

    deserializer.deserialize_option(OptionalCpuVisitor)
}

fn protocol_error(detail: impl Into<String>) -> LabError {
    LabError::DistributedResearch {
        code: DistributedResearchErrorCode::Integrity,
        detail: detail.into(),
    }
}

fn invalid_control(detail: impl Into<String>) -> LabError {
    LabError::DistributedResearch {
        code: DistributedResearchErrorCode::InvalidRequest,
        detail: detail.into(),
    }
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn valid_git_hash(value: &str) -> bool {
    value.len() == 40
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn canonical_sha256<T: Serialize>(value: &T) -> Result<String, LabError> {
    let bytes = serde_json::to_vec(value)
        .map_err(|error| protocol_error(format!("Golden-4 hash encoding failed: {error}")))?;
    Ok(format!("{:x}", Sha256::digest(bytes)))
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Golden4HostAttestation {
    pub format_version: u16,
    pub host_name: String,
    pub operating_system: String,
    pub os_release: String,
    pub kernel_release: String,
    pub cpu_model: String,
    pub physical_core_count: u32,
    pub logical_processor_count: u32,
    #[serde(deserialize_with = "deserialize_vec_4096")]
    pub process_logical_cpu_affinity: Vec<u16>,
    #[serde(deserialize_with = "deserialize_optional_cpu_vec")]
    pub process_physical_core_logical_cpus: Option<Vec<u16>>,
    pub memory_bytes: u64,
    pub scaling_governor: Option<String>,
    pub energy_performance_preference: Option<String>,
    pub platform_profile: Option<String>,
    pub windows_power_scheme_guid: Option<String>,
    #[serde(deserialize_with = "deserialize_vec_2")]
    pub probe_executable_sha256: Vec<String>,
}

fn nonempty(value: String, label: &str) -> Result<String, LabError> {
    let value = value.trim().to_string();
    if value.is_empty() || value.len() > 16_384 || value.chars().any(char::is_control) {
        return Err(protocol_error(format!(
            "Golden-4 {label} is empty, oversized, or contains control characters"
        )));
    }
    Ok(value)
}

#[cfg(target_os = "linux")]
fn parse_cpu_list(value: &str) -> Result<Vec<u16>, LabError> {
    let mut cpus = Vec::new();
    for item in value.trim().split(',') {
        let item = item.trim();
        if item.is_empty() {
            return Err(protocol_error("Golden-4 CPU list contains an empty item"));
        }
        if let Some((start, end)) = item.split_once('-') {
            let start = start
                .parse::<u16>()
                .map_err(|_| protocol_error("Golden-4 CPU range start is invalid"))?;
            let end = end
                .parse::<u16>()
                .map_err(|_| protocol_error("Golden-4 CPU range end is invalid"))?;
            if start > end {
                return Err(protocol_error("Golden-4 CPU range is descending"));
            }
            cpus.extend(start..=end);
        } else {
            cpus.push(
                item.parse::<u16>()
                    .map_err(|_| protocol_error("Golden-4 CPU id is invalid"))?,
            );
        }
    }
    cpus.sort_unstable();
    cpus.dedup();
    if cpus.is_empty() {
        return Err(protocol_error("Golden-4 CPU list is empty"));
    }
    Ok(cpus)
}

#[cfg(target_os = "linux")]
fn linux_status_affinity(status: &str) -> Result<Vec<u16>, LabError> {
    let value = status
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))
        .ok_or_else(|| protocol_error("Linux process status lacks Cpus_allowed_list"))?;
    parse_cpu_list(value)
}

#[cfg(target_os = "linux")]
fn linux_process_affinity() -> Result<Vec<u16>, LabError> {
    let status = fs::read_to_string("/proc/self/status")
        .map_err(|error| protocol_error(format!("Linux process status read failed: {error}")))?;
    let affinity = linux_status_affinity(&status)?;
    let mut tasks = fs::read_dir("/proc/self/task")
        .map_err(|error| protocol_error(format!("Linux thread roster read failed: {error}")))?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| protocol_error(format!("Linux thread entry read failed: {error}")))?;
    tasks.sort_unstable();
    if tasks.is_empty() {
        return Err(protocol_error("Linux thread roster is empty"));
    }
    for task in tasks {
        let path = task.join("status");
        let status = match fs::read_to_string(&path) {
            Ok(status) => status,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => {
                return Err(protocol_error(format!(
                    "Linux thread status read failed at {}: {error}",
                    path.display()
                )));
            }
        };
        if linux_status_affinity(&status)? != affinity {
            return Err(protocol_error(
                "Golden-4 Linux process threads do not share one affinity",
            ));
        }
    }
    Ok(affinity)
}

#[cfg(target_os = "linux")]
fn linux_uniform_cpu_value(
    affinity: &[u16],
    leaf: &str,
    required: bool,
) -> Result<Option<String>, LabError> {
    let mut value = None;
    let mut missing = 0_usize;
    for cpu in affinity {
        let path = PathBuf::from(format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/{leaf}"));
        match fs::read_to_string(&path) {
            Ok(observed) => {
                let observed = nonempty(observed, leaf)?;
                if value.as_ref().is_some_and(|expected| expected != &observed) {
                    return Err(protocol_error(format!(
                        "Golden-4 Linux affinity has mixed {leaf} values"
                    )));
                }
                value = Some(observed);
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => missing += 1,
            Err(error) => {
                return Err(protocol_error(format!(
                    "Linux power fact read failed at {}: {error}",
                    path.display()
                )));
            }
        }
    }
    if (required && missing != 0) || (missing != 0 && missing != affinity.len()) {
        return Err(protocol_error(format!(
            "Golden-4 Linux {leaf} is not available uniformly"
        )));
    }
    Ok(value)
}

#[cfg(target_os = "linux")]
fn linux_optional_value(path: &Path, label: &str) -> Result<Option<String>, LabError> {
    match fs::read_to_string(path) {
        Ok(value) => Ok(Some(nonempty(value, label)?)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(protocol_error(format!(
            "Linux {label} read failed at {}: {error}",
            path.display()
        ))),
    }
}

#[cfg(target_os = "linux")]
fn linux_os_release() -> Result<String, LabError> {
    let text = fs::read_to_string("/etc/os-release")
        .map_err(|error| protocol_error(format!("Linux os-release read failed: {error}")))?;
    let mut values = BTreeMap::new();
    for line in text.lines() {
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((key, raw)) = line.split_once('=') else {
            return Err(protocol_error("Linux os-release contains a malformed row"));
        };
        let value = raw
            .strip_prefix('"')
            .and_then(|value| value.strip_suffix('"'))
            .unwrap_or(raw)
            .replace("\\\"", "\"")
            .replace("\\\\", "\\");
        values.insert(key.to_string(), value);
    }
    let pretty = values
        .get("PRETTY_NAME")
        .or_else(|| values.get("NAME"))
        .cloned()
        .ok_or_else(|| protocol_error("Linux os-release lacks PRETTY_NAME/NAME"))?;
    let version = values
        .get("VERSION_ID")
        .cloned()
        .ok_or_else(|| protocol_error("Linux os-release lacks VERSION_ID"))?;
    nonempty(format!("{pretty} ({version})"), "OS release")
}

#[cfg(target_os = "linux")]
fn linux_cpu_model() -> Result<String, LabError> {
    let text = fs::read_to_string("/proc/cpuinfo")
        .map_err(|error| protocol_error(format!("Linux cpuinfo read failed: {error}")))?;
    let models = text
        .lines()
        .filter_map(|line| line.split_once(':'))
        .filter(|(key, _)| key.trim() == "model name")
        .map(|(_, value)| value.trim().to_string())
        .collect::<BTreeSet<_>>();
    if models.len() != 1 {
        return Err(protocol_error(
            "Golden-4 Linux CPU model is missing or heterogeneous",
        ));
    }
    let model = models
        .into_iter()
        .next()
        .ok_or_else(|| protocol_error("Golden-4 Linux CPU model is missing"))?;
    nonempty(model, "CPU model")
}

#[cfg(target_os = "linux")]
fn linux_topology(online: &[u16], affinity: &[u16]) -> Result<(u32, Vec<u16>), LabError> {
    let mut physical = BTreeSet::new();
    for cpu in online {
        let topology = PathBuf::from(format!("/sys/devices/system/cpu/cpu{cpu}/topology"));
        let package =
            fs::read_to_string(topology.join("physical_package_id")).map_err(|error| {
                protocol_error(format!("Linux physical package id read failed: {error}"))
            })?;
        let core = fs::read_to_string(topology.join("core_id"))
            .map_err(|error| protocol_error(format!("Linux core id read failed: {error}")))?;
        physical.insert((package.trim().to_string(), core.trim().to_string()));
    }
    let mut siblings = BTreeSet::new();
    for cpu in affinity {
        let path = PathBuf::from(format!(
            "/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
        ));
        let value = fs::read_to_string(&path).map_err(|error| {
            protocol_error(format!("Linux thread siblings read failed: {error}"))
        })?;
        siblings.extend(parse_cpu_list(&value)?);
    }
    let physical_core_count = u32::try_from(physical.len())
        .map_err(|_| protocol_error("Linux physical core count exceeds u32"))?;
    if physical_core_count == 0 || !affinity.iter().all(|cpu| siblings.contains(cpu)) {
        return Err(protocol_error("Linux CPU topology is incomplete"));
    }
    Ok((physical_core_count, siblings.into_iter().collect()))
}

#[cfg(target_os = "linux")]
fn linux_memory_bytes() -> Result<u64, LabError> {
    let text = fs::read_to_string("/proc/meminfo")
        .map_err(|error| protocol_error(format!("Linux meminfo read failed: {error}")))?;
    let line = text
        .lines()
        .find(|line| line.starts_with("MemTotal:"))
        .ok_or_else(|| protocol_error("Linux meminfo lacks MemTotal"))?;
    let mut fields = line.split_ascii_whitespace();
    if fields.next() != Some("MemTotal:") {
        return Err(protocol_error("Linux MemTotal label is malformed"));
    }
    let kib = fields
        .next()
        .ok_or_else(|| protocol_error("Linux MemTotal value is absent"))?
        .parse::<u64>()
        .map_err(|_| protocol_error("Linux MemTotal value is invalid"))?;
    if fields.next() != Some("kB") || fields.next().is_some() {
        return Err(protocol_error("Linux MemTotal unit is not exact kB"));
    }
    kib.checked_mul(1024)
        .filter(|bytes| *bytes > 0)
        .ok_or_else(|| protocol_error("Linux physical memory overflows or is zero"))
}

#[cfg(target_os = "linux")]
pub fn probe_host_attestation() -> Result<Golden4HostAttestation, LabError> {
    let affinity = linux_process_affinity()?;
    let online = parse_cpu_list(
        &fs::read_to_string("/sys/devices/system/cpu/online")
            .map_err(|error| protocol_error(format!("Linux online CPU read failed: {error}")))?,
    )?;
    if !affinity.iter().all(|cpu| online.contains(cpu)) {
        return Err(protocol_error(
            "Linux process affinity includes an offline processor",
        ));
    }
    let (physical_core_count, siblings) = linux_topology(&online, &affinity)?;
    let logical_processor_count = u32::try_from(online.len())
        .map_err(|_| protocol_error("Linux logical CPU count exceeds u32"))?;
    let governor = linux_uniform_cpu_value(&affinity, "scaling_governor", true)?;
    Ok(Golden4HostAttestation {
        format_version: FORMAT_VERSION,
        host_name: nonempty(
            fs::read_to_string("/proc/sys/kernel/hostname")
                .map_err(|error| protocol_error(format!("Linux hostname read failed: {error}")))?,
            "hostname",
        )?,
        operating_system: "linux".into(),
        os_release: linux_os_release()?,
        kernel_release: nonempty(
            fs::read_to_string("/proc/sys/kernel/osrelease").map_err(|error| {
                protocol_error(format!("Linux kernel release read failed: {error}"))
            })?,
            "kernel release",
        )?,
        cpu_model: linux_cpu_model()?,
        physical_core_count,
        logical_processor_count,
        process_logical_cpu_affinity: affinity.clone(),
        process_physical_core_logical_cpus: Some(siblings),
        memory_bytes: linux_memory_bytes()?,
        scaling_governor: governor,
        energy_performance_preference: linux_uniform_cpu_value(
            &affinity,
            "energy_performance_preference",
            false,
        )?,
        platform_profile: linux_optional_value(
            Path::new("/sys/firmware/acpi/platform_profile"),
            "platform profile",
        )?,
        windows_power_scheme_guid: None,
        probe_executable_sha256: Vec::new(),
    })
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4OfflineLeasePlan {
    benchmark_ordinal: u32,
    lease: ResearchTaskLease,
    #[serde(deserialize_with = "deserialize_payload_bytes")]
    payload_bytes: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4NodeBatchPlan {
    ordinal: u32,
    #[serde(deserialize_with = "deserialize_vec_31")]
    leases: Vec<Golden4OfflineLeasePlan>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4NodePlan {
    format_version: u16,
    capture_commit: String,
    run_challenge: String,
    worker_id: String,
    session_id: String,
    coordinator_generation: u64,
    node_name: String,
    build: super::ResearchWorkerBuild,
    platform: super::ResearchWorkerPlatform,
    concurrency: usize,
    parity_lease: ResearchTaskLease,
    #[serde(deserialize_with = "deserialize_payload_bytes")]
    parity_payload_bytes: Vec<u8>,
    #[serde(deserialize_with = "deserialize_vec_8")]
    batches: Vec<Golden4NodeBatchPlan>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4NodeBinding {
    worker_id: String,
    session_id: String,
    coordinator_generation: u64,
    plan_sha256: String,
    binary_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4BatchRequest {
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
    #[serde(deserialize_with = "deserialize_vec_2")]
    node_bindings: Vec<Golden4NodeBinding>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4NodeReady {
    format_version: u16,
    capture_commit: String,
    run_challenge: String,
    worker_id: String,
    session_id: String,
    plan_sha256: String,
    binary_sha256: String,
    ordinal: u32,
    execution_order: String,
    request_sha256: String,
    verified_cache_descriptors: usize,
    host_attestation: Golden4HostAttestation,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4ReadyDigest {
    worker_id: String,
    ready_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4BatchPreflight {
    format_version: u16,
    capture_commit: String,
    run_challenge: String,
    ordinal: u32,
    execution_order: String,
    first_phase: String,
    request_sha256: String,
    #[serde(deserialize_with = "deserialize_vec_2")]
    ready_roster: Vec<Golden4ReadyDigest>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4PreflightReady {
    format_version: u16,
    capture_commit: String,
    run_challenge: String,
    worker_id: String,
    session_id: String,
    plan_sha256: String,
    ordinal: u32,
    request_sha256: String,
    preflight_sha256: String,
    host_attestation: Golden4HostAttestation,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4DistributedRelease {
    format_version: u16,
    capture_commit: String,
    run_challenge: String,
    worker_id: String,
    session_id: String,
    plan_sha256: String,
    ordinal: u32,
    phase: String,
    request_sha256: String,
    preflight_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4DistributedReady {
    format_version: u16,
    capture_commit: String,
    run_challenge: String,
    worker_id: String,
    session_id: String,
    plan_sha256: String,
    ordinal: u32,
    phase: String,
    request_sha256: String,
    preflight_sha256: String,
    distributed_release_sha256: String,
    host_attestation: Golden4HostAttestation,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4NodeRelease {
    format_version: u16,
    capture_commit: String,
    run_challenge: String,
    worker_id: String,
    session_id: String,
    plan_sha256: String,
    ordinal: u32,
    execution_order: String,
    phase: String,
    preflight_sha256: String,
    frozen_timeout_micros: Option<u64>,
    distributed_receipt_roster_sha256: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4OfflineResult {
    ordinal: u32,
    semantic_owner_id: String,
    semantic_owner_sha256: String,
    result_payload: ResearchTransferBlobDescriptor,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4OfflineBatchEvidence {
    ordinal: u32,
    duration_micros: u64,
    #[serde(deserialize_with = "deserialize_vec_31")]
    results: Vec<Golden4OfflineResult>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4OfflineNodeResult {
    format_version: u16,
    capture_commit: String,
    run_challenge: String,
    worker_id: String,
    session_id: String,
    plan_sha256: String,
    ordinal: u32,
    request_sha256: String,
    preflight_sha256: String,
    release_sha256: String,
    duration_micros: u64,
    #[serde(deserialize_with = "deserialize_vec_31")]
    results: Vec<Golden4OfflineResult>,
    parity_owner_id: Option<String>,
    parity_owner_sha256: Option<String>,
    attestation_before_offline: Golden4HostAttestation,
    attestation_after_offline: Golden4HostAttestation,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4BatchFinalize {
    format_version: u16,
    capture_commit: String,
    run_challenge: String,
    worker_id: String,
    session_id: String,
    plan_sha256: String,
    ordinal: u32,
    request_sha256: String,
    preflight_sha256: String,
    release_sha256: String,
    offline_result_sha256: String,
    distributed_receipt_roster_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4NodeEvidence {
    worker_id: String,
    node_name: String,
    operating_system: String,
    architecture: String,
    pointer_width: u8,
    compute: String,
    code_git_hash: String,
    cargo_lock_sha256: String,
    rustc_semver: String,
    feature_fingerprint: String,
    binary_sha256: String,
    concurrency: usize,
    host: Golden4HostAttestation,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4NodeCapture {
    format_version: u16,
    capture_commit: String,
    ready_sha256: String,
    release_sha256: String,
    ready: Golden4NodeReady,
    preflight_ready_sha256: String,
    preflight_ready: Golden4PreflightReady,
    distributed_release_sha256: Option<String>,
    distributed_release: Option<Golden4DistributedRelease>,
    distributed_ready_sha256: Option<String>,
    distributed_ready: Option<Golden4DistributedReady>,
    release: Golden4NodeRelease,
    offline_result_sha256: String,
    offline_result: Golden4OfflineNodeResult,
    finalize_sha256: String,
    finalize: Golden4BatchFinalize,
    final_attestation: Golden4HostAttestation,
    node: Golden4NodeEvidence,
    parity_owner_id: Option<String>,
    parity_owner_sha256: Option<String>,
    #[serde(deserialize_with = "deserialize_vec_1")]
    batches: Vec<Golden4OfflineBatchEvidence>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Golden4ProcessExitEvidence {
    format_version: u16,
    capture_commit: String,
    worker_id: String,
    session_id: String,
    process_exit_code: i32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Golden4ArtifactMetadata {
    pub capture_commit: String,
    pub run_challenge: Option<String>,
    pub ordinal: Option<u32>,
    pub worker_id: Option<String>,
    pub session_id: Option<String>,
    pub binary_sha256: Option<String>,
    pub operating_system: Option<String>,
}

fn read_exact_open_file(mut file: fs::File, path: &Path) -> Result<Vec<u8>, LabError> {
    let before = file.metadata().map_err(|error| {
        protocol_error(format!(
            "Golden-4 control metadata failed at {}: {error}",
            path.display()
        ))
    })?;
    if !before.is_file() || before.len() == 0 || before.len() > MAX_CONTROL_BYTES {
        return Err(protocol_error(
            "Golden-4 control file is not a bounded regular file",
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if before.nlink() != 1 {
            return Err(protocol_error(
                "Golden-4 control file must have exactly one link",
            ));
        }
    }
    let length = usize::try_from(before.len())
        .map_err(|_| protocol_error("Golden-4 control length exceeds host width"))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(length)
        .map_err(|_| protocol_error("Golden-4 control allocation failed"))?;
    file.read_to_end(&mut bytes)
        .map_err(|error| protocol_error(format!("Golden-4 control read failed: {error}")))?;
    let middle = file
        .metadata()
        .map_err(|error| protocol_error(format!("Golden-4 control re-stat failed: {error}")))?;
    if before.len() != middle.len() || bytes.len() != length {
        return Err(protocol_error(
            "Golden-4 control file changed while it was read",
        ));
    }
    file.rewind()
        .map_err(|error| protocol_error(format!("Golden-4 control rewind failed: {error}")))?;
    let mut verified = Vec::new();
    verified
        .try_reserve_exact(length)
        .map_err(|_| protocol_error("Golden-4 control verification allocation failed"))?;
    file.read_to_end(&mut verified).map_err(|error| {
        protocol_error(format!(
            "Golden-4 control verification read failed: {error}"
        ))
    })?;
    let after = file.metadata().map_err(|error| {
        protocol_error(format!("Golden-4 control final re-stat failed: {error}"))
    })?;
    if middle.len() != after.len() || verified != bytes {
        return Err(protocol_error(
            "Golden-4 control file changed between verification reads",
        ));
    }
    Ok(bytes)
}

#[cfg(not(windows))]
fn read_exact_file(path: &Path) -> Result<Option<Vec<u8>>, LabError> {
    let path_before = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(protocol_error(format!(
                "Golden-4 control path metadata failed at {}: {error}",
                path.display()
            )));
        }
    };
    if !path_before.is_file() || path_before.file_type().is_symlink() {
        return Err(protocol_error(
            "Golden-4 control input must be a real regular file",
        ));
    }
    let file = match fs::File::open(path) {
        Ok(file) => file,
        Err(error) => {
            return Err(protocol_error(format!(
                "Golden-4 control file open failed at {}: {error}",
                path.display()
            )));
        }
    };
    let opened = file.metadata().map_err(|error| {
        protocol_error(format!(
            "Golden-4 opened control metadata failed at {}: {error}",
            path.display()
        ))
    })?;
    if opened.len() != path_before.len() {
        return Err(protocol_error(
            "Golden-4 control path changed size while it was opened",
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if (path_before.dev(), path_before.ino()) != (opened.dev(), opened.ino()) {
            return Err(protocol_error(
                "Golden-4 control path changed while it was opened",
            ));
        }
    }
    let bytes = read_exact_open_file(file, path)?;
    let path_after = fs::symlink_metadata(path).map_err(|error| {
        protocol_error(format!(
            "Golden-4 control path final metadata failed at {}: {error}",
            path.display()
        ))
    })?;
    if !path_after.is_file()
        || path_after.file_type().is_symlink()
        || path_after.len() != opened.len()
    {
        return Err(protocol_error(
            "Golden-4 control path changed after its verified read",
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if (path_after.dev(), path_after.ino()) != (opened.dev(), opened.ino()) {
            return Err(protocol_error(
                "Golden-4 control path identity changed after its verified read",
            ));
        }
    }
    Ok(Some(bytes))
}

struct BoundedJsonWriter {
    bytes: Vec<u8>,
    cap: usize,
}

impl Write for BoundedJsonWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let new_length = self
            .bytes
            .len()
            .checked_add(bytes.len())
            .ok_or_else(|| std::io::Error::other("canonical JSON length overflow"))?;
        if new_length > self.cap {
            return Err(std::io::Error::other(
                "canonical JSON exceeds its bounded cap",
            ));
        }
        self.bytes
            .try_reserve(bytes.len())
            .map_err(|_| std::io::Error::other("canonical JSON allocation failed"))?;
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn decode_canonical_json<T>(bytes: impl AsRef<[u8]>) -> Result<T, LabError>
where
    T: serde::de::DeserializeOwned + Serialize,
{
    let bytes = bytes.as_ref();
    let value: T = serde_json::from_slice(bytes)
        .map_err(|error| protocol_error(format!("Golden-4 control JSON failed: {error}")))?;
    let cap = usize::try_from(MAX_CONTROL_BYTES)
        .map_err(|_| protocol_error("Golden-4 control cap exceeds host width"))?;
    let mut canonical = BoundedJsonWriter {
        bytes: Vec::new(),
        cap,
    };
    canonical
        .bytes
        .try_reserve_exact(bytes.len())
        .map_err(|_| protocol_error("Golden-4 canonical JSON reservation failed"))?;
    serde_json::to_writer(&mut canonical, &value)
        .map_err(|error| protocol_error(format!("Golden-4 canonical JSON failed: {error}")))?;
    if canonical.bytes != bytes {
        return Err(protocol_error(
            "Golden-4 control JSON is not canonical compact JSON",
        ));
    }
    Ok(value)
}

fn bounded_json_preflight(bytes: &[u8]) -> Result<(), LabError> {
    const MAX_DEPTH: usize = 128;
    const MAX_ITEMS: usize = 33_554_432;
    const MAX_NON_PAYLOAD_ARRAY_ITEMS: usize = 4096;
    const MAX_STRING_BYTES: usize = 1_048_576;

    #[derive(Clone, Copy)]
    struct ArrayFrame {
        depth: usize,
        items: usize,
        saw_value: bool,
        cap: usize,
    }

    if bytes.is_empty() || bytes.len() as u64 > MAX_CONTROL_BYTES {
        return Err(protocol_error(
            "Golden-4 control JSON is empty or exceeds the byte cap",
        ));
    }
    let mut depth = 0_usize;
    let mut items = 1_usize;
    let mut in_string = false;
    let mut escaped = false;
    let mut string_bytes = 0_usize;
    let mut arrays = Vec::<ArrayFrame>::new();
    arrays
        .try_reserve_exact(MAX_DEPTH)
        .map_err(|_| protocol_error("Golden-4 JSON preflight stack allocation failed"))?;
    for (index, byte) in bytes.iter().enumerate() {
        if in_string {
            string_bytes = string_bytes
                .checked_add(1)
                .ok_or_else(|| protocol_error("Golden-4 JSON string length overflow"))?;
            if string_bytes > MAX_STRING_BYTES {
                return Err(protocol_error(
                    "Golden-4 JSON string exceeds its bounded cap",
                ));
            }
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
            b'"' => {
                in_string = true;
                string_bytes = 0;
                if let Some(frame) = arrays.last_mut()
                    && frame.depth == depth
                {
                    frame.saw_value = true;
                }
            }
            b'{' | b'[' => {
                if let Some(frame) = arrays.last_mut()
                    && frame.depth == depth
                {
                    frame.saw_value = true;
                }
                depth = depth
                    .checked_add(1)
                    .ok_or_else(|| protocol_error("Golden-4 JSON depth overflow"))?;
                if depth > MAX_DEPTH {
                    return Err(protocol_error("Golden-4 JSON exceeds the depth cap"));
                }
                items = items
                    .checked_add(1)
                    .ok_or_else(|| protocol_error("Golden-4 JSON item count overflow"))?;
                if *byte == b'[' {
                    let prefix = bytes[..index]
                        .iter()
                        .rposition(|value| !value.is_ascii_whitespace())
                        .map_or(&bytes[..0], |last| &bytes[..=last]);
                    let payload = prefix.ends_with(b"\"payload_bytes\":")
                        || prefix.ends_with(b"\"parity_payload_bytes\":");
                    arrays.push(ArrayFrame {
                        depth,
                        items: 0,
                        saw_value: false,
                        cap: if payload {
                            usize::try_from(MAX_CONTROL_BYTES).unwrap_or(usize::MAX)
                        } else {
                            MAX_NON_PAYLOAD_ARRAY_ITEMS
                        },
                    });
                }
            }
            b'}' => {
                depth = depth
                    .checked_sub(1)
                    .ok_or_else(|| protocol_error("Golden-4 JSON closes above its root"))?;
            }
            b']' => {
                let frame = arrays
                    .pop()
                    .ok_or_else(|| protocol_error("Golden-4 JSON array stack underflow"))?;
                if frame.depth != depth {
                    return Err(protocol_error("Golden-4 JSON array nesting is malformed"));
                }
                let count = frame.items + usize::from(frame.saw_value);
                if count > frame.cap {
                    return Err(protocol_error(
                        "Golden-4 JSON array exceeds its schema-local cap",
                    ));
                }
                depth = depth
                    .checked_sub(1)
                    .ok_or_else(|| protocol_error("Golden-4 JSON closes above its root"))?;
            }
            b',' => {
                items = items
                    .checked_add(1)
                    .ok_or_else(|| protocol_error("Golden-4 JSON item count overflow"))?;
                if let Some(frame) = arrays.last_mut()
                    && frame.depth == depth
                {
                    frame.items = frame
                        .items
                        .checked_add(1)
                        .ok_or_else(|| protocol_error("Golden-4 JSON array count overflow"))?;
                    if frame.items >= frame.cap {
                        return Err(protocol_error(
                            "Golden-4 JSON array exceeds its schema-local cap",
                        ));
                    }
                }
            }
            value if !value.is_ascii_whitespace() => {
                if let Some(frame) = arrays.last_mut()
                    && frame.depth == depth
                {
                    frame.saw_value = true;
                }
            }
            _ => {}
        }
        if items > MAX_ITEMS {
            return Err(protocol_error("Golden-4 JSON exceeds the item cap"));
        }
    }
    if in_string || escaped || depth != 0 || !arrays.is_empty() {
        return Err(protocol_error(
            "Golden-4 JSON preflight found an unterminated structure",
        ));
    }
    Ok(())
}

fn decode_bounded_artifact<T>(bytes: &[u8]) -> Result<T, LabError>
where
    T: serde::de::DeserializeOwned + Serialize,
{
    bounded_json_preflight(bytes)?;
    decode_canonical_json(bytes)
}

fn artifact_metadata(
    format_version: u16,
    capture_commit: String,
    run_challenge: Option<String>,
    ordinal: Option<u32>,
    worker_id: Option<String>,
    session_id: Option<String>,
) -> Result<Golden4ArtifactMetadata, LabError> {
    if format_version != FORMAT_VERSION
        || !valid_git_hash(&capture_commit)
        || run_challenge
            .as_deref()
            .is_some_and(|value| !valid_sha256(value))
        || ordinal.is_some_and(|value| value > TRIAL_COUNT as u32)
        || worker_id
            .as_deref()
            .is_some_and(|value| !valid_sha256(value))
        || session_id
            .as_deref()
            .is_some_and(|value| !valid_sha256(value))
    {
        return Err(protocol_error(
            "Golden-4 artifact metadata is malformed or outside the frozen run",
        ));
    }
    Ok(Golden4ArtifactMetadata {
        capture_commit,
        run_challenge,
        ordinal,
        worker_id,
        session_id,
        binary_sha256: None,
        operating_system: None,
    })
}

fn validate_node_artifact_identity(
    format_version: u16,
    capture_commit: &str,
    run_challenge: &str,
    worker_id: &str,
    session_id: &str,
    plan_sha256: &str,
    ordinal: u32,
) -> Result<(), LabError> {
    if format_version != FORMAT_VERSION
        || !valid_git_hash(capture_commit)
        || !valid_sha256(run_challenge)
        || !valid_sha256(worker_id)
        || !valid_sha256(session_id)
        || !valid_sha256(plan_sha256)
        || ordinal > TRIAL_COUNT as u32
    {
        return Err(protocol_error(
            "Golden-4 node artifact identity is structurally invalid",
        ));
    }
    Ok(())
}

fn valid_attestation_text(value: &str) -> bool {
    !value.trim().is_empty() && value.len() <= 16_384 && !value.chars().any(char::is_control)
}

fn valid_guid(value: &str) -> bool {
    value.len() == 36
        && value.bytes().enumerate().all(|(index, byte)| {
            if matches!(index, 8 | 13 | 18 | 23) {
                byte == b'-'
            } else {
                byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)
            }
        })
}

fn validate_host_attestation_shape(value: &Golden4HostAttestation) -> Result<(), LabError> {
    let affinity_sorted = value
        .process_logical_cpu_affinity
        .windows(2)
        .all(|pair| pair[0] < pair[1]);
    let physical_sorted = value
        .process_physical_core_logical_cpus
        .as_ref()
        .is_none_or(|cpus| !cpus.is_empty() && cpus.windows(2).all(|pair| pair[0] < pair[1]));
    let affinity_within_topology = value
        .process_logical_cpu_affinity
        .iter()
        .all(|cpu| u32::from(*cpu) < value.logical_processor_count);
    let optional_text_valid = [
        value.scaling_governor.as_deref(),
        value.energy_performance_preference.as_deref(),
        value.platform_profile.as_deref(),
        value.windows_power_scheme_guid.as_deref(),
    ]
    .into_iter()
    .flatten()
    .all(valid_attestation_text);
    if value.format_version != FORMAT_VERSION
        || ![
            value.host_name.as_str(),
            value.os_release.as_str(),
            value.kernel_release.as_str(),
            value.cpu_model.as_str(),
        ]
        .into_iter()
        .all(valid_attestation_text)
        || !matches!(value.operating_system.as_str(), "linux" | "windows")
        || value.physical_core_count == 0
        || value.logical_processor_count == 0
        || value.physical_core_count > value.logical_processor_count
        || value.process_logical_cpu_affinity.is_empty()
        || !affinity_sorted
        || !affinity_within_topology
        || !physical_sorted
        || value.memory_bytes == 0
        || !optional_text_valid
        || value
            .probe_executable_sha256
            .iter()
            .any(|digest| !valid_sha256(digest))
        || match value.operating_system.as_str() {
            "linux" => {
                value.windows_power_scheme_guid.is_some()
                    || !value.probe_executable_sha256.is_empty()
                    || value
                        .scaling_governor
                        .as_deref()
                        .is_none_or(|entry| !valid_attestation_text(entry))
                    || value
                        .process_physical_core_logical_cpus
                        .as_ref()
                        .is_none_or(|siblings| {
                            value
                                .process_logical_cpu_affinity
                                .iter()
                                .any(|cpu| !siblings.contains(cpu))
                        })
            }
            "windows" => {
                value.process_physical_core_logical_cpus.is_some()
                    || value.scaling_governor.is_some()
                    || value.energy_performance_preference.is_some()
                    || value.platform_profile.is_some()
                    || value
                        .windows_power_scheme_guid
                        .as_deref()
                        .is_none_or(|guid| !valid_guid(guid))
                    || value.probe_executable_sha256.len() != 2
                    || !value
                        .probe_executable_sha256
                        .windows(2)
                        .all(|pair| pair[0] < pair[1])
            }
            _ => true,
        }
    {
        return Err(protocol_error(
            "Golden-4 host attestation violates its context-free protocol shape",
        ));
    }
    Ok(())
}

fn validate_request_shape(value: &Golden4BatchRequest) -> Result<(), LabError> {
    if value.format_version != FORMAT_VERSION
        || !valid_git_hash(&value.capture_commit)
        || !valid_sha256(&value.run_challenge)
        || value.ordinal > TRIAL_COUNT as u32
        || value.execution_order != expected_order(value.ordinal)
        || !valid_sha256(&value.pre_lease_graph_fingerprint)
        || !valid_sha256(&value.operational_graph_fingerprint)
        || !valid_sha256(&value.cold_receipt_roster_sha256)
        || value
            .predecessor_request_sha256
            .as_deref()
            .is_some_and(|digest| !valid_sha256(digest))
        || (value.ordinal == 0) != value.predecessor_request_sha256.is_none()
        || !duration_within_frozen_timeout(0, value.frozen_timeout_micros, value.ordinal)
        || value.node_bindings.len() != 2
        || !value
            .node_bindings
            .windows(2)
            .all(|pair| pair[0].worker_id < pair[1].worker_id)
        || value.node_bindings.iter().any(|binding| {
            !valid_sha256(&binding.worker_id)
                || !valid_sha256(&binding.session_id)
                || binding.coordinator_generation == 0
                || !valid_sha256(&binding.plan_sha256)
                || !valid_sha256(&binding.binary_sha256)
        })
    {
        return Err(protocol_error(
            "Golden-4 batch request violates its context-free protocol shape",
        ));
    }
    Ok(())
}

fn validate_ready_shape(value: &Golden4NodeReady) -> Result<(), LabError> {
    validate_node_artifact_identity(
        value.format_version,
        &value.capture_commit,
        &value.run_challenge,
        &value.worker_id,
        &value.session_id,
        &value.plan_sha256,
        value.ordinal,
    )?;
    validate_host_attestation_shape(&value.host_attestation)?;
    if !valid_sha256(&value.binary_sha256)
        || value.execution_order != expected_order(value.ordinal)
        || !valid_sha256(&value.request_sha256)
        || value.verified_cache_descriptors == 0
    {
        return Err(protocol_error(
            "Golden-4 Ready violates its context-free protocol shape",
        ));
    }
    Ok(())
}

fn validate_preflight_shape(value: &Golden4BatchPreflight) -> Result<(), LabError> {
    let expected_first = if expected_order(value.ordinal) == "offline_then_distributed" {
        "offline"
    } else {
        "distributed"
    };
    if value.format_version != FORMAT_VERSION
        || !valid_git_hash(&value.capture_commit)
        || !valid_sha256(&value.run_challenge)
        || value.ordinal > TRIAL_COUNT as u32
        || value.execution_order != expected_order(value.ordinal)
        || value.first_phase != expected_first
        || !valid_sha256(&value.request_sha256)
        || value.ready_roster.len() != 2
        || !value
            .ready_roster
            .windows(2)
            .all(|pair| pair[0].worker_id < pair[1].worker_id)
        || value
            .ready_roster
            .iter()
            .any(|ready| !valid_sha256(&ready.worker_id) || !valid_sha256(&ready.ready_sha256))
    {
        return Err(protocol_error(
            "Golden-4 preflight violates its context-free protocol shape",
        ));
    }
    Ok(())
}

fn validate_preflight_ready_shape(value: &Golden4PreflightReady) -> Result<(), LabError> {
    validate_node_artifact_identity(
        value.format_version,
        &value.capture_commit,
        &value.run_challenge,
        &value.worker_id,
        &value.session_id,
        &value.plan_sha256,
        value.ordinal,
    )?;
    validate_host_attestation_shape(&value.host_attestation)?;
    if !valid_sha256(&value.request_sha256) || !valid_sha256(&value.preflight_sha256) {
        return Err(protocol_error(
            "Golden-4 preflight Ready violates its context-free protocol shape",
        ));
    }
    Ok(())
}

fn validate_distributed_release_shape(value: &Golden4DistributedRelease) -> Result<(), LabError> {
    validate_node_artifact_identity(
        value.format_version,
        &value.capture_commit,
        &value.run_challenge,
        &value.worker_id,
        &value.session_id,
        &value.plan_sha256,
        value.ordinal,
    )?;
    if !matches!(value.ordinal, 2 | 4 | 6)
        || value.phase != "distributed"
        || !valid_sha256(&value.request_sha256)
        || !valid_sha256(&value.preflight_sha256)
    {
        return Err(protocol_error(
            "Golden-4 distributed release violates its context-free protocol shape",
        ));
    }
    Ok(())
}

fn validate_distributed_ready_shape(value: &Golden4DistributedReady) -> Result<(), LabError> {
    validate_node_artifact_identity(
        value.format_version,
        &value.capture_commit,
        &value.run_challenge,
        &value.worker_id,
        &value.session_id,
        &value.plan_sha256,
        value.ordinal,
    )?;
    validate_host_attestation_shape(&value.host_attestation)?;
    if !matches!(value.ordinal, 2 | 4 | 6)
        || value.phase != "distributed"
        || !valid_sha256(&value.request_sha256)
        || !valid_sha256(&value.preflight_sha256)
        || !valid_sha256(&value.distributed_release_sha256)
    {
        return Err(protocol_error(
            "Golden-4 distributed Ready violates its context-free protocol shape",
        ));
    }
    Ok(())
}

fn validate_release_shape(value: &Golden4NodeRelease) -> Result<(), LabError> {
    validate_node_artifact_identity(
        value.format_version,
        &value.capture_commit,
        &value.run_challenge,
        &value.worker_id,
        &value.session_id,
        &value.plan_sha256,
        value.ordinal,
    )?;
    let distributed_first = expected_order(value.ordinal) == "distributed_then_offline";
    if value.execution_order != expected_order(value.ordinal)
        || value.phase != "offline"
        || !valid_sha256(&value.preflight_sha256)
        || !duration_within_frozen_timeout(0, value.frozen_timeout_micros, value.ordinal)
        || distributed_first
            != value
                .distributed_receipt_roster_sha256
                .as_deref()
                .is_some_and(valid_sha256)
    {
        return Err(protocol_error(
            "Golden-4 release violates its context-free protocol shape",
        ));
    }
    Ok(())
}

fn validate_offline_shape(value: &Golden4OfflineNodeResult) -> Result<(), LabError> {
    validate_node_artifact_identity(
        value.format_version,
        &value.capture_commit,
        &value.run_challenge,
        &value.worker_id,
        &value.session_id,
        &value.plan_sha256,
        value.ordinal,
    )?;
    validate_host_attestation_shape(&value.attestation_before_offline)?;
    validate_host_attestation_shape(&value.attestation_after_offline)?;
    let exact_roster = !value.results.is_empty()
        && value.results.len() < GOLDEN4_WORKLOAD_COUNT
        && value
            .results
            .iter()
            .all(|result| result.ordinal < GOLDEN4_WORKLOAD_COUNT as u32);
    let parity_pair_present =
        value.parity_owner_id.is_some() && value.parity_owner_sha256.is_some();
    let parity_linked = match (
        value.parity_owner_id.as_deref(),
        value.parity_owner_sha256.as_deref(),
    ) {
        (Some(owner_id), Some(owner_sha256)) => value.results.iter().any(|result| {
            result.semantic_owner_id == owner_id && result.semantic_owner_sha256 == owner_sha256
        }),
        (None, None) => true,
        _ => false,
    };
    if !valid_sha256(&value.request_sha256)
        || !valid_sha256(&value.preflight_sha256)
        || !valid_sha256(&value.release_sha256)
        || !exact_roster
        || !value
            .results
            .windows(2)
            .all(|pair| pair[0].ordinal < pair[1].ordinal)
        || parity_pair_present != (value.ordinal == 0)
        || !parity_linked
        || value.attestation_before_offline != value.attestation_after_offline
        || value
            .parity_owner_id
            .as_deref()
            .is_some_and(|digest| !valid_sha256(digest))
        || value
            .parity_owner_sha256
            .as_deref()
            .is_some_and(|digest| !valid_sha256(digest))
    {
        return Err(protocol_error(
            "Golden-4 offline result violates its context-free protocol shape",
        ));
    }
    for result in &value.results {
        validate_descriptor(
            &result.result_payload,
            ResearchTransferMediaType::MineDiscoveryResult,
        )?;
        if !valid_sha256(&result.semantic_owner_id)
            || !valid_sha256(&result.semantic_owner_sha256)
            || result.result_payload.sha256 != result.semantic_owner_sha256
        {
            return Err(protocol_error(
                "Golden-4 offline result contains an invalid semantic owner",
            ));
        }
    }
    Ok(())
}

fn validate_finalize_shape(value: &Golden4BatchFinalize) -> Result<(), LabError> {
    validate_node_artifact_identity(
        value.format_version,
        &value.capture_commit,
        &value.run_challenge,
        &value.worker_id,
        &value.session_id,
        &value.plan_sha256,
        value.ordinal,
    )?;
    if [
        &value.request_sha256,
        &value.preflight_sha256,
        &value.release_sha256,
        &value.offline_result_sha256,
        &value.distributed_receipt_roster_sha256,
    ]
    .into_iter()
    .any(|digest| !valid_sha256(digest))
    {
        return Err(protocol_error(
            "Golden-4 finalize violates its context-free protocol shape",
        ));
    }
    Ok(())
}

fn validate_capture_shape(value: &Golden4NodeCapture) -> Result<(), LabError> {
    validate_ready_shape(&value.ready)?;
    validate_preflight_ready_shape(&value.preflight_ready)?;
    validate_release_shape(&value.release)?;
    validate_offline_shape(&value.offline_result)?;
    validate_finalize_shape(&value.finalize)?;
    if let Some(release) = &value.distributed_release {
        validate_distributed_release_shape(release)?;
    }
    if let Some(ready) = &value.distributed_ready {
        validate_distributed_ready_shape(ready)?;
    }
    let ordinal = value.ready.ordinal;
    let worker_id = &value.ready.worker_id;
    let session_id = &value.ready.session_id;
    let run_challenge = &value.ready.run_challenge;
    let distributed = matches!(ordinal, 2 | 4 | 6);
    let distributed_release_sha256 = value
        .distributed_release
        .as_ref()
        .map(canonical_sha256)
        .transpose()?;
    let distributed_ready_sha256 = value
        .distributed_ready
        .as_ref()
        .map(canonical_sha256)
        .transpose()?;
    let distributed_linkage_invalid = match (
        value.distributed_release.as_ref(),
        value.distributed_ready.as_ref(),
    ) {
        (None, None) => false,
        (Some(release), Some(ready)) => {
            release.capture_commit != value.capture_commit
                || release.run_challenge != *run_challenge
                || release.worker_id != *worker_id
                || release.session_id != *session_id
                || release.plan_sha256 != value.ready.plan_sha256
                || release.ordinal != ordinal
                || release.request_sha256 != value.ready.request_sha256
                || release.preflight_sha256 != value.preflight_ready.preflight_sha256
                || ready.capture_commit != value.capture_commit
                || ready.run_challenge != *run_challenge
                || ready.worker_id != *worker_id
                || ready.session_id != *session_id
                || ready.plan_sha256 != value.ready.plan_sha256
                || ready.ordinal != ordinal
                || ready.request_sha256 != value.ready.request_sha256
                || ready.preflight_sha256 != value.preflight_ready.preflight_sha256
                || ready.distributed_release_sha256
                    != value.distributed_release_sha256.clone().unwrap_or_default()
        }
        _ => true,
    };
    let direct = [
        (
            &value.preflight_ready.capture_commit,
            &value.preflight_ready.run_challenge,
            &value.preflight_ready.worker_id,
            &value.preflight_ready.session_id,
            value.preflight_ready.ordinal,
        ),
        (
            &value.release.capture_commit,
            &value.release.run_challenge,
            &value.release.worker_id,
            &value.release.session_id,
            value.release.ordinal,
        ),
        (
            &value.offline_result.capture_commit,
            &value.offline_result.run_challenge,
            &value.offline_result.worker_id,
            &value.offline_result.session_id,
            value.offline_result.ordinal,
        ),
        (
            &value.finalize.capture_commit,
            &value.finalize.run_challenge,
            &value.finalize.worker_id,
            &value.finalize.session_id,
            value.finalize.ordinal,
        ),
    ];
    if value.format_version != FORMAT_VERSION
        || value.capture_commit != value.ready.capture_commit
        || direct
            .iter()
            .any(|(commit, challenge, worker, session, item_ordinal)| {
                *commit != &value.capture_commit
                    || *challenge != run_challenge
                    || *worker != worker_id
                    || *session != session_id
                    || *item_ordinal != ordinal
            })
        || value.ready_sha256 != canonical_sha256(&value.ready)?
        || value.preflight_ready_sha256 != canonical_sha256(&value.preflight_ready)?
        || value.release_sha256 != canonical_sha256(&value.release)?
        || value.offline_result_sha256 != canonical_sha256(&value.offline_result)?
        || value.finalize_sha256 != canonical_sha256(&value.finalize)?
        || distributed != value.distributed_release.is_some()
        || distributed != value.distributed_release_sha256.is_some()
        || distributed != value.distributed_ready.is_some()
        || distributed != value.distributed_ready_sha256.is_some()
        || value.distributed_release_sha256 != distributed_release_sha256
        || value.distributed_ready_sha256 != distributed_ready_sha256
        || distributed_linkage_invalid
        || value
            .distributed_ready
            .as_ref()
            .is_some_and(|ready| ready.host_attestation != value.final_attestation)
        || value.preflight_ready.plan_sha256 != value.ready.plan_sha256
        || value.release.plan_sha256 != value.ready.plan_sha256
        || value.offline_result.plan_sha256 != value.ready.plan_sha256
        || value.finalize.plan_sha256 != value.ready.plan_sha256
        || value.preflight_ready.request_sha256 != value.ready.request_sha256
        || value.offline_result.request_sha256 != value.ready.request_sha256
        || value.finalize.request_sha256 != value.ready.request_sha256
        || value.release.preflight_sha256 != value.preflight_ready.preflight_sha256
        || value.offline_result.preflight_sha256 != value.preflight_ready.preflight_sha256
        || value.finalize.preflight_sha256 != value.preflight_ready.preflight_sha256
        || value.offline_result.release_sha256 != value.release_sha256
        || value.finalize.release_sha256 != value.release_sha256
        || value.finalize.offline_result_sha256 != value.offline_result_sha256
        || !duration_within_frozen_timeout(
            value.offline_result.duration_micros,
            value.release.frozen_timeout_micros,
            ordinal,
        )
        || (expected_order(ordinal) == "distributed_then_offline"
            && value.release.distributed_receipt_roster_sha256.as_deref()
                != Some(value.finalize.distributed_receipt_roster_sha256.as_str()))
        || value.parity_owner_id != value.offline_result.parity_owner_id
        || value.parity_owner_sha256 != value.offline_result.parity_owner_sha256
        || value.batches.len() != 1
        || value.batches[0].ordinal != ordinal
        || value.batches[0].duration_micros != value.offline_result.duration_micros
        || value.batches[0].results != value.offline_result.results
        || value.final_attestation != value.ready.host_attestation
        || value.final_attestation != value.preflight_ready.host_attestation
        || value.final_attestation != value.offline_result.attestation_before_offline
        || value.final_attestation != value.offline_result.attestation_after_offline
        || value.node.worker_id != *worker_id
        || !valid_attestation_text(&value.node.node_name)
        || value.node.binary_sha256 != value.ready.binary_sha256
        || value.node.code_git_hash != value.capture_commit
        || !matches!(value.node.operating_system.as_str(), "linux" | "windows")
        || value.node.architecture != "x86_64"
        || value.node.pointer_width != 64
        || value.node.compute != "cpu"
        || !valid_sha256(&value.node.cargo_lock_sha256)
        || !valid_attestation_text(&value.node.rustc_semver)
        || !valid_sha256(&value.node.feature_fingerprint)
        || !valid_sha256(&value.node.binary_sha256)
        || value.node.concurrency == 0
        || value.node.operating_system != value.final_attestation.operating_system
        || value.node.host != value.final_attestation
    {
        return Err(protocol_error(
            "Golden-4 capture violates its context-free nested protocol shape",
        ));
    }
    Ok(())
}

pub fn validate_golden4_control_artifact(
    artifact_kind: &str,
    bytes: &[u8],
) -> Result<Golden4ArtifactMetadata, LabError> {
    let metadata = match artifact_kind {
        "plan" => {
            let value: Golden4NodePlan = decode_bounded_artifact(bytes)?;
            validate_plan_shape(&value)?;
            let mut metadata = artifact_metadata(
                value.format_version,
                value.capture_commit,
                Some(value.run_challenge),
                None,
                Some(value.worker_id),
                Some(value.session_id),
            )?;
            if !valid_sha256(&value.build.binary_sha256) {
                return Err(protocol_error(
                    "Golden-4 plan contains an invalid binary digest",
                ));
            }
            metadata.binary_sha256 = Some(value.build.binary_sha256);
            metadata.operating_system = Some(
                match value.platform.operating_system {
                    ResearchWorkerOperatingSystem::Linux => "linux",
                    ResearchWorkerOperatingSystem::Windows => "windows",
                }
                .into(),
            );
            metadata
        }
        "authority_request" => {
            let value: Golden4BatchRequest = decode_bounded_artifact(bytes)?;
            validate_request_shape(&value)?;
            artifact_metadata(
                value.format_version,
                value.capture_commit,
                Some(value.run_challenge),
                Some(value.ordinal),
                None,
                None,
            )?
        }
        "ready" => {
            let value: Golden4NodeReady = decode_bounded_artifact(bytes)?;
            validate_ready_shape(&value)?;
            let operating_system = value.host_attestation.operating_system.clone();
            let mut metadata = artifact_metadata(
                value.format_version,
                value.capture_commit,
                Some(value.run_challenge),
                Some(value.ordinal),
                Some(value.worker_id),
                Some(value.session_id),
            )?;
            metadata.binary_sha256 = Some(value.binary_sha256);
            metadata.operating_system = Some(operating_system);
            metadata
        }
        "authority_preflight" => {
            let value: Golden4BatchPreflight = decode_bounded_artifact(bytes)?;
            validate_preflight_shape(&value)?;
            artifact_metadata(
                value.format_version,
                value.capture_commit,
                Some(value.run_challenge),
                Some(value.ordinal),
                None,
                None,
            )?
        }
        "preflight_ready" => {
            let value: Golden4PreflightReady = decode_bounded_artifact(bytes)?;
            validate_preflight_ready_shape(&value)?;
            let operating_system = value.host_attestation.operating_system.clone();
            let mut metadata = artifact_metadata(
                value.format_version,
                value.capture_commit,
                Some(value.run_challenge),
                Some(value.ordinal),
                Some(value.worker_id),
                Some(value.session_id),
            )?;
            metadata.operating_system = Some(operating_system);
            metadata
        }
        "distributed_release" => {
            let value: Golden4DistributedRelease = decode_bounded_artifact(bytes)?;
            validate_distributed_release_shape(&value)?;
            artifact_metadata(
                value.format_version,
                value.capture_commit,
                Some(value.run_challenge),
                Some(value.ordinal),
                Some(value.worker_id),
                Some(value.session_id),
            )?
        }
        "distributed_ready" => {
            let value: Golden4DistributedReady = decode_bounded_artifact(bytes)?;
            validate_distributed_ready_shape(&value)?;
            let operating_system = value.host_attestation.operating_system.clone();
            let mut metadata = artifact_metadata(
                value.format_version,
                value.capture_commit,
                Some(value.run_challenge),
                Some(value.ordinal),
                Some(value.worker_id),
                Some(value.session_id),
            )?;
            metadata.operating_system = Some(operating_system);
            metadata
        }
        "release" => {
            let value: Golden4NodeRelease = decode_bounded_artifact(bytes)?;
            validate_release_shape(&value)?;
            artifact_metadata(
                value.format_version,
                value.capture_commit,
                Some(value.run_challenge),
                Some(value.ordinal),
                Some(value.worker_id),
                Some(value.session_id),
            )?
        }
        "offline" => {
            let value: Golden4OfflineNodeResult = decode_bounded_artifact(bytes)?;
            validate_offline_shape(&value)?;
            let operating_system = value.attestation_before_offline.operating_system.clone();
            let mut metadata = artifact_metadata(
                value.format_version,
                value.capture_commit,
                Some(value.run_challenge),
                Some(value.ordinal),
                Some(value.worker_id),
                Some(value.session_id),
            )?;
            metadata.operating_system = Some(operating_system);
            metadata
        }
        "finalize" => {
            let value: Golden4BatchFinalize = decode_bounded_artifact(bytes)?;
            validate_finalize_shape(&value)?;
            artifact_metadata(
                value.format_version,
                value.capture_commit,
                Some(value.run_challenge),
                Some(value.ordinal),
                Some(value.worker_id),
                Some(value.session_id),
            )?
        }
        "capture" => {
            let value: Golden4NodeCapture = decode_bounded_artifact(bytes)?;
            validate_capture_shape(&value)?;
            let capture_commit = value.capture_commit.clone();
            let run_challenge = value.ready.run_challenge.clone();
            let worker_id = value.ready.worker_id.clone();
            let session_id = value.ready.session_id.clone();
            let ordinal = value.ready.ordinal;
            let direct = [
                (
                    value.preflight_ready.format_version,
                    &value.preflight_ready.capture_commit,
                    &value.preflight_ready.run_challenge,
                    &value.preflight_ready.worker_id,
                    &value.preflight_ready.session_id,
                    value.preflight_ready.ordinal,
                ),
                (
                    value.release.format_version,
                    &value.release.capture_commit,
                    &value.release.run_challenge,
                    &value.release.worker_id,
                    &value.release.session_id,
                    value.release.ordinal,
                ),
                (
                    value.offline_result.format_version,
                    &value.offline_result.capture_commit,
                    &value.offline_result.run_challenge,
                    &value.offline_result.worker_id,
                    &value.offline_result.session_id,
                    value.offline_result.ordinal,
                ),
                (
                    value.finalize.format_version,
                    &value.finalize.capture_commit,
                    &value.finalize.run_challenge,
                    &value.finalize.worker_id,
                    &value.finalize.session_id,
                    value.finalize.ordinal,
                ),
            ];
            if value.format_version != FORMAT_VERSION
                || value.ready.format_version != FORMAT_VERSION
                || value.capture_commit != value.ready.capture_commit
                || value.node.worker_id != worker_id
                || direct.iter().any(
                    |(format, commit, challenge, worker, session, artifact_ordinal)| {
                        *format != FORMAT_VERSION
                            || commit.as_str() != capture_commit
                            || challenge.as_str() != run_challenge
                            || worker.as_str() != worker_id
                            || session.as_str() != session_id
                            || *artifact_ordinal != ordinal
                    },
                )
                || value.distributed_release.as_ref().is_some_and(|entry| {
                    entry.format_version != FORMAT_VERSION
                        || entry.capture_commit != capture_commit
                        || entry.run_challenge != run_challenge
                        || entry.worker_id != worker_id
                        || entry.session_id != session_id
                        || entry.ordinal != ordinal
                })
                || value.distributed_ready.as_ref().is_some_and(|entry| {
                    entry.format_version != FORMAT_VERSION
                        || entry.capture_commit != capture_commit
                        || entry.run_challenge != run_challenge
                        || entry.worker_id != worker_id
                        || entry.session_id != session_id
                        || entry.ordinal != ordinal
                })
            {
                return Err(protocol_error(
                    "Golden-4 capture contains conflicting nested metadata",
                ));
            }
            let operating_system = value.node.operating_system.clone();
            let mut metadata = artifact_metadata(
                value.format_version,
                capture_commit,
                Some(run_challenge),
                Some(ordinal),
                Some(worker_id),
                Some(session_id),
            )?;
            metadata.operating_system = Some(operating_system);
            metadata
        }
        "exit" => {
            let value: Golden4ProcessExitEvidence = decode_bounded_artifact(bytes)?;
            if value.process_exit_code != 0 {
                return Err(protocol_error(
                    "Golden-4 process exit evidence does not report exact code zero",
                ));
            }
            artifact_metadata(
                value.format_version,
                value.capture_commit,
                None,
                None,
                Some(value.worker_id),
                Some(value.session_id),
            )?
        }
        _ => {
            return Err(invalid_control(
                "Golden-4 artifact kind is outside the closed validator",
            ));
        }
    };
    if artifact_kind != "exit" && metadata.run_challenge.is_none() {
        return Err(protocol_error(
            "Golden-4 non-exit artifact lacks its run challenge",
        ));
    }
    Ok(metadata)
}

#[cfg(not(windows))]
fn read_canonical_json<T>(path: &Path) -> Result<Option<T>, LabError>
where
    T: serde::de::DeserializeOwned + Serialize,
{
    let Some(bytes) = read_exact_file(path)? else {
        return Ok(None);
    };
    decode_bounded_artifact(&bytes).map(Some)
}

fn random_temp_path(final_path: &Path) -> Result<PathBuf, LabError> {
    let parent = final_path
        .parent()
        .ok_or_else(|| protocol_error("Golden-4 output path has no parent"))?;
    for _ in 0..32 {
        let mut random = [0_u8; 16];
        OsRng.fill_bytes(&mut random);
        let name = random
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        let path = parent.join(format!(".golden4-{name}.part"));
        if !path.exists() {
            return Ok(path);
        }
    }
    Err(protocol_error(
        "Golden-4 could not allocate a unique publication temp name",
    ))
}

#[cfg(not(windows))]
fn publish_immutable_json<T: Serialize>(path: &Path, value: &T) -> Result<(), LabError> {
    let bytes = serde_json::to_vec(value)
        .map_err(|error| protocol_error(format!("Golden-4 output JSON failed: {error}")))?;
    if bytes.is_empty() || bytes.len() as u64 > MAX_CONTROL_BYTES {
        return Err(protocol_error("Golden-4 output is outside the control cap"));
    }
    let parent = path
        .parent()
        .ok_or_else(|| protocol_error("Golden-4 output path has no parent"))?;
    let temp_path = random_temp_path(path)?;
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut temp = options
        .open(&temp_path)
        .map_err(|error| protocol_error(format!("Golden-4 temp creation failed: {error}")))?;
    let publication = (|| {
        temp.write_all(&bytes)
            .map_err(|error| protocol_error(format!("Golden-4 temp write failed: {error}")))?;
        temp.sync_all()
            .map_err(|error| protocol_error(format!("Golden-4 temp sync failed: {error}")))?;
        #[cfg(unix)]
        {
            let parent_handle = fs::File::open(parent)
                .map_err(|error| protocol_error(format!("Golden-4 parent open failed: {error}")))?;
            let temp_name = temp_path
                .file_name()
                .ok_or_else(|| protocol_error("Golden-4 temp has no file name"))?;
            let final_name = path
                .file_name()
                .ok_or_else(|| protocol_error("Golden-4 final has no file name"))?;
            rustix::fs::renameat_with(
                &parent_handle,
                Path::new(temp_name),
                &parent_handle,
                Path::new(final_name),
                rustix::fs::RenameFlags::NOREPLACE,
            )
            .map_err(|error| {
                protocol_error(format!("Golden-4 atomic no-replace failed: {error}"))
            })?;
            rustix::fs::fsync(&parent_handle)
                .map_err(|error| protocol_error(format!("Golden-4 parent sync failed: {error}")))?;
        }
        #[cfg(not(unix))]
        {
            fs::hard_link(&temp_path, path).map_err(|error| {
                protocol_error(format!("Golden-4 atomic no-replace link failed: {error}"))
            })?;
            fs::remove_file(&temp_path).map_err(|error| {
                protocol_error(format!("Golden-4 published temp cleanup failed: {error}"))
            })?;
        }
        Ok(())
    })();
    if publication.is_err() && temp_path.exists() {
        let _ = fs::remove_file(&temp_path);
    }
    publication
}

fn validate_descriptor(
    descriptor: &ResearchTransferBlobDescriptor,
    expected_media_type: ResearchTransferMediaType,
) -> Result<(), LabError> {
    if descriptor.format_version != FORMAT_VERSION
        || descriptor.media_type != expected_media_type
        || !valid_sha256(&descriptor.sha256)
        || descriptor.byte_len == 0
    {
        return Err(protocol_error(
            "Golden-4 plan contains an invalid nested blob descriptor",
        ));
    }
    Ok(())
}

fn validate_planned_lease_shape(
    planned: &Golden4OfflineLeasePlan,
    session_id: &str,
    coordinator_generation: u64,
) -> Result<(), LabError> {
    let lease = &planned.lease;
    if lease.format_version != FORMAT_VERSION
        || lease.envelope.format_version != FORMAT_VERSION
        || lease.envelope.kind != ResearchTaskKind::DiscoveryFold
        || lease.envelope.required_capability != ResearchWorkerCapability::CpuMineDataCacheV1
        || lease.worker_session_id.as_str() != session_id
        || lease.coordinator_generation != coordinator_generation
        || lease.fencing_epoch == 0
        || (lease.lease_ttl, lease.renew_after) != ResearchTaskLease::fixed_timing()
        || !valid_sha256(lease.envelope.task_id.as_str())
        || !valid_sha256(lease.envelope.wave_id.as_str())
        || !valid_sha256(&lease.envelope.fingerprint)
    {
        return Err(protocol_error(
            "Golden-4 plan contains an invalid nested research lease",
        ));
    }
    validate_descriptor(
        &lease.envelope.data_manifest,
        ResearchTransferMediaType::DataSnapshotManifest,
    )?;
    validate_descriptor(
        &lease.envelope.payload,
        ResearchTransferMediaType::MineDiscoveryPayload,
    )?;
    if planned.payload_bytes.len()
        != usize::try_from(lease.envelope.payload.byte_len).unwrap_or(usize::MAX)
        || format!("{:x}", Sha256::digest(&planned.payload_bytes)) != lease.envelope.payload.sha256
    {
        return Err(protocol_error(
            "Golden-4 plan payload bytes differ from the nested descriptor",
        ));
    }
    Ok(())
}

fn validate_planned_lease(
    planned: &Golden4OfflineLeasePlan,
    session: &ResearchWorkerSession,
) -> Result<(), LabError> {
    validate_planned_lease_shape(
        planned,
        session.session_id.as_str(),
        session.coordinator_generation,
    )
}

fn validate_plan_shape(plan: &Golden4NodePlan) -> Result<(), LabError> {
    if plan.format_version != FORMAT_VERSION
        || !valid_git_hash(&plan.capture_commit)
        || !valid_sha256(&plan.run_challenge)
        || !valid_sha256(&plan.worker_id)
        || !valid_sha256(&plan.session_id)
        || plan.coordinator_generation == 0
        || plan.node_name.trim().is_empty()
        || plan.node_name.len() > 16_384
        || plan.build.code_git_hash != plan.capture_commit
        || !valid_sha256(&plan.build.cargo_lock_sha256)
        || plan.build.rustc_semver.trim().is_empty()
        || !valid_sha256(&plan.build.feature_fingerprint)
        || !valid_sha256(&plan.build.binary_sha256)
        || plan.platform.architecture != ResearchWorkerArchitecture::X86_64
        || plan.platform.pointer_width != 64
        || plan.platform.compute != ResearchWorkerCompute::Cpu
        || plan.concurrency == 0
        || plan.batches.len() != TRIAL_COUNT + 1
        || plan
            .batches
            .iter()
            .enumerate()
            .any(|(ordinal, batch)| batch.ordinal != ordinal as u32)
    {
        return Err(protocol_error(
            "Golden-4 plan violates its context-free protocol shape",
        ));
    }
    let roster = &plan.batches[0].leases;
    if roster.is_empty()
        || roster.len() >= GOLDEN4_WORKLOAD_COUNT
        || !roster
            .windows(2)
            .all(|pair| pair[0].benchmark_ordinal < pair[1].benchmark_ordinal)
        || roster
            .iter()
            .any(|planned| planned.benchmark_ordinal >= GOLDEN4_WORKLOAD_COUNT as u32)
    {
        return Err(protocol_error(
            "Golden-4 plan lacks its nonempty bounded sorted workload roster",
        ));
    }
    for batch in &plan.batches {
        if batch.leases != *roster {
            return Err(protocol_error(
                "Golden-4 plan changed its workload roster between ordinals",
            ));
        }
        for planned in &batch.leases {
            validate_planned_lease_shape(planned, &plan.session_id, plan.coordinator_generation)?;
        }
    }
    let parity = Golden4OfflineLeasePlan {
        benchmark_ordinal: plan.parity_lease.envelope.ordinal,
        lease: plan.parity_lease.clone(),
        payload_bytes: plan.parity_payload_bytes.clone(),
    };
    validate_planned_lease_shape(&parity, &plan.session_id, plan.coordinator_generation)?;
    if !roster.iter().any(|planned| planned == &parity) {
        return Err(protocol_error(
            "Golden-4 plan parity lease is outside its fixed workload roster",
        ));
    }
    Ok(())
}

fn validate_plan(
    plan: &Golden4NodePlan,
    declaration: &ResearchWorkerDeclaration,
    session: &ResearchWorkerSession,
) -> Result<(), LabError> {
    validate_plan_shape(plan)?;
    if declaration.format_version != FORMAT_VERSION
        || session.format_version != FORMAT_VERSION
        || !valid_git_hash(&plan.capture_commit)
        || plan.capture_commit != declaration.build.code_git_hash
        || !valid_sha256(&plan.run_challenge)
        || plan.worker_id != session.worker_id.as_str()
        || plan.session_id != session.session_id.as_str()
        || plan.coordinator_generation != session.coordinator_generation
        || plan.node_name != declaration.node_name
        || plan.node_name != session.node_name
        || plan.build != declaration.build
        || plan.build != session.build
        || plan.platform != declaration.platform
        || plan.platform != session.platform
        || declaration.capabilities != session.capabilities
        || declaration.capabilities != [ResearchWorkerCapability::CpuMineDataCacheV1]
        || session.state != ResearchWorkerState::Active
        || plan.concurrency != declaration.max_concurrent_tasks
        || plan.concurrency == 0
        || plan.batches.len() != TRIAL_COUNT + 1
        || plan
            .batches
            .iter()
            .enumerate()
            .any(|(ordinal, batch)| batch.ordinal != ordinal as u32 || batch.leases.is_empty())
    {
        return Err(protocol_error(
            "Golden-4 node plan differs from the registered worker process/session",
        ));
    }
    if session.platform.operating_system
        != if cfg!(windows) {
            ResearchWorkerOperatingSystem::Windows
        } else {
            ResearchWorkerOperatingSystem::Linux
        }
        || session.platform.architecture != ResearchWorkerArchitecture::X86_64
        || session.platform.pointer_width != usize::BITS as u8
        || session.platform.compute != ResearchWorkerCompute::Cpu
    {
        return Err(protocol_error(
            "Golden-4 registered worker platform differs from this process",
        ));
    }
    let expected_roster = &plan.batches[0].leases;
    if expected_roster.is_empty()
        || expected_roster.len() >= GOLDEN4_WORKLOAD_COUNT
        || !expected_roster
            .windows(2)
            .all(|pair| pair[0].benchmark_ordinal < pair[1].benchmark_ordinal)
        || expected_roster
            .iter()
            .any(|planned| planned.benchmark_ordinal >= GOLDEN4_WORKLOAD_COUNT as u32)
    {
        return Err(protocol_error(
            "Golden-4 node plan must contain one nonempty bounded sorted workload roster",
        ));
    }
    for batch in &plan.batches {
        if batch.leases.as_slice() != expected_roster.as_slice() {
            return Err(protocol_error(
                "Golden-4 node plan changed its fixed workload roster between batches",
            ));
        }
        let mut ordinals = BTreeSet::new();
        for planned in &batch.leases {
            validate_planned_lease(planned, session)?;
            if !ordinals.insert(planned.benchmark_ordinal) {
                return Err(protocol_error(
                    "Golden-4 node batch repeats a workload ordinal",
                ));
            }
        }
    }
    let parity = Golden4OfflineLeasePlan {
        benchmark_ordinal: plan.parity_lease.envelope.ordinal,
        lease: plan.parity_lease.clone(),
        payload_bytes: plan.parity_payload_bytes.clone(),
    };
    validate_planned_lease(&parity, session)?;
    if !expected_roster.iter().any(|planned| {
        planned.lease == plan.parity_lease && planned.payload_bytes == plan.parity_payload_bytes
    }) {
        return Err(protocol_error(
            "Golden-4 parity lease is outside the fixed node workload roster",
        ));
    }
    Ok(())
}

fn planned_descriptor_roster(
    plan: &Golden4NodePlan,
    cache: &ResearchTransferStore,
) -> Result<BTreeMap<String, ResearchTransferBlobDescriptor>, LabError> {
    let mut descriptors = BTreeMap::new();
    for lease in std::iter::once(&plan.parity_lease).chain(
        plan.batches
            .iter()
            .flat_map(|batch| batch.leases.iter().map(|planned| &planned.lease)),
    ) {
        validate_descriptor(
            &lease.envelope.data_manifest,
            ResearchTransferMediaType::DataSnapshotManifest,
        )?;
        validate_descriptor(
            &lease.envelope.payload,
            ResearchTransferMediaType::MineDiscoveryPayload,
        )?;
        for descriptor in [&lease.envelope.data_manifest, &lease.envelope.payload] {
            descriptors.insert(descriptor.sha256.clone(), descriptor.clone());
        }
        let mut reader = cache
            .open_blob(&lease.envelope.data_manifest)
            .map_err(|error| {
                protocol_error(format!("Golden-4 cached manifest open failed: {error}"))
            })?;
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes).map_err(|error| {
            protocol_error(format!("Golden-4 cached manifest read failed: {error}"))
        })?;
        let manifest = alfars_data::legacy::research::MiningDataSnapshotManifest::decode_canonical(
            &bytes,
            lease.envelope.limits.max_manifest_bytes,
            lease.envelope.limits.max_task_allocation_bytes,
        )
        .map_err(|error| {
            protocol_error(format!("Golden-4 cached manifest decode failed: {error}"))
        })?;
        if manifest.format_version != FORMAT_VERSION
            || manifest.id != lease.envelope.data_snapshot_id
        {
            return Err(protocol_error(
                "Golden-4 cached manifest version/identity differs from its lease",
            ));
        }
        for member in manifest.members {
            let image = manifest
                .date_images
                .get(usize::try_from(member.date_image_ordinal).map_err(|_| {
                    protocol_error("Golden-4 date-image ordinal exceeds host width")
                })?)
                .ok_or_else(|| protocol_error("Golden-4 manifest image ordinal is invalid"))?;
            if !lease.envelope.permitted_date_images.contains(image) {
                continue;
            }
            let descriptor = ResearchTransferBlobDescriptor {
                format_version: FORMAT_VERSION,
                sha256: member.sha256,
                byte_len: member.byte_len,
                media_type: ResearchTransferMediaType::DataSnapshotMember,
            };
            validate_descriptor(&descriptor, ResearchTransferMediaType::DataSnapshotMember)?;
            descriptors.insert(descriptor.sha256.clone(), descriptor);
        }
    }
    Ok(descriptors)
}

fn verify_warm_cache(
    plan: &Golden4NodePlan,
    cache: &ResearchTransferStore,
) -> Result<usize, LabError> {
    let descriptors = planned_descriptor_roster(plan, cache)?;
    for descriptor in descriptors.values() {
        cache.open_blob(descriptor).map_err(|error| {
            protocol_error(format!(
                "Golden-4 timed run lacks a verified warm-cache descriptor: {error}"
            ))
        })?;
    }
    Ok(descriptors.len())
}

fn execute_offline_batch(
    plan: &Golden4NodeBatchPlan,
    cache: &ResearchTransferStore,
    concurrency: usize,
) -> Result<Golden4OfflineBatchEvidence, LabError> {
    let started = Instant::now();
    let mut results = Vec::new();
    results
        .try_reserve_exact(plan.leases.len())
        .map_err(|_| protocol_error("Golden-4 offline result allocation failed"))?;
    for leases in plan.leases.chunks(concurrency) {
        let mut handles = Vec::new();
        handles
            .try_reserve_exact(leases.len())
            .map_err(|_| protocol_error("Golden-4 offline thread allocation failed"))?;
        for planned in leases {
            let benchmark_ordinal = planned.benchmark_ordinal;
            let lease = planned.lease.clone();
            let cache = cache.clone();
            handles.push(std::thread::spawn(move || {
                execute_cached_research_task(&lease, &cache, None).map(|executed| {
                    Golden4OfflineResult {
                        ordinal: benchmark_ordinal,
                        semantic_owner_id: executed.result.semantic_owner_id,
                        semantic_owner_sha256: executed.result.semantic_owner_sha256,
                        result_payload: executed.result.payload,
                    }
                })
            }));
        }
        for handle in handles {
            results.push(
                handle
                    .join()
                    .map_err(|_| protocol_error("Golden-4 offline task thread panicked"))??,
            );
        }
    }
    let duration_micros = u64::try_from(started.elapsed().as_micros())
        .map_err(|_| protocol_error("Golden-4 offline duration exceeds u64"))?;
    results.sort_unstable_by_key(|result| result.ordinal);
    for result in &results {
        validate_descriptor(
            &result.result_payload,
            ResearchTransferMediaType::MineDiscoveryResult,
        )?;
        if !valid_sha256(&result.semantic_owner_id)
            || !valid_sha256(&result.semantic_owner_sha256)
            || result.result_payload.sha256 != result.semantic_owner_sha256
        {
            return Err(protocol_error(
                "Golden-4 offline result has an invalid nested semantic owner",
            ));
        }
    }
    Ok(Golden4OfflineBatchEvidence {
        ordinal: plan.ordinal,
        duration_micros,
        results,
    })
}

fn duration_within_frozen_timeout(duration: u64, frozen: Option<u64>, ordinal: u32) -> bool {
    match (ordinal, frozen) {
        (0, None) => true,
        (0, Some(_)) | (_, None) => false,
        (_, Some(limit)) => limit > 0 && duration <= limit,
    }
}

fn expected_order(ordinal: u32) -> &'static str {
    if ordinal == 0 || ordinal % 2 == 1 {
        "offline_then_distributed"
    } else {
        "distributed_then_offline"
    }
}

#[cfg(test)]
fn expected_node_benchmark_ordinal(
    operating_system: ResearchWorkerOperatingSystem,
    index: usize,
) -> Option<u32> {
    let offset = match operating_system {
        ResearchWorkerOperatingSystem::Linux => 0_u32,
        ResearchWorkerOperatingSystem::Windows => 1_u32,
    };
    u32::try_from(index)
        .ok()?
        .checked_mul(2)?
        .checked_add(offset)
}

fn request_position_matches(
    request: &Golden4BatchRequest,
    ordinal: u32,
    predecessor: Option<&str>,
) -> bool {
    request.ordinal == ordinal
        && request.execution_order == expected_order(ordinal)
        && request.predecessor_request_sha256.as_deref() == predecessor
}

fn worker_binding_matches(
    binding: &Golden4NodeBinding,
    worker_id: &str,
    session_id: &str,
    coordinator_generation: u64,
    plan_sha256: &str,
    binary_sha256: &str,
) -> bool {
    binding.worker_id == worker_id
        && binding.session_id == session_id
        && binding.coordinator_generation == coordinator_generation
        && binding.plan_sha256 == plan_sha256
        && binding.binary_sha256 == binary_sha256
}

fn attestation_unchanged(
    expected: &Golden4HostAttestation,
    observed: &Golden4HostAttestation,
) -> bool {
    expected == observed
}

fn validate_request(
    request: &Golden4BatchRequest,
    plan: &Golden4NodePlan,
    plan_sha256: &str,
    ordinal: u32,
    predecessor: Option<&str>,
) -> Result<(), LabError> {
    validate_request_shape(request)?;
    if request.capture_commit != plan.capture_commit
        || request.run_challenge != plan.run_challenge
        || !request_position_matches(request, ordinal, predecessor)
    {
        return Err(protocol_error(
            "Golden-4 batch request is stale, cross-ordinal, or structurally invalid",
        ));
    }
    let bindings = request
        .node_bindings
        .iter()
        .filter(|binding| binding.worker_id == plan.worker_id)
        .collect::<Vec<_>>();
    if bindings.len() != 1 {
        return Err(protocol_error(
            "Golden-4 batch request does not bind this worker exactly once",
        ));
    }
    let binding = bindings[0];
    if !worker_binding_matches(
        binding,
        &plan.worker_id,
        &plan.session_id,
        plan.coordinator_generation,
        plan_sha256,
        &plan.build.binary_sha256,
    ) {
        return Err(protocol_error(
            "Golden-4 batch request substituted the worker/session/executable binding",
        ));
    }
    Ok(())
}

fn validate_preflight(
    preflight: &Golden4BatchPreflight,
    plan: &Golden4NodePlan,
    request: &Golden4BatchRequest,
    request_sha256: &str,
    ready: &Golden4NodeReady,
) -> Result<(), LabError> {
    validate_preflight_shape(preflight)?;
    let ready_sha256 = canonical_sha256(ready)?;
    if preflight.capture_commit != plan.capture_commit
        || preflight.run_challenge != plan.run_challenge
        || preflight.ordinal != request.ordinal
        || preflight.execution_order != request.execution_order
        || preflight.request_sha256 != request_sha256
        || !preflight
            .ready_roster
            .iter()
            .any(|digest| digest.worker_id == plan.worker_id && digest.ready_sha256 == ready_sha256)
        || preflight
            .ready_roster
            .iter()
            .any(|digest| !valid_sha256(&digest.worker_id) || !valid_sha256(&digest.ready_sha256))
    {
        return Err(protocol_error(
            "Golden-4 preflight does not acknowledge the immutable Ready roster",
        ));
    }
    Ok(())
}

fn validate_release(
    release: &Golden4NodeRelease,
    plan: &Golden4NodePlan,
    request: &Golden4BatchRequest,
    preflight_sha256: &str,
) -> Result<(), LabError> {
    validate_release_shape(release)?;
    let distributed_first = request.execution_order == "distributed_then_offline";
    if release.capture_commit != plan.capture_commit
        || release.run_challenge != plan.run_challenge
        || release.worker_id != plan.worker_id
        || release.session_id != plan.session_id
        || release.ordinal != request.ordinal
        || release.execution_order != request.execution_order
        || release.preflight_sha256 != preflight_sha256
        || release.frozen_timeout_micros != request.frozen_timeout_micros
        || distributed_first
            != release
                .distributed_receipt_roster_sha256
                .as_deref()
                .is_some_and(valid_sha256)
    {
        return Err(protocol_error(
            "Golden-4 release is stale or does not bind the completed first phase",
        ));
    }
    Ok(())
}

#[cfg(not(windows))]
fn validate_control_directory(path: &Path) -> Result<(), LabError> {
    let metadata = fs::symlink_metadata(path).map_err(|error| {
        invalid_control(format!(
            "Golden-4 control directory metadata failed at {}: {error}",
            path.display()
        ))
    })?;
    if !metadata.is_dir() || metadata.file_type().is_symlink() {
        return Err(invalid_control(
            "Golden-4 control directories must be real directories",
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if metadata.uid() != rustix::process::geteuid().as_raw() || metadata.mode() & 0o777 != 0o700
        {
            return Err(invalid_control(
                "Golden-4 control directories must be current-user-owned mode 0700",
            ));
        }
    }
    Ok(())
}

#[cfg(not(windows))]
fn prepare_control_root(root: &Path) -> Result<(), LabError> {
    if !root.is_absolute() {
        return Err(invalid_control(
            "ALFARS_GOLDEN4_CONTROL_ROOT must be absolute",
        ));
    }
    validate_control_directory(root)?;
    #[cfg(unix)]
    if fs::canonicalize(root)
        .map_err(|error| invalid_control(format!("control root canonicalize failed: {error}")))?
        != root
    {
        return Err(invalid_control(
            "Golden-4 control root must be an already canonical path",
        ));
    }
    for name in [
        "requests",
        "ready",
        "preflight",
        "preflight_ready",
        "distributed_release",
        "distributed_ready",
        "releases",
        "offline",
        "finalize",
        "captures",
    ] {
        let path = root.join(name);
        if !path.exists() {
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                fs::DirBuilder::new()
                    .mode(0o700)
                    .create(&path)
                    .map_err(|error| {
                        invalid_control(format!(
                            "Golden-4 control directory creation failed: {error}"
                        ))
                    })?;
            }
            #[cfg(not(unix))]
            fs::create_dir(&path).map_err(|error| {
                invalid_control(format!(
                    "Golden-4 control directory creation failed: {error}"
                ))
            })?;
        }
        validate_control_directory(&path)?;
    }
    for name in [
        "ready",
        "preflight_ready",
        "distributed_ready",
        "offline",
        "captures",
    ] {
        let path = root.join(name);
        let mut entries = fs::read_dir(&path).map_err(|error| {
            invalid_control(format!("Golden-4 output directory read failed: {error}"))
        })?;
        match entries.next() {
            None => {}
            Some(Ok(_)) => {
                return Err(invalid_control(format!(
                    "Golden-4 output directory {} must be empty at worker startup",
                    path.display()
                )));
            }
            Some(Err(error)) => {
                return Err(invalid_control(format!(
                    "Golden-4 output entry read failed: {error}"
                )));
            }
        }
    }
    Ok(())
}

#[cfg(windows)]
fn prepare_windows_control_root(
    root: &Path,
) -> Result<alfars_persistence::windows_worker_fs::WindowsCacheContext, LabError> {
    use alfars_persistence::windows_worker_fs::WindowsCacheContext;

    if !root.is_absolute() {
        return Err(invalid_control(
            "ALFARS_GOLDEN4_CONTROL_ROOT must be absolute",
        ));
    }
    let mut context = WindowsCacheContext::open(root).map_err(invalid_control)?;
    for name in [
        "requests",
        "ready",
        "preflight",
        "preflight_ready",
        "distributed_release",
        "distributed_ready",
        "releases",
        "offline",
        "finalize",
        "captures",
    ] {
        context
            .create_or_open_directory(&root.join(name))
            .map_err(invalid_control)?;
    }
    for name in [
        "ready",
        "preflight_ready",
        "distributed_ready",
        "offline",
        "captures",
    ] {
        let mut entries = context
            .read_directory(&root.join(name))
            .map_err(invalid_control)?;
        match entries.next() {
            None => {}
            Some(Ok(_)) => {
                return Err(invalid_control(format!(
                    "Golden-4 output directory {name} must be empty at worker startup"
                )));
            }
            Some(Err(error)) => {
                return Err(invalid_control(format!(
                    "Golden-4 output entry read failed: {error}"
                )));
            }
        }
    }
    Ok(context)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Golden4WorkerDirective {
    AllowNetwork,
    PollNetworkNow,
    HoldNetwork,
}

struct LoadedPlan {
    value: Golden4NodePlan,
    sha256: String,
    verified_cache_descriptors: usize,
    parity_owner_id: String,
    parity_owner_sha256: String,
}

struct ActiveOrdinal {
    request: Golden4BatchRequest,
    request_sha256: String,
    ready: Golden4NodeReady,
    preflight: Option<(Golden4BatchPreflight, String)>,
    preflight_ready: Option<(Golden4PreflightReady, String)>,
    distributed_release: Option<(Golden4DistributedRelease, String)>,
    distributed_ready: Option<(Golden4DistributedReady, String)>,
    release: Option<(Golden4NodeRelease, String)>,
    offline: Option<(
        Golden4OfflineNodeResult,
        String,
        Golden4OfflineBatchEvidence,
    )>,
}

pub struct Golden4WorkerControl {
    root: PathBuf,
    declaration: ResearchWorkerDeclaration,
    session: ResearchWorkerSession,
    plan: Option<LoadedPlan>,
    active: Option<ActiveOrdinal>,
    next_ordinal: u32,
    predecessor_request_sha256: Option<String>,
    #[cfg(windows)]
    windows_control: alfars_persistence::windows_worker_fs::WindowsCacheContext,
}

impl Golden4WorkerControl {
    pub fn from_env(
        declaration: &ResearchWorkerDeclaration,
        session: &ResearchWorkerSession,
    ) -> Result<Option<Self>, LabError> {
        let Some(root) = std::env::var_os(CONTROL_ROOT_ENV) else {
            return Ok(None);
        };
        let root = PathBuf::from(root);
        #[cfg(not(windows))]
        prepare_control_root(&root)?;
        #[cfg(windows)]
        let windows_control = prepare_windows_control_root(&root)?;
        Ok(Some(Self {
            root,
            declaration: declaration.clone(),
            session: session.clone(),
            plan: None,
            active: None,
            next_ordinal: 0,
            predecessor_request_sha256: None,
            #[cfg(windows)]
            windows_control,
        }))
    }

    fn read_json<T>(&self, path: &Path) -> Result<Option<T>, LabError>
    where
        T: serde::de::DeserializeOwned + Serialize,
    {
        #[cfg(not(windows))]
        {
            read_canonical_json(path)
        }
        #[cfg(windows)]
        {
            let Some(file) = self
                .windows_control
                .try_open_file(path)
                .map_err(protocol_error)?
            else {
                return Ok(None);
            };
            let bytes = read_exact_open_file(file, path)?;
            decode_bounded_artifact(&bytes).map(Some)
        }
    }

    fn publish_json<T: Serialize>(&self, path: &Path, value: &T) -> Result<(), LabError> {
        #[cfg(not(windows))]
        {
            publish_immutable_json(path, value)
        }
        #[cfg(windows)]
        {
            let bytes = serde_json::to_vec(value)
                .map_err(|error| protocol_error(format!("Golden-4 output JSON failed: {error}")))?;
            if bytes.is_empty() || bytes.len() as u64 > MAX_CONTROL_BYTES {
                return Err(protocol_error("Golden-4 output is outside the control cap"));
            }
            let temp_path = random_temp_path(path)?;
            let mut temp = self
                .windows_control
                .create_temp(&temp_path)
                .map_err(protocol_error)?;
            if let Err(error) = temp.write_all(&bytes).and_then(|()| temp.sync_all()) {
                drop(temp);
                let cleanup = self.windows_control.remove_file(&temp_path);
                return Err(protocol_error(match cleanup {
                    Ok(()) => format!("Golden-4 Windows temp write/sync failed: {error}"),
                    Err(cleanup) => format!(
                        "Golden-4 Windows temp write/sync failed: {error}; cleanup failed: {cleanup}"
                    ),
                }));
            }
            drop(temp);
            if let Err(error) = self.windows_control.publish_no_replace(&temp_path, path) {
                let cleanup_path = if error.final_may_be_visible() {
                    path
                } else {
                    &temp_path
                };
                let cleanup = self.windows_control.remove_file(cleanup_path);
                return Err(protocol_error(match cleanup {
                    Ok(()) => error.to_string(),
                    Err(cleanup) => format!("{error}; cleanup failed: {cleanup}"),
                }));
            }
            let verified = self
                .windows_control
                .open_file(path)
                .map_err(protocol_error)
                .and_then(|file| read_exact_open_file(file, path));
            match verified {
                Ok(verified) if verified == bytes => Ok(()),
                Ok(_) => {
                    let cleanup = self.windows_control.remove_file(path);
                    Err(protocol_error(match cleanup {
                        Ok(()) => "Golden-4 Windows publication verification differed".into(),
                        Err(cleanup) => format!(
                            "Golden-4 Windows publication verification differed; cleanup failed: {cleanup}"
                        ),
                    }))
                }
                Err(error) => {
                    let cleanup = self.windows_control.remove_file(path);
                    Err(protocol_error(match cleanup {
                        Ok(()) => {
                            format!("Golden-4 Windows publication verification failed: {error}")
                        }
                        Err(cleanup) => format!(
                            "Golden-4 Windows publication verification failed: {error}; cleanup failed: {cleanup}"
                        ),
                    }))
                }
            }
        }
    }

    fn try_load_plan(&mut self, cache: &ResearchTransferStore) -> Result<bool, LabError> {
        if self.plan.is_some() {
            return Ok(true);
        }
        let Some(plan) = self.read_json::<Golden4NodePlan>(&self.root.join("plan.json"))? else {
            return Ok(false);
        };
        validate_plan(&plan, &self.declaration, &self.session)?;
        let sha256 = canonical_sha256(&plan)?;
        let verified_cache_descriptors = verify_warm_cache(&plan, cache)?;
        let parity = execute_cached_research_task(&plan.parity_lease, cache, None)?;
        self.plan = Some(LoadedPlan {
            value: plan,
            sha256,
            verified_cache_descriptors,
            parity_owner_id: parity.result.semantic_owner_id,
            parity_owner_sha256: parity.result.semantic_owner_sha256,
        });
        Ok(true)
    }

    fn request_path(&self) -> PathBuf {
        self.root
            .join("requests")
            .join(format!("authority-request-{}.json", self.next_ordinal))
    }

    fn preflight_path(&self) -> PathBuf {
        self.root
            .join("preflight")
            .join(format!("authority-preflight-{}.json", self.next_ordinal))
    }

    fn worker_path(&self, directory: &str) -> PathBuf {
        self.root.join(directory).join(format!(
            "{}-{}.json",
            self.session.worker_id, self.next_ordinal
        ))
    }

    fn capture_path(&self) -> PathBuf {
        self.root
            .join("captures")
            .join(format!("batch-{}.json", self.next_ordinal))
    }

    fn accept_request(&mut self) -> Result<bool, LabError> {
        let Some(request) = self.read_json::<Golden4BatchRequest>(&self.request_path())? else {
            return Ok(false);
        };
        let plan = self
            .plan
            .as_ref()
            .ok_or_else(|| protocol_error("Golden-4 request arrived before its plan"))?;
        validate_request(
            &request,
            &plan.value,
            &plan.sha256,
            self.next_ordinal,
            self.predecessor_request_sha256.as_deref(),
        )?;
        let request_sha256 = canonical_sha256(&request)?;
        let host_attestation = probe_host_attestation()?;
        let ready = Golden4NodeReady {
            format_version: FORMAT_VERSION,
            capture_commit: plan.value.capture_commit.clone(),
            run_challenge: plan.value.run_challenge.clone(),
            worker_id: plan.value.worker_id.clone(),
            session_id: plan.value.session_id.clone(),
            plan_sha256: plan.sha256.clone(),
            binary_sha256: self.declaration.build.binary_sha256.clone(),
            ordinal: request.ordinal,
            execution_order: request.execution_order.clone(),
            request_sha256: request_sha256.clone(),
            verified_cache_descriptors: plan.verified_cache_descriptors,
            host_attestation,
        };
        validate_ready_shape(&ready)?;
        self.publish_json(&self.worker_path("ready"), &ready)?;
        self.active = Some(ActiveOrdinal {
            request,
            request_sha256,
            ready,
            preflight: None,
            preflight_ready: None,
            distributed_release: None,
            distributed_ready: None,
            release: None,
            offline: None,
        });
        Ok(true)
    }

    fn accept_preflight(&mut self) -> Result<bool, LabError> {
        let Some(preflight) = self.read_json::<Golden4BatchPreflight>(&self.preflight_path())?
        else {
            return Ok(false);
        };
        let plan = self
            .plan
            .as_ref()
            .ok_or_else(|| protocol_error("Golden-4 worker plan missing before preflight"))?;
        let active = self.active.as_ref().ok_or_else(|| {
            protocol_error("Golden-4 worker active batch missing before preflight")
        })?;
        validate_preflight(
            &preflight,
            &plan.value,
            &active.request,
            &active.request_sha256,
            &active.ready,
        )?;
        let sha256 = canonical_sha256(&preflight)?;
        let host_attestation = probe_host_attestation()?;
        if !attestation_unchanged(&active.ready.host_attestation, &host_attestation) {
            return Err(protocol_error(
                "Golden-4 worker host/process attestation changed before preflight Ready",
            ));
        }
        let preflight_ready = Golden4PreflightReady {
            format_version: FORMAT_VERSION,
            capture_commit: plan.value.capture_commit.clone(),
            run_challenge: plan.value.run_challenge.clone(),
            worker_id: plan.value.worker_id.clone(),
            session_id: plan.value.session_id.clone(),
            plan_sha256: plan.sha256.clone(),
            ordinal: self.next_ordinal,
            request_sha256: active.request_sha256.clone(),
            preflight_sha256: sha256.clone(),
            host_attestation,
        };
        validate_preflight_ready_shape(&preflight_ready)?;
        let preflight_ready_sha256 = canonical_sha256(&preflight_ready)?;
        self.publish_json(&self.worker_path("preflight_ready"), &preflight_ready)?;
        let active = self.active.as_mut().ok_or_else(|| {
            protocol_error("Golden-4 worker active batch missing after preflight publish")
        })?;
        active.preflight = Some((preflight, sha256));
        active.preflight_ready = Some((preflight_ready, preflight_ready_sha256));
        Ok(true)
    }

    fn accept_distributed_release(&mut self) -> Result<bool, LabError> {
        let Some(release) =
            self.read_json::<Golden4DistributedRelease>(&self.worker_path("distributed_release"))?
        else {
            return Ok(false);
        };
        let plan = self.plan.as_ref().ok_or_else(|| {
            protocol_error("Golden-4 worker plan missing before distributed release")
        })?;
        let active = self.active.as_ref().ok_or_else(|| {
            protocol_error("Golden-4 worker active batch missing before distributed release")
        })?;
        let (_, preflight_sha256) = active.preflight.as_ref().ok_or_else(|| {
            protocol_error("Golden-4 worker preflight missing before distributed release")
        })?;
        validate_distributed_release_shape(&release)?;
        if release.format_version != FORMAT_VERSION
            || release.capture_commit != plan.value.capture_commit
            || release.run_challenge != plan.value.run_challenge
            || release.worker_id != plan.value.worker_id
            || release.session_id != plan.value.session_id
            || release.plan_sha256 != plan.sha256
            || release.ordinal != self.next_ordinal
            || release.phase != "distributed"
            || release.request_sha256 != active.request_sha256
            || release.preflight_sha256 != *preflight_sha256
            || active.request.execution_order != "distributed_then_offline"
        {
            return Err(protocol_error(
                "Golden-4 distributed release is stale or cross-ordinal",
            ));
        }
        let release_sha256 = canonical_sha256(&release)?;
        let host_attestation = probe_host_attestation()?;
        if !attestation_unchanged(&active.ready.host_attestation, &host_attestation) {
            return Err(protocol_error(
                "Golden-4 worker host/process attestation changed before distributed Ready",
            ));
        }
        let ready = Golden4DistributedReady {
            format_version: FORMAT_VERSION,
            capture_commit: plan.value.capture_commit.clone(),
            run_challenge: plan.value.run_challenge.clone(),
            worker_id: plan.value.worker_id.clone(),
            session_id: plan.value.session_id.clone(),
            plan_sha256: plan.sha256.clone(),
            ordinal: self.next_ordinal,
            phase: "distributed".into(),
            request_sha256: active.request_sha256.clone(),
            preflight_sha256: preflight_sha256.clone(),
            distributed_release_sha256: release_sha256.clone(),
            host_attestation,
        };
        validate_distributed_ready_shape(&ready)?;
        let ready_sha256 = canonical_sha256(&ready)?;
        self.publish_json(&self.worker_path("distributed_ready"), &ready)?;
        let active = self.active.as_mut().ok_or_else(|| {
            protocol_error("Golden-4 worker active batch missing after distributed Ready publish")
        })?;
        active.distributed_release = Some((release, release_sha256));
        active.distributed_ready = Some((ready, ready_sha256));
        Ok(true)
    }

    fn accept_release_and_run(&mut self, cache: &ResearchTransferStore) -> Result<bool, LabError> {
        let offline_path = self.worker_path("offline");
        let Some(release) = self.read_json::<Golden4NodeRelease>(&self.worker_path("releases"))?
        else {
            return Ok(false);
        };
        let plan = self
            .plan
            .as_ref()
            .ok_or_else(|| protocol_error("Golden-4 worker plan missing before offline release"))?;
        let active = self.active.as_ref().ok_or_else(|| {
            protocol_error("Golden-4 worker active batch missing before offline release")
        })?;
        let (_, preflight_sha256) = active.preflight.as_ref().ok_or_else(|| {
            protocol_error("Golden-4 worker preflight missing before offline release")
        })?;
        validate_release(&release, &plan.value, &active.request, preflight_sha256)?;
        if release.plan_sha256 != plan.sha256 {
            return Err(protocol_error(
                "Golden-4 release substituted the reviewed plan",
            ));
        }
        let release_sha256 = canonical_sha256(&release)?;
        let attestation_before_offline = probe_host_attestation()?;
        if !attestation_unchanged(&active.ready.host_attestation, &attestation_before_offline) {
            return Err(protocol_error(
                "Golden-4 worker host/process attestation changed before offline execution",
            ));
        }
        let batch_plan = plan
            .value
            .batches
            .get(
                usize::try_from(self.next_ordinal)
                    .map_err(|_| protocol_error("Golden-4 ordinal exceeds host width"))?,
            )
            .ok_or_else(|| protocol_error("Golden-4 plan lacks the released batch"))?;
        let batch = execute_offline_batch(batch_plan, cache, plan.value.concurrency)?;
        if !duration_within_frozen_timeout(
            batch.duration_micros,
            active.request.frozen_timeout_micros,
            self.next_ordinal,
        ) {
            return Err(protocol_error(
                "Golden-4 offline duration exceeded the frozen warmup-derived cap",
            ));
        }
        let attestation_after_offline = probe_host_attestation()?;
        if !attestation_unchanged(&attestation_before_offline, &attestation_after_offline) {
            return Err(protocol_error(
                "Golden-4 worker host/process attestation changed during offline execution",
            ));
        }
        let offline = Golden4OfflineNodeResult {
            format_version: FORMAT_VERSION,
            capture_commit: plan.value.capture_commit.clone(),
            run_challenge: plan.value.run_challenge.clone(),
            worker_id: plan.value.worker_id.clone(),
            session_id: plan.value.session_id.clone(),
            plan_sha256: plan.sha256.clone(),
            ordinal: self.next_ordinal,
            request_sha256: active.request_sha256.clone(),
            preflight_sha256: preflight_sha256.clone(),
            release_sha256: release_sha256.clone(),
            duration_micros: batch.duration_micros,
            results: batch.results.clone(),
            parity_owner_id: (self.next_ordinal == 0).then(|| plan.parity_owner_id.clone()),
            parity_owner_sha256: (self.next_ordinal == 0).then(|| plan.parity_owner_sha256.clone()),
            attestation_before_offline,
            attestation_after_offline,
        };
        validate_offline_shape(&offline)?;
        let offline_sha256 = canonical_sha256(&offline)?;
        self.publish_json(&offline_path, &offline)?;
        let active = self.active.as_mut().ok_or_else(|| {
            protocol_error("Golden-4 worker active batch missing after offline result publish")
        })?;
        active.release = Some((release, release_sha256));
        active.offline = Some((offline, offline_sha256, batch));
        Ok(true)
    }

    fn accept_finalize_and_capture(&mut self) -> Result<bool, LabError> {
        let Some(finalize) =
            self.read_json::<Golden4BatchFinalize>(&self.worker_path("finalize"))?
        else {
            return Ok(false);
        };
        let plan = self
            .plan
            .as_ref()
            .ok_or_else(|| protocol_error("Golden-4 worker plan missing before finalize"))?;
        let active = self.active.as_ref().ok_or_else(|| {
            protocol_error("Golden-4 worker active batch missing before finalize")
        })?;
        let (_, preflight_sha256) = active
            .preflight
            .as_ref()
            .ok_or_else(|| protocol_error("Golden-4 worker preflight missing before finalize"))?;
        let (preflight_ready, preflight_ready_sha256) =
            active.preflight_ready.as_ref().ok_or_else(|| {
                protocol_error("Golden-4 worker preflight Ready missing before finalize")
            })?;
        let (release, release_sha256) = active
            .release
            .as_ref()
            .ok_or_else(|| protocol_error("Golden-4 worker release missing before finalize"))?;
        let (offline, offline_sha256, batch) = active.offline.as_ref().ok_or_else(|| {
            protocol_error("Golden-4 worker offline result missing before finalize")
        })?;
        validate_finalize_shape(&finalize)?;
        if finalize.format_version != FORMAT_VERSION
            || finalize.capture_commit != plan.value.capture_commit
            || finalize.run_challenge != plan.value.run_challenge
            || finalize.worker_id != plan.value.worker_id
            || finalize.session_id != plan.value.session_id
            || finalize.plan_sha256 != plan.sha256
            || finalize.ordinal != self.next_ordinal
            || finalize.request_sha256 != active.request_sha256
            || finalize.preflight_sha256 != *preflight_sha256
            || finalize.release_sha256 != *release_sha256
            || finalize.offline_result_sha256 != *offline_sha256
            || !valid_sha256(&finalize.distributed_receipt_roster_sha256)
            || release
                .distributed_receipt_roster_sha256
                .as_ref()
                .is_some_and(|value| value != &finalize.distributed_receipt_roster_sha256)
        {
            return Err(protocol_error(
                "Golden-4 finalize is stale or does not bind both completed halves",
            ));
        }
        let distributed_first = active.request.execution_order == "distributed_then_offline";
        if distributed_first != active.distributed_release.is_some()
            || distributed_first != active.distributed_ready.is_some()
        {
            return Err(protocol_error(
                "Golden-4 final capture lacks the selected distributed release handshake",
            ));
        }
        let final_attestation = probe_host_attestation()?;
        if !attestation_unchanged(&active.ready.host_attestation, &final_attestation)
            || !attestation_unchanged(&offline.attestation_before_offline, &final_attestation)
            || !attestation_unchanged(&offline.attestation_after_offline, &final_attestation)
        {
            return Err(protocol_error(
                "Golden-4 worker host/process attestation changed before final capture",
            ));
        }
        let operating_system = match self.session.platform.operating_system {
            ResearchWorkerOperatingSystem::Linux => "linux",
            ResearchWorkerOperatingSystem::Windows => "windows",
        };
        let capture = Golden4NodeCapture {
            format_version: FORMAT_VERSION,
            capture_commit: plan.value.capture_commit.clone(),
            ready_sha256: canonical_sha256(&active.ready)?,
            release_sha256: release_sha256.clone(),
            ready: active.ready.clone(),
            preflight_ready_sha256: preflight_ready_sha256.clone(),
            preflight_ready: preflight_ready.clone(),
            distributed_release_sha256: active
                .distributed_release
                .as_ref()
                .map(|(_, sha256)| sha256.clone()),
            distributed_release: active
                .distributed_release
                .as_ref()
                .map(|(release, _)| release.clone()),
            distributed_ready_sha256: active
                .distributed_ready
                .as_ref()
                .map(|(_, sha256)| sha256.clone()),
            distributed_ready: active
                .distributed_ready
                .as_ref()
                .map(|(ready, _)| ready.clone()),
            release: release.clone(),
            offline_result_sha256: offline_sha256.clone(),
            offline_result: offline.clone(),
            finalize_sha256: canonical_sha256(&finalize)?,
            finalize,
            final_attestation: final_attestation.clone(),
            node: Golden4NodeEvidence {
                worker_id: self.session.worker_id.as_str().into(),
                node_name: self.session.node_name.clone(),
                operating_system: operating_system.into(),
                architecture: "x86_64".into(),
                pointer_width: usize::BITS as u8,
                compute: "cpu".into(),
                code_git_hash: self.session.build.code_git_hash.clone(),
                cargo_lock_sha256: self.session.build.cargo_lock_sha256.clone(),
                rustc_semver: self.session.build.rustc_semver.clone(),
                feature_fingerprint: self.session.build.feature_fingerprint.clone(),
                binary_sha256: self.session.build.binary_sha256.clone(),
                concurrency: self.declaration.max_concurrent_tasks,
                host: final_attestation,
            },
            parity_owner_id: offline.parity_owner_id.clone(),
            parity_owner_sha256: offline.parity_owner_sha256.clone(),
            batches: vec![batch.clone()],
        };
        validate_capture_shape(&capture)?;
        self.publish_json(&self.capture_path(), &capture)?;
        let request_sha256 = active.request_sha256.clone();
        self.predecessor_request_sha256 = Some(request_sha256);
        self.next_ordinal = self
            .next_ordinal
            .checked_add(1)
            .ok_or_else(|| protocol_error("Golden-4 ordinal overflow"))?;
        self.active = None;
        Ok(true)
    }

    pub fn tick(
        &mut self,
        cache: &ResearchTransferStore,
        active_empty: bool,
    ) -> Result<Golden4WorkerDirective, LabError> {
        if !active_empty {
            return Ok(Golden4WorkerDirective::AllowNetwork);
        }
        if self.next_ordinal > TRIAL_COUNT as u32 {
            return Ok(Golden4WorkerDirective::AllowNetwork);
        }
        if !self.try_load_plan(cache)? {
            return Ok(Golden4WorkerDirective::AllowNetwork);
        }
        let Some(active) = self.active.as_ref() else {
            self.accept_request()?;
            return Ok(Golden4WorkerDirective::HoldNetwork);
        };
        if active.preflight.is_none() {
            self.accept_preflight()?;
            return Ok(Golden4WorkerDirective::HoldNetwork);
        }
        let distributed_first = active.request.execution_order == "distributed_then_offline";
        let offline_first = active.request.execution_order == "offline_then_distributed";
        if distributed_first && active.distributed_ready.is_none() {
            if self.accept_distributed_release()? {
                return Ok(Golden4WorkerDirective::PollNetworkNow);
            }
            return Ok(Golden4WorkerDirective::HoldNetwork);
        }
        if active.offline.is_none() {
            if !self.accept_release_and_run(cache)? {
                return Ok(if distributed_first {
                    Golden4WorkerDirective::PollNetworkNow
                } else {
                    Golden4WorkerDirective::HoldNetwork
                });
            }
            return Ok(if offline_first {
                Golden4WorkerDirective::PollNetworkNow
            } else {
                Golden4WorkerDirective::HoldNetwork
            });
        }
        if self.accept_finalize_and_capture()? {
            Ok(Golden4WorkerDirective::HoldNetwork)
        } else if offline_first {
            Ok(Golden4WorkerDirective::PollNetworkNow)
        } else {
            Ok(Golden4WorkerDirective::HoldNetwork)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(ordinal: u32, predecessor: Option<String>) -> Golden4BatchRequest {
        Golden4BatchRequest {
            format_version: FORMAT_VERSION,
            capture_commit: "a".repeat(40),
            run_challenge: "b".repeat(64),
            ordinal,
            execution_order: expected_order(ordinal).into(),
            pre_lease_graph_fingerprint: "c".repeat(64),
            operational_graph_fingerprint: "d".repeat(64),
            cold_receipt_roster_sha256: "e".repeat(64),
            predecessor_request_sha256: predecessor,
            frozen_timeout_micros: (ordinal != 0).then_some(100),
            node_bindings: ["1", "2"]
                .into_iter()
                .map(|prefix| Golden4NodeBinding {
                    worker_id: prefix.repeat(64),
                    session_id: "3".repeat(64),
                    coordinator_generation: 1,
                    plan_sha256: "4".repeat(64),
                    binary_sha256: "5".repeat(64),
                })
                .collect(),
        }
    }

    fn attestation() -> Golden4HostAttestation {
        Golden4HostAttestation {
            format_version: FORMAT_VERSION,
            host_name: "host".into(),
            operating_system: "linux".into(),
            os_release: "release".into(),
            kernel_release: "kernel".into(),
            cpu_model: "cpu".into(),
            physical_core_count: 8,
            logical_processor_count: 16,
            process_logical_cpu_affinity: vec![2, 3],
            process_physical_core_logical_cpus: Some(vec![2, 3]),
            memory_bytes: 1024,
            scaling_governor: Some("performance".into()),
            energy_performance_preference: None,
            platform_profile: None,
            windows_power_scheme_guid: None,
            probe_executable_sha256: Vec::new(),
        }
    }

    fn capture() -> Golden4NodeCapture {
        let capture_commit = "a".repeat(40);
        let run_challenge = "b".repeat(64);
        let worker_id = "c".repeat(64);
        let session_id = "d".repeat(64);
        let plan_sha256 = "e".repeat(64);
        let request_sha256 = "1".repeat(64);
        let preflight_sha256 = "2".repeat(64);
        let host = attestation();
        let ready = Golden4NodeReady {
            format_version: FORMAT_VERSION,
            capture_commit: capture_commit.clone(),
            run_challenge: run_challenge.clone(),
            worker_id: worker_id.clone(),
            session_id: session_id.clone(),
            plan_sha256: plan_sha256.clone(),
            binary_sha256: "3".repeat(64),
            ordinal: 0,
            execution_order: expected_order(0).into(),
            request_sha256: request_sha256.clone(),
            verified_cache_descriptors: 1,
            host_attestation: host.clone(),
        };
        let preflight_ready = Golden4PreflightReady {
            format_version: FORMAT_VERSION,
            capture_commit: capture_commit.clone(),
            run_challenge: run_challenge.clone(),
            worker_id: worker_id.clone(),
            session_id: session_id.clone(),
            plan_sha256: plan_sha256.clone(),
            ordinal: 0,
            request_sha256: request_sha256.clone(),
            preflight_sha256: preflight_sha256.clone(),
            host_attestation: host.clone(),
        };
        let release = Golden4NodeRelease {
            format_version: FORMAT_VERSION,
            capture_commit: capture_commit.clone(),
            run_challenge: run_challenge.clone(),
            worker_id: worker_id.clone(),
            session_id: session_id.clone(),
            plan_sha256: plan_sha256.clone(),
            ordinal: 0,
            execution_order: expected_order(0).into(),
            phase: "offline".into(),
            preflight_sha256: preflight_sha256.clone(),
            frozen_timeout_micros: None,
            distributed_receipt_roster_sha256: None,
        };
        let release_sha256 = canonical_sha256(&release).unwrap();
        let result = Golden4OfflineResult {
            ordinal: 0,
            semantic_owner_id: "4".repeat(64),
            semantic_owner_sha256: "5".repeat(64),
            result_payload: ResearchTransferBlobDescriptor {
                format_version: FORMAT_VERSION,
                sha256: "5".repeat(64),
                byte_len: 1,
                media_type: ResearchTransferMediaType::MineDiscoveryResult,
            },
        };
        let offline = Golden4OfflineNodeResult {
            format_version: FORMAT_VERSION,
            capture_commit: capture_commit.clone(),
            run_challenge: run_challenge.clone(),
            worker_id: worker_id.clone(),
            session_id: session_id.clone(),
            plan_sha256: plan_sha256.clone(),
            ordinal: 0,
            request_sha256: request_sha256.clone(),
            preflight_sha256: preflight_sha256.clone(),
            release_sha256: release_sha256.clone(),
            duration_micros: 1,
            results: vec![result.clone()],
            parity_owner_id: Some(result.semantic_owner_id.clone()),
            parity_owner_sha256: Some(result.semantic_owner_sha256.clone()),
            attestation_before_offline: host.clone(),
            attestation_after_offline: host.clone(),
        };
        let offline_sha256 = canonical_sha256(&offline).unwrap();
        let finalize = Golden4BatchFinalize {
            format_version: FORMAT_VERSION,
            capture_commit: capture_commit.clone(),
            run_challenge: run_challenge.clone(),
            worker_id: worker_id.clone(),
            session_id: session_id.clone(),
            plan_sha256: plan_sha256.clone(),
            ordinal: 0,
            request_sha256: request_sha256.clone(),
            preflight_sha256: preflight_sha256.clone(),
            release_sha256: release_sha256.clone(),
            offline_result_sha256: offline_sha256.clone(),
            distributed_receipt_roster_sha256: "6".repeat(64),
        };
        Golden4NodeCapture {
            format_version: FORMAT_VERSION,
            capture_commit: capture_commit.clone(),
            ready_sha256: canonical_sha256(&ready).unwrap(),
            release_sha256,
            ready: ready.clone(),
            preflight_ready_sha256: canonical_sha256(&preflight_ready).unwrap(),
            preflight_ready,
            distributed_release_sha256: None,
            distributed_release: None,
            distributed_ready_sha256: None,
            distributed_ready: None,
            release,
            offline_result_sha256: offline_sha256,
            offline_result: offline,
            finalize_sha256: canonical_sha256(&finalize).unwrap(),
            finalize,
            final_attestation: host.clone(),
            node: Golden4NodeEvidence {
                worker_id,
                node_name: "node".into(),
                operating_system: "linux".into(),
                architecture: "x86_64".into(),
                pointer_width: 64,
                compute: "cpu".into(),
                code_git_hash: capture_commit,
                cargo_lock_sha256: "7".repeat(64),
                rustc_semver: "rustc 1.97.1".into(),
                feature_fingerprint: "8".repeat(64),
                binary_sha256: ready.binary_sha256,
                concurrency: 1,
                host: host.clone(),
            },
            parity_owner_id: Some(result.semantic_owner_id.clone()),
            parity_owner_sha256: Some(result.semantic_owner_sha256.clone()),
            batches: vec![Golden4OfflineBatchEvidence {
                ordinal: 0,
                duration_micros: 1,
                results: vec![result],
            }],
        }
    }

    #[test]
    fn golden4_request_chain_rejects_replay_and_cross_ordinal() {
        let predecessor = "f".repeat(64);
        let value = request(1, Some(predecessor.clone()));
        assert!(request_position_matches(&value, 1, Some(&predecessor)));
        assert!(!request_position_matches(&value, 2, Some(&predecessor)));
        assert!(!request_position_matches(&value, 1, None));
        let replayed_at_zero = request(0, Some(predecessor));
        assert!(!request_position_matches(&replayed_at_zero, 0, None));
    }

    #[test]
    fn golden4_same_worker_binding_rejects_executable_substitution() {
        let binding = Golden4NodeBinding {
            worker_id: "1".repeat(64),
            session_id: "2".repeat(64),
            coordinator_generation: 7,
            plan_sha256: "3".repeat(64),
            binary_sha256: "4".repeat(64),
        };
        assert!(worker_binding_matches(
            &binding,
            &"1".repeat(64),
            &"2".repeat(64),
            7,
            &"3".repeat(64),
            &"4".repeat(64),
        ));
        assert!(!worker_binding_matches(
            &binding,
            &"1".repeat(64),
            &"2".repeat(64),
            7,
            &"3".repeat(64),
            &"5".repeat(64),
        ));
    }

    #[test]
    fn golden4_frozen_timeout_includes_exact_boundary_only() {
        assert!(duration_within_frozen_timeout(99, Some(100), 1));
        assert!(duration_within_frozen_timeout(100, Some(100), 1));
        assert!(!duration_within_frozen_timeout(101, Some(100), 1));
        assert!(!duration_within_frozen_timeout(99, None, 1));
        assert!(duration_within_frozen_timeout(1, None, 0));
        assert!(!duration_within_frozen_timeout(1, Some(100), 0));
    }

    #[test]
    fn golden4_outer_benchmark_ordinals_are_distinct_from_one_task_envelope_ordinals() {
        assert_eq!(
            (0..16)
                .map(|index| expected_node_benchmark_ordinal(
                    ResearchWorkerOperatingSystem::Linux,
                    index
                ))
                .collect::<Option<Vec<_>>>(),
            Some((0..32).step_by(2).collect())
        );
        assert_eq!(
            (0..16)
                .map(|index| expected_node_benchmark_ordinal(
                    ResearchWorkerOperatingSystem::Windows,
                    index
                ))
                .collect::<Option<Vec<_>>>(),
            Some((1..32).step_by(2).collect())
        );
    }

    #[test]
    fn golden4_attestation_substitution_is_rejected() {
        let expected = attestation();
        assert!(attestation_unchanged(&expected, &expected));
        let mut substituted = expected.clone();
        substituted.process_logical_cpu_affinity = vec![4, 5];
        assert!(!attestation_unchanged(&expected, &substituted));
        let mut substituted = expected.clone();
        substituted.probe_executable_sha256 = vec!["a".repeat(64)];
        assert!(!attestation_unchanged(&expected, &substituted));
    }

    #[test]
    fn golden4_artifact_caps_and_request_shape_are_enforced_before_acceptance() {
        let value = request(0, None);
        let bytes = serde_json::to_vec(&value).unwrap();
        validate_golden4_control_artifact("authority_request", &bytes).unwrap();

        let mut wrong_order = value.clone();
        wrong_order.execution_order = "node_parallel".into();
        assert!(
            validate_golden4_control_artifact(
                "authority_request",
                &serde_json::to_vec(&wrong_order).unwrap(),
            )
            .is_err()
        );

        let mut oversized = value;
        oversized
            .node_bindings
            .push(oversized.node_bindings[0].clone());
        assert!(
            validate_golden4_control_artifact(
                "authority_request",
                &serde_json::to_vec(&oversized).unwrap(),
            )
            .is_err()
        );

        let nonpayload = format!("{{\"items\":[{}]}}", vec!["0"; 4097].join(","));
        assert!(bounded_json_preflight(nonpayload.as_bytes()).is_err());
        let payload = format!("{{\"payload_bytes\":[{}]}}", vec!["0"; 4097].join(","));
        bounded_json_preflight(payload.as_bytes()).unwrap();
    }

    #[cfg(not(windows))]
    #[test]
    fn golden4_runtime_control_read_applies_bounded_preflight_before_decode() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("oversized-array.json");
        let nonpayload = format!("{{\"items\":[{}]}}", vec!["0"; 4097].join(","));
        fs::write(&path, nonpayload).unwrap();
        let result: Result<Option<serde_json::Value>, LabError> = read_canonical_json(&path);
        assert!(result.unwrap_err().to_string().contains("schema-local cap"));
    }

    #[cfg(unix)]
    #[test]
    fn golden4_worker_startup_rejects_the_first_stale_output_entry() {
        use std::os::unix::fs::PermissionsExt;

        let root = tempfile::tempdir().unwrap();
        fs::set_permissions(root.path(), fs::Permissions::from_mode(0o700)).unwrap();
        prepare_control_root(root.path()).unwrap();
        fs::write(root.path().join("ready/stale.json"), b"{}").unwrap();
        let error = prepare_control_root(root.path()).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("must be empty at worker startup")
        );
    }

    #[test]
    fn golden4_capture_nested_metadata_conflicts_are_rejected() {
        let value = capture();
        validate_capture_shape(&value).unwrap();
        let bytes = serde_json::to_vec(&value).unwrap();
        let metadata = validate_golden4_control_artifact("capture", &bytes).unwrap();
        assert_eq!(metadata.operating_system.as_deref(), Some("linux"));

        let mut conflicting = value;
        conflicting.finalize.session_id = "f".repeat(64);
        conflicting.finalize_sha256 = canonical_sha256(&conflicting.finalize).unwrap();
        assert!(validate_capture_shape(&conflicting).is_err());
    }

    #[cfg(not(windows))]
    #[test]
    fn golden4_immutable_publication_hides_partial_and_rejects_replace() {
        let directory = tempfile::tempdir().unwrap();
        let final_path = directory.path().join("capture.json");
        fs::write(directory.path().join(".golden4-stale.part"), b"{").unwrap();
        assert!(!final_path.exists());
        let value = BTreeMap::from([("format_version".to_string(), FORMAT_VERSION)]);
        publish_immutable_json(&final_path, &value).unwrap();
        assert_eq!(
            read_canonical_json(&final_path).unwrap(),
            Some(value.clone())
        );
        assert!(
            publish_immutable_json(&final_path, &BTreeMap::from([("other".to_string(), 2)]),)
                .is_err()
        );
        assert_eq!(read_canonical_json(&final_path).unwrap(), Some(value));
    }

    #[test]
    fn golden4_windows_power_guid_parser_accepts_localized_byte_encodings() {
        let guid = "381b4222-f694-41f0-9685-ff5bb260df2e";
        let ascii = format!("localized label: {guid}\r\n").into_bytes();
        assert_eq!(power_scheme_guid_from_bytes(&ascii).unwrap(), guid);
        let utf16le = format!("localized label: {guid}\r\n")
            .encode_utf16()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>();
        assert_eq!(power_scheme_guid_from_bytes(&utf16le).unwrap(), guid);
    }
}

#[cfg(windows)]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WindowsProbe {
    os_release: String,
    kernel_release: String,
    cpu_models: Vec<String>,
    physical_core_count: u32,
    logical_processor_count: u32,
    affinity_mask: String,
}

#[cfg(windows)]
fn bounded_command(mut command: std::process::Command, label: &str) -> Result<Vec<u8>, LabError> {
    use std::process::Stdio;

    fn read_bounded<R: Read>(reader: R) -> Result<Vec<u8>, std::io::Error> {
        let mut bytes = Vec::new();
        reader.take(MAX_PROBE_BYTES + 1).read_to_end(&mut bytes)?;
        if bytes.len() as u64 > MAX_PROBE_BYTES {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "probe output exceeds the Golden-4 control cap",
            ));
        }
        Ok(bytes)
    }

    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command
        .spawn()
        .map_err(|error| protocol_error(format!("Golden-4 {label} launch failed: {error}")))?;
    let Some(stdout) = child.stdout.take() else {
        let kill = child.kill();
        let wait = child.wait();
        return Err(protocol_error(format!(
            "Golden-4 {label} stdout pipe is absent; kill={kill:?}; wait={wait:?}"
        )));
    };
    let Some(stderr) = child.stderr.take() else {
        let kill = child.kill();
        let wait = child.wait();
        return Err(protocol_error(format!(
            "Golden-4 {label} stderr pipe is absent; kill={kill:?}; wait={wait:?}"
        )));
    };
    let (stdout_sender, stdout_receiver) = std::sync::mpsc::sync_channel(1);
    let (stderr_sender, stderr_receiver) = std::sync::mpsc::sync_channel(1);
    std::thread::spawn(move || {
        let _ = stdout_sender.send(read_bounded(stdout));
    });
    std::thread::spawn(move || {
        let _ = stderr_sender.send(read_bounded(stderr));
    });
    let started = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if started.elapsed() < std::time::Duration::from_secs(30) => {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            Ok(None) => {
                let kill = child.kill();
                let wait = child.wait();
                return Err(protocol_error(format!(
                    "Golden-4 {label} timed out after 30 seconds; kill={kill:?}; wait={wait:?}"
                )));
            }
            Err(error) => {
                let kill = child.kill();
                let wait = child.wait();
                return Err(protocol_error(format!(
                    "Golden-4 {label} status failed: {error}; kill={kill:?}; wait={wait:?}"
                )));
            }
        }
    };
    let remaining = std::time::Duration::from_secs(30).saturating_sub(started.elapsed());
    let stdout = stdout_receiver
        .recv_timeout(remaining)
        .map_err(|error| {
            protocol_error(format!("Golden-4 {label} stdout reader timed out: {error}"))
        })?
        .map_err(|error| protocol_error(format!("Golden-4 {label} stdout failed: {error}")))?;
    let remaining = std::time::Duration::from_secs(30).saturating_sub(started.elapsed());
    let stderr = stderr_receiver
        .recv_timeout(remaining)
        .map_err(|error| {
            protocol_error(format!("Golden-4 {label} stderr reader timed out: {error}"))
        })?
        .map_err(|error| protocol_error(format!("Golden-4 {label} stderr failed: {error}")))?;
    if !status.success() || stdout.is_empty() {
        return Err(protocol_error(format!(
            "Golden-4 {label} failed or returned empty output (stderr bytes: {})",
            stderr.len()
        )));
    }
    Ok(stdout)
}

#[cfg(windows)]
fn executable_sha256(path: &Path) -> Result<String, LabError> {
    let mut file = fs::File::open(path).map_err(|error| {
        protocol_error(format!(
            "Golden-4 probe executable open failed at {}: {error}",
            path.display()
        ))
    })?;
    let mut digest = Sha256::new();
    let mut buffer = [0_u8; 65_536];
    loop {
        let read = file.read(&mut buffer).map_err(|error| {
            protocol_error(format!("Golden-4 probe executable read failed: {error}"))
        })?;
        if read == 0 {
            break;
        }
        digest.update(&buffer[..read]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

#[cfg(any(windows, test))]
fn power_scheme_guid_from_bytes(bytes: &[u8]) -> Result<String, LabError> {
    fn is_guid(value: &[u8]) -> bool {
        value.len() == 36
            && value.iter().copied().enumerate().all(|(index, byte)| {
                if matches!(index, 8 | 13 | 18 | 23) {
                    byte == b'-'
                } else {
                    byte.is_ascii_hexdigit()
                }
            })
    }

    let mut candidates = BTreeSet::new();
    for value in bytes.windows(36).filter(|value| is_guid(value)) {
        if let Ok(text) = std::str::from_utf8(value) {
            candidates.insert(text.to_ascii_lowercase());
        }
    }
    for value in bytes.windows(72) {
        let little_endian = (0..36)
            .all(|index| value[index * 2 + 1] == 0)
            .then(|| (0..36).map(|index| value[index * 2]).collect::<Vec<_>>())
            .filter(|candidate| is_guid(candidate));
        if let Some(candidate) = little_endian
            && let Ok(text) = String::from_utf8(candidate)
        {
            candidates.insert(text.to_ascii_lowercase());
        }
        let big_endian = (0..36)
            .all(|index| value[index * 2] == 0)
            .then(|| {
                (0..36)
                    .map(|index| value[index * 2 + 1])
                    .collect::<Vec<_>>()
            })
            .filter(|candidate| is_guid(candidate));
        if let Some(candidate) = big_endian
            && let Ok(text) = String::from_utf8(candidate)
        {
            candidates.insert(text.to_ascii_lowercase());
        }
    }
    if candidates.len() != 1 {
        return Err(protocol_error(
            "Windows active power scheme did not yield exactly one GUID",
        ));
    }
    candidates
        .into_iter()
        .next()
        .ok_or_else(|| protocol_error("Windows active power scheme did not yield a GUID"))
}

#[cfg(windows)]
fn windows_power_scheme(system: &Path) -> Result<String, LabError> {
    let mut command = std::process::Command::new(system.join("powercfg.exe"));
    command.arg("/GETACTIVESCHEME");
    let output = bounded_command(command, "Windows power-scheme probe")?;
    power_scheme_guid_from_bytes(&output)
}

#[cfg(windows)]
pub fn probe_host_attestation() -> Result<Golden4HostAttestation, LabError> {
    let system = PathBuf::from(
        winsafe::GetSystemDirectory()
            .map_err(|error| protocol_error(format!("GetSystemDirectory failed: {error}")))?,
    );
    let powershell = system
        .parent()
        .ok_or_else(|| protocol_error("Windows system directory has no parent"))?
        .join("System32")
        .join("WindowsPowerShell")
        .join("v1.0")
        .join("powershell.exe");
    let powercfg = system.join("powercfg.exe");
    if !powershell.is_absolute() || !powershell.is_file() {
        return Err(protocol_error(
            "Golden-4 cannot resolve the system PowerShell executable",
        ));
    }
    let script = format!(
        "$ErrorActionPreference='Stop';$utf8=New-Object System.Text.UTF8Encoding($false);\
         [Console]::OutputEncoding=$utf8;$OutputEncoding=$utf8;\
         $os=Get-CimInstance Win32_OperatingSystem;\
         $cpu=@(Get-CimInstance Win32_Processor);$p=Get-Process -Id {};\
         [ordered]@{{os_release=$os.Caption;kernel_release=$os.Version;\
         cpu_models=@($cpu|ForEach-Object{{$_.Name}});\
         physical_core_count=[uint32](($cpu|Measure-Object NumberOfCores -Sum).Sum);\
         logical_processor_count=[uint32](($cpu|Measure-Object NumberOfLogicalProcessors -Sum).Sum);\
         affinity_mask=$p.ProcessorAffinity.ToInt64().ToString('x')}}|ConvertTo-Json -Compress",
        std::process::id()
    );
    let output = bounded_command(
        {
            let mut command = std::process::Command::new(&powershell);
            command.args([
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-Command",
                &script,
            ]);
            command
        },
        "Windows host probe",
    )?;
    let probe: WindowsProbe = serde_json::from_slice(&output)
        .map_err(|error| protocol_error(format!("Windows host probe JSON failed: {error}")))?;
    if probe.cpu_models.is_empty()
        || probe.physical_core_count == 0
        || probe.logical_processor_count == 0
        || probe.logical_processor_count > usize::BITS
    {
        return Err(protocol_error(
            "Windows host probe returned unsupported topology",
        ));
    }
    let models = probe
        .cpu_models
        .into_iter()
        .map(|model| nonempty(model, "CPU model"))
        .collect::<Result<BTreeSet<_>, _>>()?;
    if models.len() != 1 {
        return Err(protocol_error(
            "Golden-4 Windows CPU model is heterogeneous",
        ));
    }
    let affinity_mask = usize::from_str_radix(&probe.affinity_mask, 16)
        .map_err(|_| protocol_error("Windows process affinity mask is invalid"))?;
    let affinity = (0..usize::BITS)
        .filter(|bit| affinity_mask & (1_usize << bit) != 0)
        .map(|bit| {
            u16::try_from(bit)
                .map_err(|_| protocol_error("Windows process affinity CPU index exceeds u16"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if affinity.is_empty()
        || affinity
            .iter()
            .any(|cpu| u32::from(*cpu) >= probe.logical_processor_count)
    {
        return Err(protocol_error(
            "Windows process affinity is empty or outside the probed topology",
        ));
    }
    let memory = winsafe::GlobalMemoryStatusEx()
        .map_err(|error| protocol_error(format!("GlobalMemoryStatusEx failed: {error}")))?;
    if memory.ullTotalPhys == 0 {
        return Err(protocol_error("Windows physical memory is zero"));
    }
    let cpu_model = models
        .into_iter()
        .next()
        .ok_or_else(|| protocol_error("Golden-4 Windows CPU model is missing"))?;
    Ok(Golden4HostAttestation {
        format_version: FORMAT_VERSION,
        host_name: nonempty(
            winsafe::GetComputerName()
                .map_err(|error| protocol_error(format!("GetComputerName failed: {error}")))?,
            "hostname",
        )?,
        operating_system: "windows".into(),
        os_release: nonempty(probe.os_release, "OS release")?,
        kernel_release: nonempty(probe.kernel_release, "kernel release")?,
        cpu_model,
        physical_core_count: probe.physical_core_count,
        logical_processor_count: probe.logical_processor_count,
        process_logical_cpu_affinity: affinity,
        process_physical_core_logical_cpus: None,
        memory_bytes: memory.ullTotalPhys,
        scaling_governor: None,
        energy_performance_preference: None,
        platform_profile: None,
        windows_power_scheme_guid: Some(windows_power_scheme(&system)?),
        probe_executable_sha256: {
            let mut values = vec![
                executable_sha256(&powershell)?,
                executable_sha256(&powercfg)?,
            ];
            values.sort_unstable();
            values
        },
    })
}

#[cfg(not(any(target_os = "linux", windows)))]
pub fn probe_host_attestation() -> Result<Golden4HostAttestation, LabError> {
    Err(protocol_error(
        "Golden-4 host attestation supports only Linux and Windows",
    ))
}
