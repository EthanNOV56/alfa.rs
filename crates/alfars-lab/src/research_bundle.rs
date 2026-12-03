//! Durable Linux/CPU research-bundle carriers and transport orchestration.
//!
//! Persistence owns opaque durable bytes. Lab owns the typed Strat/Opt/T3
//! closure and the canonical bundle projection (lab-surface I-88..I-90;
//! lab-orchestration A-31).

use std::borrow::Cow;
use std::cmp::Ordering;
use std::fmt;
use std::path::Path;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};

use alfars_book::OptRunId;
use alfars_core::resource::{AllocationLedger, FixedNodeProbe};
use alfars_executor::{AccountBacktestId, AccountBacktestRecord};
use alfars_persistence::checkpoint::CheckpointBatchEntry;
use alfars_persistence::{Checkpoint, PersistenceError};
use alfars_strat::StratRecord;

use super::{AlfarsLab, LabError, OptRunRecord};

pub const RESEARCH_BUNDLE_FORMAT: &str = "alfars-research-bundle";
pub const RESEARCH_BUNDLE_FORMAT_VERSION: u16 = 1;
pub const RESEARCH_BUNDLE_MEDIA_TYPE: &str = "application/vnd.alfars.research-bundle.v1+zip";
pub const RESEARCH_BUNDLE_ID_PREFIX: &str = "rb1-";
const RESEARCH_BUNDLE_IMPORT_FORMAT: &str = "alfars-research-bundle-import";
const RESEARCH_BUNDLE_IMPORT_VERSION: u16 = 1;
const RESEARCH_BUNDLE_ID_DOMAIN: &[u8] = b"alfars.research-bundle.identity.v1\0";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchBundleLimits {
    pub max_roots: usize,
    pub max_entries: usize,
    pub max_edges: usize,
    pub max_code_hashes: usize,
    pub max_depth: usize,
    pub max_name_bytes: usize,
    pub max_manifest_bytes: u64,
    pub max_blob_bytes: u64,
    pub max_archive_bytes: u64,
    pub max_payload_bytes: u64,
    pub max_task_allocation_bytes: usize,
}

impl ResearchBundleLimits {
    pub fn validate(&self) -> Result<(), ResearchBundleError> {
        let usize_limits = [
            ("max_roots", self.max_roots),
            ("max_entries", self.max_entries),
            ("max_edges", self.max_edges),
            ("max_code_hashes", self.max_code_hashes),
            ("max_depth", self.max_depth),
            ("max_name_bytes", self.max_name_bytes),
            ("max_task_allocation_bytes", self.max_task_allocation_bytes),
        ];
        if let Some((name, _)) = usize_limits.into_iter().find(|(_, value)| *value == 0) {
            return Err(ResearchBundleError::InvalidRequest {
                detail: format!("{name} must be positive"),
            });
        }
        let byte_limits = [
            ("max_manifest_bytes", self.max_manifest_bytes),
            ("max_blob_bytes", self.max_blob_bytes),
            ("max_archive_bytes", self.max_archive_bytes),
            ("max_payload_bytes", self.max_payload_bytes),
        ];
        if let Some((name, _)) = byte_limits.into_iter().find(|(_, value)| *value == 0) {
            return Err(ResearchBundleError::InvalidRequest {
                detail: format!("{name} must be positive"),
            });
        }
        if self.max_roots > self.max_entries {
            return Err(ResearchBundleError::InvalidRequest {
                detail: "max_roots cannot exceed max_entries".into(),
            });
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ResearchBundleRoot {
    StratRun { fingerprint: String },
    OptRun { id: OptRunId },
    AccountBacktest { id: AccountBacktestId },
}

impl ResearchBundleRoot {
    pub fn from_strat(value: &StratRecord) -> Self {
        Self::StratRun {
            fingerprint: value.deterministic_fingerprint.clone(),
        }
    }

    pub fn from_opt(value: &OptRunRecord) -> Self {
        Self::OptRun {
            id: value.id().clone(),
        }
    }

    pub fn from_account_backtest(value: &AccountBacktestRecord) -> Self {
        Self::AccountBacktest {
            id: value.id().clone(),
        }
    }

    fn sort_key(&self) -> (u8, &str) {
        match self {
            Self::StratRun { fingerprint } => (0, fingerprint),
            Self::OptRun { id } => (1, id.as_str()),
            Self::AccountBacktest { id } => (2, id.as_str()),
        }
    }
}

impl PartialOrd for ResearchBundleRoot {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ResearchBundleRoot {
    fn cmp(&self, other: &Self) -> Ordering {
        self.sort_key().cmp(&other.sort_key())
    }
}

#[derive(Clone, Debug, PartialEq)]
// CR-091 freezes these three unboxed public variants exactly. Boxing only the
// largest record would change the Rust API and its cross-language projection.
#[allow(clippy::large_enum_variant)]
pub enum ResearchBundleRootRecord {
    StratRun(StratRecord),
    OptRun(OptRunRecord),
    AccountBacktest(AccountBacktestRecord),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchBundleOperatingSystem {
    Linux,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchBundleArchitecture {
    X86_64,
    Aarch64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchBundleExecutionTarget {
    Cpu,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchBundleEndianness {
    Little,
    Big,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchBundleComposition {
    ComposedIndependentEvidence,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchBundleProducer {
    pub operating_system: ResearchBundleOperatingSystem,
    pub architecture: ResearchBundleArchitecture,
    pub execution_target: ResearchBundleExecutionTarget,
    pub pointer_width_bits: u16,
    pub endianness: ResearchBundleEndianness,
}

impl ResearchBundleProducer {
    pub fn current() -> Result<Self, ResearchBundleError> {
        if !cfg!(target_os = "linux") {
            return Err(ResearchBundleError::PlatformIncompatible {
                found: std::env::consts::OS.into(),
            });
        }
        let architecture = if cfg!(target_arch = "x86_64") {
            ResearchBundleArchitecture::X86_64
        } else if cfg!(target_arch = "aarch64") {
            ResearchBundleArchitecture::Aarch64
        } else {
            return Err(ResearchBundleError::PlatformIncompatible {
                found: std::env::consts::ARCH.into(),
            });
        };
        let pointer_width_bits = u16::try_from(std::mem::size_of::<usize>() * 8).map_err(|_| {
            ResearchBundleError::PlatformIncompatible {
                found: "unsupported pointer width".into(),
            }
        })?;
        let endianness = if cfg!(target_endian = "little") {
            ResearchBundleEndianness::Little
        } else {
            ResearchBundleEndianness::Big
        };
        Ok(Self {
            operating_system: ResearchBundleOperatingSystem::Linux,
            architecture,
            execution_target: ResearchBundleExecutionTarget::Cpu,
            pointer_width_bits,
            endianness,
        })
    }

    pub fn validate_current(&self) -> Result<(), ResearchBundleError> {
        let expected = Self::current()?;
        if self == &expected {
            Ok(())
        } else {
            Err(ResearchBundleError::PlatformIncompatible {
                found: format!(
                    "{:?}/{:?}/{}-bit/{:?}",
                    self.operating_system,
                    self.architecture,
                    self.pointer_width_bits,
                    self.endianness
                ),
            })
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchBundleOwnerKind {
    StratRun,
    StratInput,
    StratCommonLabel,
    StratComparison,
    StratReference,
    StratModel,
    OptRun,
    OptAccountSource,
    OptPreparation,
    OptProblem,
    OptWeight,
    OptSolveEvidence,
    OptComparison,
    OptBook,
    AccountBacktest,
    AccountBacktestRequest,
    AccountMarket,
    AccountRules,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResearchBundleOwnerCodec {
    StratRunRawJsonV1,
    StratInputRawJsonV1,
    StratCommonLabelRawJsonV1,
    StratComparisonRawJsonV1,
    StratReferenceRawJsonV1,
    StratModelRawJsonV1,
    OptRunV1,
    OptAccountSourceV1,
    OptPreparationV1,
    OptProblemV1,
    OptWeightV1,
    OptSolveEvidenceV1,
    OptComparisonV1,
    OptBookV1,
    AccountBacktestV1,
    AccountBacktestRequestV1,
    AccountMarketV2,
    AccountRulesV1,
}

impl ResearchBundleOwnerCodec {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::StratRunRawJsonV1 => "alfars-strat-run-raw-json-v1",
            Self::StratInputRawJsonV1 => "alfars-strat-input-raw-json-v1",
            Self::StratCommonLabelRawJsonV1 => "alfars-strat-common-label-raw-json-v1",
            Self::StratComparisonRawJsonV1 => "alfars-strat-comparison-raw-json-v1",
            Self::StratReferenceRawJsonV1 => "alfars-strat-reference-raw-json-v1",
            Self::StratModelRawJsonV1 => "alfars-strat-model-raw-json-v1",
            Self::OptRunV1 => "alfars-opt-run-v1",
            Self::OptAccountSourceV1 => "alfars-opt-account-source-v1",
            Self::OptPreparationV1 => "alfars-opt-preparation-v1",
            Self::OptProblemV1 => "alfars-opt-problem-v1",
            Self::OptWeightV1 => "alfars-opt-weight-v1",
            Self::OptSolveEvidenceV1 => "alfars-opt-solve-evidence-v1",
            Self::OptComparisonV1 => "alfars-opt-comparison-v1",
            Self::OptBookV1 => "alfars-opt-book-v1",
            Self::AccountBacktestV1 => "alfars-account-backtest-v1",
            Self::AccountBacktestRequestV1 => "alfars-account-backtest-request-v1",
            Self::AccountMarketV2 => "alfars-account-market-v2",
            Self::AccountRulesV1 => "alfars-account-rules-v1",
        }
    }

    fn parse(value: &str) -> Option<Self> {
        Some(match value {
            "alfars-strat-run-raw-json-v1" => Self::StratRunRawJsonV1,
            "alfars-strat-input-raw-json-v1" => Self::StratInputRawJsonV1,
            "alfars-strat-common-label-raw-json-v1" => Self::StratCommonLabelRawJsonV1,
            "alfars-strat-comparison-raw-json-v1" => Self::StratComparisonRawJsonV1,
            "alfars-strat-reference-raw-json-v1" => Self::StratReferenceRawJsonV1,
            "alfars-strat-model-raw-json-v1" => Self::StratModelRawJsonV1,
            "alfars-opt-run-v1" => Self::OptRunV1,
            "alfars-opt-account-source-v1" => Self::OptAccountSourceV1,
            "alfars-opt-preparation-v1" => Self::OptPreparationV1,
            "alfars-opt-problem-v1" => Self::OptProblemV1,
            "alfars-opt-weight-v1" => Self::OptWeightV1,
            "alfars-opt-solve-evidence-v1" => Self::OptSolveEvidenceV1,
            "alfars-opt-comparison-v1" => Self::OptComparisonV1,
            "alfars-opt-book-v1" => Self::OptBookV1,
            "alfars-account-backtest-v1" => Self::AccountBacktestV1,
            "alfars-account-backtest-request-v1" => Self::AccountBacktestRequestV1,
            "alfars-account-market-v2" => Self::AccountMarketV2,
            "alfars-account-rules-v1" => Self::AccountRulesV1,
            _ => return None,
        })
    }
}

impl Serialize for ResearchBundleOwnerCodec {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for ResearchBundleOwnerCodec {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        Self::parse(&value).ok_or_else(|| serde::de::Error::custom("unsupported owner codec"))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchBundleOwnerDescriptor {
    pub kind: ResearchBundleOwnerKind,
    pub id: String,
    pub key: String,
    pub codec: ResearchBundleOwnerCodec,
    pub version: u16,
    pub size: u64,
    pub sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchBundleEdgeRole {
    StratInput,
    StratCommonLabel,
    StratComparison,
    StratReference,
    StratModel,
    StratResearchScope,
    StratFactorRelease,
    StratFactorEvaluation,
    StratFactorValue,
    StratFactorValueContent,
    StratFactorPerformance,
    StratFactorValueFingerprint,
    StratStrictBindingFingerprint,
    OptPreparation,
    OptStrat,
    OptUniverse,
    OptMembership,
    OptBenchmark,
    OptReturns,
    OptCovariance,
    OptStyles,
    OptProblem,
    OptWeight,
    OptSolveEvidence,
    OptComparison,
    OptBook,
    OptStyleRelease,
    OptStyleValue,
    OptStyleValueContent,
    OptStyleValueFingerprint,
    OptPreviousRun,
    OptAccountSource,
    T3Request,
    T3Market,
    T3Rules,
    T3OptRun,
    T3Book,
    T3WeightArtifact,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ResearchBundleEdgeTarget {
    Checkpoint {
        key: String,
    },
    External {
        id: String,
        codec: String,
        fingerprint: String,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchBundleEdge {
    pub from_key: String,
    pub ordinal: u32,
    pub role: ResearchBundleEdgeRole,
    pub target: ResearchBundleEdgeTarget,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResearchBundleCodeHashRole {
    StratTrainingProducer,
    StratModelProducer,
    StratModelCodeCommit,
    OptSolverProducer,
    AccountBacktestProducer,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchBundleCodeHash {
    pub owner_key: String,
    pub ordinal: u32,
    pub role: ResearchBundleCodeHashRole,
    pub value: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResearchBundleManifest {
    pub format: String,
    pub format_version: u16,
    pub media_type: String,
    pub composition: ResearchBundleComposition,
    pub producer: ResearchBundleProducer,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub roots: Vec<ResearchBundleRoot>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub owners: Vec<ResearchBundleOwnerDescriptor>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub edges: Vec<ResearchBundleEdge>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub code_hashes: Vec<ResearchBundleCodeHash>,
    pub blob_count: u64,
    pub payload_bytes: u64,
    pub bundle_id: String,
}

#[derive(Serialize)]
struct ResearchBundleIdentity<'a> {
    format: &'a str,
    format_version: u16,
    media_type: &'a str,
    composition: &'a ResearchBundleComposition,
    producer: &'a ResearchBundleProducer,
    roots: &'a [ResearchBundleRoot],
    owners: &'a [ResearchBundleOwnerDescriptor],
    edges: &'a [ResearchBundleEdge],
    code_hashes: &'a [ResearchBundleCodeHash],
    blob_count: u64,
    payload_bytes: u64,
}

impl<'a> From<&'a ResearchBundleManifest> for ResearchBundleIdentity<'a> {
    fn from(value: &'a ResearchBundleManifest) -> Self {
        Self {
            format: &value.format,
            format_version: value.format_version,
            media_type: &value.media_type,
            composition: &value.composition,
            producer: &value.producer,
            roots: &value.roots,
            owners: &value.owners,
            edges: &value.edges,
            code_hashes: &value.code_hashes,
            blob_count: value.blob_count,
            payload_bytes: value.payload_bytes,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ResearchBundleImportMarker {
    format: String,
    version: u16,
    manifest_sha256: String,
    manifest: ResearchBundleManifest,
}

#[derive(Serialize)]
struct ResearchBundleImportMarkerRef<'a> {
    format: &'a str,
    version: u16,
    manifest_sha256: &'a str,
    manifest: &'a ResearchBundleManifest,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ResearchBundleOwnerSpec {
    kind: ResearchBundleOwnerKind,
    id: String,
    key: String,
    codec: ResearchBundleOwnerCodec,
}

#[derive(Debug)]
struct DerivedResearchBundleGraph {
    owners: Vec<ResearchBundleOwnerSpec>,
    edges: Vec<ResearchBundleEdge>,
    code_hashes: Vec<ResearchBundleCodeHash>,
}

impl DerivedResearchBundleGraph {
    fn new() -> Self {
        Self {
            owners: Vec::new(),
            edges: Vec::new(),
            code_hashes: Vec::new(),
        }
    }

    fn canonicalize(&mut self) {
        self.owners
            .sort_unstable_by(|left, right| left.key.as_bytes().cmp(right.key.as_bytes()));
        self.edges.sort_unstable_by(compare_edges);
        self.code_hashes.sort_unstable_by(compare_code_hashes);
    }

    fn allocation_charge(&self) -> Result<usize, ResearchBundleError> {
        let mut bytes = self
            .owners
            .capacity()
            .checked_mul(std::mem::size_of::<ResearchBundleOwnerSpec>())
            .and_then(|value| {
                self.edges
                    .capacity()
                    .checked_mul(std::mem::size_of::<ResearchBundleEdge>())
                    .and_then(|edges| value.checked_add(edges))
            })
            .and_then(|value| {
                self.code_hashes
                    .capacity()
                    .checked_mul(std::mem::size_of::<ResearchBundleCodeHash>())
                    .and_then(|hashes| value.checked_add(hashes))
            })
            .ok_or_else(|| resource_limit_u64("bundle_graph_live_bytes", u64::MAX, u64::MAX))?;
        for owner in &self.owners {
            bytes = bytes
                .checked_add(owner.id.capacity())
                .and_then(|value| value.checked_add(owner.key.capacity()))
                .ok_or_else(|| resource_limit_u64("bundle_graph_live_bytes", u64::MAX, u64::MAX))?;
        }
        for edge in &self.edges {
            bytes = bytes
                .checked_add(edge.from_key.capacity())
                .ok_or_else(|| resource_limit_u64("bundle_graph_live_bytes", u64::MAX, u64::MAX))?;
            bytes = match &edge.target {
                ResearchBundleEdgeTarget::Checkpoint { key } => bytes.checked_add(key.capacity()),
                ResearchBundleEdgeTarget::External {
                    id,
                    codec,
                    fingerprint,
                } => bytes
                    .checked_add(id.capacity())
                    .and_then(|value| value.checked_add(codec.capacity()))
                    .and_then(|value| value.checked_add(fingerprint.capacity())),
            }
            .ok_or_else(|| resource_limit_u64("bundle_graph_live_bytes", u64::MAX, u64::MAX))?;
        }
        for code_hash in &self.code_hashes {
            bytes = bytes
                .checked_add(code_hash.owner_key.capacity())
                .and_then(|value| value.checked_add(code_hash.value.capacity()))
                .ok_or_else(|| resource_limit_u64("bundle_graph_live_bytes", u64::MAX, u64::MAX))?;
        }
        Ok(bytes)
    }

    fn release_allocation_charge(&self, ledger: &mut AllocationLedger) {
        if let Ok(bytes) = self.allocation_charge() {
            ledger.release(bytes);
        }
    }
}

impl ResearchBundleManifest {
    fn canonicalize(&mut self) {
        self.roots.sort_unstable();
        self.owners
            .sort_unstable_by(|left, right| left.key.as_bytes().cmp(right.key.as_bytes()));
        self.edges.sort_unstable_by(compare_edges);
        self.code_hashes.sort_unstable_by(compare_code_hashes);
    }

    fn validate_shape(&self, limits: &ResearchBundleLimits) -> Result<(), ResearchBundleError> {
        limits.validate()?;
        if self.format != RESEARCH_BUNDLE_FORMAT {
            return Err(ResearchBundleError::UnsupportedFormat {
                found: self.format.clone(),
            });
        }
        if self.format_version != RESEARCH_BUNDLE_FORMAT_VERSION {
            return Err(ResearchBundleError::UnsupportedFormat {
                found: self.format_version.to_string(),
            });
        }
        if self.media_type != RESEARCH_BUNDLE_MEDIA_TYPE {
            return Err(ResearchBundleError::UnsupportedFormat {
                found: self.media_type.clone(),
            });
        }
        if self.composition != ResearchBundleComposition::ComposedIndependentEvidence {
            return Err(ResearchBundleError::UnsupportedFormat {
                found: "unsupported composition".into(),
            });
        }
        self.producer.validate_current()?;
        check_count("bundle_roots", self.roots.len(), limits.max_roots)?;
        check_count("bundle_owners", self.owners.len(), limits.max_entries)?;
        check_count("bundle_edges", self.edges.len(), limits.max_edges)?;
        check_count(
            "bundle_code_hashes",
            self.code_hashes.len(),
            limits.max_code_hashes,
        )?;
        if self.roots.is_empty() || self.owners.is_empty() {
            return Err(ResearchBundleError::InvalidRequest {
                detail: "ResearchBundle roots and owners must be nonempty".into(),
            });
        }
        if limits.max_name_bytes < "blobs/sha256/".len() + 64 {
            return Err(resource_limit(
                "bundle_member_name_bytes",
                "blobs/sha256/".len() + 64,
                limits.max_name_bytes,
            ));
        }

        for pair in self.roots.windows(2) {
            if pair[0] >= pair[1] {
                return Err(ResearchBundleError::Integrity {
                    detail: "ResearchBundle roots are duplicate or noncanonical".into(),
                });
            }
        }
        for root in &self.roots {
            let id = root_id(root);
            validate_name(id, limits, "bundle_root_id")?;
            if matches!(root, ResearchBundleRoot::StratRun { .. }) {
                validate_sha256(id, "bundle_strat_root_fingerprint")?;
            }
            let (kind, prefix) = match root {
                ResearchBundleRoot::StratRun { .. } => {
                    (ResearchBundleOwnerKind::StratRun, "lab.strat.run.")
                }
                ResearchBundleRoot::OptRun { .. } => {
                    (ResearchBundleOwnerKind::OptRun, "lab.opt.run.")
                }
                ResearchBundleRoot::AccountBacktest { .. } => {
                    (ResearchBundleOwnerKind::AccountBacktest, "lab.t3.run.")
                }
            };
            if !self.owners.iter().any(|owner| {
                owner.kind == kind && owner.id == id && owner.key.strip_prefix(prefix) == Some(id)
            }) {
                return Err(ResearchBundleError::MissingOwner { id: id.into() });
            }
        }

        for pair in self.owners.windows(2) {
            if pair[0].key.as_bytes() >= pair[1].key.as_bytes() {
                return Err(ResearchBundleError::Integrity {
                    detail: "ResearchBundle owners are duplicate or noncanonical".into(),
                });
            }
        }
        let mut unique_blob_count = 0_u64;
        let mut payload_bytes = 0_u64;
        for (index, owner) in self.owners.iter().enumerate() {
            validate_owner_descriptor(owner, limits)?;
            if self.owners[..index]
                .iter()
                .any(|prior| prior.kind == owner.kind && prior.id == owner.id)
            {
                return Err(ResearchBundleError::Integrity {
                    detail: "ResearchBundle repeats an owner identity".into(),
                });
            }
            if let Some(prior) = self.owners[..index]
                .iter()
                .find(|prior| prior.sha256 == owner.sha256)
            {
                if prior.size != owner.size {
                    return Err(ResearchBundleError::Integrity {
                        detail: "shared ResearchBundle digest has inconsistent lengths".into(),
                    });
                }
            } else {
                unique_blob_count = unique_blob_count
                    .checked_add(1)
                    .ok_or_else(|| resource_limit_u64("bundle_blob_count", u64::MAX, u64::MAX))?;
                payload_bytes = payload_bytes.checked_add(owner.size).ok_or_else(|| {
                    resource_limit_u64("bundle_payload_bytes", u64::MAX, limits.max_payload_bytes)
                })?;
                if payload_bytes > limits.max_payload_bytes {
                    return Err(resource_limit_u64(
                        "bundle_payload_bytes",
                        payload_bytes,
                        limits.max_payload_bytes,
                    ));
                }
            }
        }
        if self.blob_count != unique_blob_count || self.payload_bytes != payload_bytes {
            return Err(ResearchBundleError::Integrity {
                detail: "ResearchBundle blob count or payload total is inconsistent".into(),
            });
        }

        let mut previous_edge: Option<&ResearchBundleEdge> = None;
        let mut previous_from = "";
        let mut expected_ordinal = 0_u32;
        for edge in &self.edges {
            validate_edge(edge, limits)?;
            if let Some(previous) = previous_edge
                && compare_edges(previous, edge) != Ordering::Less
            {
                return Err(ResearchBundleError::Integrity {
                    detail: "ResearchBundle edges are duplicate or noncanonical".into(),
                });
            }
            if !self.owners.iter().any(|owner| owner.key == edge.from_key) {
                return Err(ResearchBundleError::Integrity {
                    detail: "ResearchBundle edge source is not an owner".into(),
                });
            }
            if edge.from_key != previous_from {
                previous_from = &edge.from_key;
                expected_ordinal = 0;
            }
            if edge.ordinal != expected_ordinal {
                return Err(ResearchBundleError::Integrity {
                    detail: "ResearchBundle edge ordinals are not dense".into(),
                });
            }
            expected_ordinal = expected_ordinal.checked_add(1).ok_or_else(|| {
                resource_limit_u64("bundle_edge_ordinal", u64::MAX, u64::from(u32::MAX))
            })?;
            if let ResearchBundleEdgeTarget::Checkpoint { key } = &edge.target
                && !self.owners.iter().any(|owner| owner.key == *key)
            {
                return Err(ResearchBundleError::MissingOwner { id: key.clone() });
            }
            previous_edge = Some(edge);
        }

        let mut previous_hash: Option<&ResearchBundleCodeHash> = None;
        for (index, code_hash) in self.code_hashes.iter().enumerate() {
            validate_name(&code_hash.owner_key, limits, "bundle_code_hash_owner_key")?;
            validate_name(&code_hash.value, limits, "bundle_code_hash_value")?;
            if !self
                .owners
                .iter()
                .any(|owner| owner.key == code_hash.owner_key)
            {
                return Err(ResearchBundleError::Integrity {
                    detail: "ResearchBundle code-hash source is not an owner".into(),
                });
            }
            if let Some(previous) = previous_hash
                && compare_code_hashes(previous, code_hash) != Ordering::Less
            {
                return Err(ResearchBundleError::Integrity {
                    detail: "ResearchBundle code hashes are duplicate or noncanonical".into(),
                });
            }
            let expected_ordinal = self.code_hashes[..index]
                .iter()
                .filter(|prior| {
                    prior.owner_key == code_hash.owner_key && prior.role == code_hash.role
                })
                .count();
            if usize::try_from(code_hash.ordinal).ok() != Some(expected_ordinal) {
                return Err(ResearchBundleError::Integrity {
                    detail: "ResearchBundle code-hash ordinals are not dense".into(),
                });
            }
            previous_hash = Some(code_hash);
        }
        Ok(())
    }

    fn validate_bundle_id(&self) -> Result<(), ResearchBundleError> {
        let Some(digest) = self.bundle_id.strip_prefix(RESEARCH_BUNDLE_ID_PREFIX) else {
            return Err(ResearchBundleError::Integrity {
                detail: "ResearchBundle id has the wrong prefix".into(),
            });
        };
        validate_sha256(digest, "bundle_id")
    }
}

fn check_count(
    stage: &'static str,
    requested: usize,
    limit: usize,
) -> Result<(), ResearchBundleError> {
    if requested > limit {
        Err(resource_limit(stage, requested, limit))
    } else {
        Ok(())
    }
}

fn resource_limit(stage: &'static str, requested: usize, limit: usize) -> ResearchBundleError {
    resource_limit_u64(
        stage,
        u64::try_from(requested).unwrap_or(u64::MAX),
        u64::try_from(limit).unwrap_or(u64::MAX),
    )
}

fn resource_limit_u64(stage: &'static str, requested: u64, limit: u64) -> ResearchBundleError {
    ResearchBundleError::ResourceLimit {
        stage: stage.into(),
        requested,
        limit,
    }
}

fn validate_name(
    value: &str,
    limits: &ResearchBundleLimits,
    stage: &'static str,
) -> Result<(), ResearchBundleError> {
    if value.is_empty() {
        return Err(ResearchBundleError::Integrity {
            detail: format!("{stage} is empty"),
        });
    }
    check_count(stage, value.len(), limits.max_name_bytes)?;
    if value.chars().any(|value| {
        let code = u32::from(value);
        code <= 0x1f
            || (0xfdd0..=0xfdef).contains(&code)
            || (code & 0xffff == 0xfffe)
            || (code & 0xffff == 0xffff)
    }) {
        return Err(ResearchBundleError::Integrity {
            detail: format!("{stage} contains a forbidden Unicode scalar"),
        });
    }
    Ok(())
}

fn validate_sha256(value: &str, stage: &'static str) -> Result<(), ResearchBundleError> {
    if value.len() != 64
        || !value
            .as_bytes()
            .iter()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
    {
        return Err(ResearchBundleError::Integrity {
            detail: format!("{stage} is not a lowercase full SHA-256 digest"),
        });
    }
    Ok(())
}

fn root_id(root: &ResearchBundleRoot) -> &str {
    match root {
        ResearchBundleRoot::StratRun { fingerprint } => fingerprint,
        ResearchBundleRoot::OptRun { id } => id.as_str(),
        ResearchBundleRoot::AccountBacktest { id } => id.as_str(),
    }
}

fn owner_kind_contract(kind: &ResearchBundleOwnerKind) -> (&'static str, ResearchBundleOwnerCodec) {
    match kind {
        ResearchBundleOwnerKind::StratRun => (
            "lab.strat.run.",
            ResearchBundleOwnerCodec::StratRunRawJsonV1,
        ),
        ResearchBundleOwnerKind::StratInput => (
            "lab.strat.input.",
            ResearchBundleOwnerCodec::StratInputRawJsonV1,
        ),
        ResearchBundleOwnerKind::StratCommonLabel => (
            "lab.strat.label.",
            ResearchBundleOwnerCodec::StratCommonLabelRawJsonV1,
        ),
        ResearchBundleOwnerKind::StratComparison => (
            "lab.strat.diag.",
            ResearchBundleOwnerCodec::StratComparisonRawJsonV1,
        ),
        ResearchBundleOwnerKind::StratReference => (
            "lab.strat.reference.",
            ResearchBundleOwnerCodec::StratReferenceRawJsonV1,
        ),
        ResearchBundleOwnerKind::StratModel => (
            "lab.strat.model.",
            ResearchBundleOwnerCodec::StratModelRawJsonV1,
        ),
        ResearchBundleOwnerKind::OptRun => ("lab.opt.run.", ResearchBundleOwnerCodec::OptRunV1),
        ResearchBundleOwnerKind::OptAccountSource => (
            "lab.opt.account-source.",
            ResearchBundleOwnerCodec::OptAccountSourceV1,
        ),
        ResearchBundleOwnerKind::OptPreparation => (
            "lab.opt.preparation.",
            ResearchBundleOwnerCodec::OptPreparationV1,
        ),
        ResearchBundleOwnerKind::OptProblem => {
            ("lab.opt.problem.", ResearchBundleOwnerCodec::OptProblemV1)
        }
        ResearchBundleOwnerKind::OptWeight => {
            ("lab.opt.weight.", ResearchBundleOwnerCodec::OptWeightV1)
        }
        ResearchBundleOwnerKind::OptSolveEvidence => (
            "lab.opt.evidence.",
            ResearchBundleOwnerCodec::OptSolveEvidenceV1,
        ),
        ResearchBundleOwnerKind::OptComparison => (
            "lab.opt.comparison.",
            ResearchBundleOwnerCodec::OptComparisonV1,
        ),
        ResearchBundleOwnerKind::OptBook => ("lab.opt.book.", ResearchBundleOwnerCodec::OptBookV1),
        ResearchBundleOwnerKind::AccountBacktest => {
            ("lab.t3.run.", ResearchBundleOwnerCodec::AccountBacktestV1)
        }
        ResearchBundleOwnerKind::AccountBacktestRequest => (
            "lab.t3.request.",
            ResearchBundleOwnerCodec::AccountBacktestRequestV1,
        ),
        ResearchBundleOwnerKind::AccountMarket => {
            ("lab.t3.market.", ResearchBundleOwnerCodec::AccountMarketV2)
        }
        ResearchBundleOwnerKind::AccountRules => {
            ("lab.t3.rules.", ResearchBundleOwnerCodec::AccountRulesV1)
        }
    }
}

fn owner_kind_from_contract(
    prefix: &str,
    codec: &str,
) -> Result<(ResearchBundleOwnerKind, ResearchBundleOwnerCodec), ResearchBundleError> {
    let codec =
        ResearchBundleOwnerCodec::parse(codec).ok_or_else(|| ResearchBundleError::Integrity {
            detail: "materialized owner uses an unsupported codec".into(),
        })?;
    let kind = match &codec {
        ResearchBundleOwnerCodec::StratRunRawJsonV1 => ResearchBundleOwnerKind::StratRun,
        ResearchBundleOwnerCodec::StratInputRawJsonV1 => ResearchBundleOwnerKind::StratInput,
        ResearchBundleOwnerCodec::StratCommonLabelRawJsonV1 => {
            ResearchBundleOwnerKind::StratCommonLabel
        }
        ResearchBundleOwnerCodec::StratComparisonRawJsonV1 => {
            ResearchBundleOwnerKind::StratComparison
        }
        ResearchBundleOwnerCodec::StratReferenceRawJsonV1 => {
            ResearchBundleOwnerKind::StratReference
        }
        ResearchBundleOwnerCodec::StratModelRawJsonV1 => ResearchBundleOwnerKind::StratModel,
        ResearchBundleOwnerCodec::OptRunV1 => ResearchBundleOwnerKind::OptRun,
        ResearchBundleOwnerCodec::OptAccountSourceV1 => ResearchBundleOwnerKind::OptAccountSource,
        ResearchBundleOwnerCodec::OptPreparationV1 => ResearchBundleOwnerKind::OptPreparation,
        ResearchBundleOwnerCodec::OptProblemV1 => ResearchBundleOwnerKind::OptProblem,
        ResearchBundleOwnerCodec::OptWeightV1 => ResearchBundleOwnerKind::OptWeight,
        ResearchBundleOwnerCodec::OptSolveEvidenceV1 => ResearchBundleOwnerKind::OptSolveEvidence,
        ResearchBundleOwnerCodec::OptComparisonV1 => ResearchBundleOwnerKind::OptComparison,
        ResearchBundleOwnerCodec::OptBookV1 => ResearchBundleOwnerKind::OptBook,
        ResearchBundleOwnerCodec::AccountBacktestV1 => ResearchBundleOwnerKind::AccountBacktest,
        ResearchBundleOwnerCodec::AccountBacktestRequestV1 => {
            ResearchBundleOwnerKind::AccountBacktestRequest
        }
        ResearchBundleOwnerCodec::AccountMarketV2 => ResearchBundleOwnerKind::AccountMarket,
        ResearchBundleOwnerCodec::AccountRulesV1 => ResearchBundleOwnerKind::AccountRules,
    };
    let (expected_prefix, expected_codec) = owner_kind_contract(&kind);
    if prefix != expected_prefix || codec != expected_codec {
        return Err(ResearchBundleError::Integrity {
            detail: "materialized owner key prefix and codec disagree".into(),
        });
    }
    Ok((kind, codec))
}

fn joined_key(
    prefix: &str,
    id: &str,
    ledger: &mut AllocationLedger,
    stage: &'static str,
) -> Result<String, ResearchBundleError> {
    let required = prefix
        .len()
        .checked_add(id.len())
        .ok_or_else(|| resource_limit_u64(stage, u64::MAX, u64::MAX))?;
    let mut output = String::new();
    alfars_core::resource::reserve_string_exact(ledger, &mut output, required, stage)?;
    output.push_str(prefix);
    output.push_str(id);
    Ok(output)
}

fn add_owner_spec(
    graph: &mut DerivedResearchBundleGraph,
    prefix: &str,
    id: &str,
    codec: &str,
    limits: &ResearchBundleLimits,
    ledger: &mut AllocationLedger,
) -> Result<(), ResearchBundleError> {
    validate_name(id, limits, "bundle_owner_id")?;
    let (kind, codec) = owner_kind_from_contract(prefix, codec)?;
    if let Some(existing) = graph
        .owners
        .iter()
        .find(|owner| owner.kind == kind && owner.id == id)
    {
        if existing.key.strip_prefix(prefix) == Some(id) && existing.codec == codec {
            return Ok(());
        }
        return Err(ResearchBundleError::Integrity {
            detail: "materialized owner identity has conflicting contracts".into(),
        });
    }
    if graph
        .owners
        .iter()
        .any(|owner| owner.key.strip_prefix(prefix) == Some(id))
    {
        return Err(ResearchBundleError::Integrity {
            detail: "materialized owner key aliases a different identity".into(),
        });
    }
    let requested =
        graph.owners.len().checked_add(1).ok_or_else(|| {
            resource_limit_u64("bundle_owners", u64::MAX, limits.max_entries as u64)
        })?;
    check_count("bundle_owners", requested, limits.max_entries)?;
    alfars_core::resource::reserve_vec_exact(
        ledger,
        &mut graph.owners,
        1,
        "bundle_owner_spec_roster",
    )?;
    let id = alfars_core::resource::copy_string(ledger, id, "bundle_owner_spec_id")?;
    let key = joined_key(prefix, &id, ledger, "bundle_owner_spec_key")?;
    validate_name(&key, limits, "bundle_owner_key")?;
    graph.owners.push(ResearchBundleOwnerSpec {
        kind,
        id,
        key,
        codec,
    });
    Ok(())
}

fn checked_edge_ordinal(value: usize) -> Result<u32, ResearchBundleError> {
    u32::try_from(value)
        .map_err(|_| resource_limit_u64("bundle_edge_ordinal", value as u64, u64::from(u32::MAX)))
}

#[allow(clippy::too_many_arguments)]
fn add_checkpoint_edge(
    graph: &mut DerivedResearchBundleGraph,
    from_prefix: &str,
    from_id: &str,
    ordinal: usize,
    role: ResearchBundleEdgeRole,
    target_prefix: &str,
    target_id: &str,
    limits: &ResearchBundleLimits,
    ledger: &mut AllocationLedger,
) -> Result<(), ResearchBundleError> {
    let ordinal = checked_edge_ordinal(ordinal)?;
    if let Some(existing) = graph.edges.iter().find(|edge| {
        edge.from_key.strip_prefix(from_prefix) == Some(from_id) && edge.ordinal == ordinal
    }) {
        if existing.role == role
            && matches!(
                &existing.target,
                ResearchBundleEdgeTarget::Checkpoint { key }
                    if key.strip_prefix(target_prefix) == Some(target_id)
            )
        {
            return Ok(());
        }
        return Err(ResearchBundleError::Integrity {
            detail: "materialized owner derives conflicting edge ordinals".into(),
        });
    }
    let requested = graph
        .edges
        .len()
        .checked_add(1)
        .ok_or_else(|| resource_limit_u64("bundle_edges", u64::MAX, limits.max_edges as u64))?;
    check_count("bundle_edges", requested, limits.max_edges)?;
    alfars_core::resource::reserve_vec_exact(ledger, &mut graph.edges, 1, "bundle_edge_roster")?;
    let from_key = joined_key(from_prefix, from_id, ledger, "bundle_edge_source_key")?;
    let target_key = joined_key(target_prefix, target_id, ledger, "bundle_edge_target_key")?;
    graph.edges.push(ResearchBundleEdge {
        from_key,
        ordinal,
        role,
        target: ResearchBundleEdgeTarget::Checkpoint { key: target_key },
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn add_external_edge(
    graph: &mut DerivedResearchBundleGraph,
    from_prefix: &str,
    from_id: &str,
    ordinal: usize,
    role: ResearchBundleEdgeRole,
    external_id: &str,
    limits: &ResearchBundleLimits,
    ledger: &mut AllocationLedger,
) -> Result<(), ResearchBundleError> {
    let ordinal = checked_edge_ordinal(ordinal)?;
    let codec = external_codec(&role).ok_or_else(|| ResearchBundleError::Integrity {
        detail: "checkpoint-only edge role was projected as external".into(),
    })?;
    if let Some(existing) = graph.edges.iter().find(|edge| {
        edge.from_key.strip_prefix(from_prefix) == Some(from_id) && edge.ordinal == ordinal
    }) {
        if existing.role == role
            && matches!(
                &existing.target,
                ResearchBundleEdgeTarget::External {
                    id,
                    codec: existing_codec,
                    fingerprint,
                } if id == external_id
                    && fingerprint == external_id
                    && existing_codec == codec
            )
        {
            return Ok(());
        }
        return Err(ResearchBundleError::Integrity {
            detail: "materialized owner derives conflicting external edge ordinals".into(),
        });
    }
    let requested = graph
        .edges
        .len()
        .checked_add(1)
        .ok_or_else(|| resource_limit_u64("bundle_edges", u64::MAX, limits.max_edges as u64))?;
    check_count("bundle_edges", requested, limits.max_edges)?;
    alfars_core::resource::reserve_vec_exact(ledger, &mut graph.edges, 1, "bundle_edge_roster")?;
    let from_key = joined_key(from_prefix, from_id, ledger, "bundle_edge_source_key")?;
    graph.edges.push(ResearchBundleEdge {
        from_key,
        ordinal,
        role,
        target: ResearchBundleEdgeTarget::External {
            id: alfars_core::resource::copy_string(ledger, external_id, "bundle_edge_external_id")?,
            codec: alfars_core::resource::copy_string(ledger, codec, "bundle_edge_external_codec")?,
            fingerprint: alfars_core::resource::copy_string(
                ledger,
                external_id,
                "bundle_edge_external_fingerprint",
            )?,
        },
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn add_code_hash(
    graph: &mut DerivedResearchBundleGraph,
    owner_prefix: &str,
    owner_id: &str,
    ordinal: usize,
    role: ResearchBundleCodeHashRole,
    value: &str,
    limits: &ResearchBundleLimits,
    ledger: &mut AllocationLedger,
) -> Result<(), ResearchBundleError> {
    let ordinal = checked_edge_ordinal(ordinal)?;
    if let Some(existing) = graph.code_hashes.iter().find(|row| {
        row.owner_key.strip_prefix(owner_prefix) == Some(owner_id)
            && row.ordinal == ordinal
            && row.role == role
    }) {
        if existing.value == value {
            return Ok(());
        }
        return Err(ResearchBundleError::Integrity {
            detail: "materialized owner derives conflicting code hashes".into(),
        });
    }
    let requested = graph.code_hashes.len().checked_add(1).ok_or_else(|| {
        resource_limit_u64(
            "bundle_code_hashes",
            u64::MAX,
            limits.max_code_hashes as u64,
        )
    })?;
    check_count("bundle_code_hashes", requested, limits.max_code_hashes)?;
    alfars_core::resource::reserve_vec_exact(
        ledger,
        &mut graph.code_hashes,
        1,
        "bundle_code_hash_roster",
    )?;
    graph.code_hashes.push(ResearchBundleCodeHash {
        owner_key: joined_key(owner_prefix, owner_id, ledger, "bundle_code_hash_owner_key")?,
        ordinal,
        role,
        value: alfars_core::resource::copy_string(ledger, value, "bundle_code_hash_value")?,
    });
    Ok(())
}

fn bundle_owner_error(context: &'static str, error: LabError) -> LabError {
    match error {
        LabError::ResearchBundle(_) | LabError::ResourceLimit { .. } => error,
        LabError::UnsupportedFormat { found } => {
            LabError::ResearchBundle(ResearchBundleError::UnsupportedFormat { found })
        }
        other => LabError::ResearchBundle(ResearchBundleError::Integrity {
            detail: format!("{context}: {other}"),
        }),
    }
}

fn check_graph_depth(depth: usize, limits: &ResearchBundleLimits) -> Result<(), LabError> {
    if depth > limits.max_depth {
        Err(LabError::ResearchBundle(resource_limit(
            "bundle_graph_depth",
            depth,
            limits.max_depth,
        )))
    } else {
        Ok(())
    }
}

fn child_graph_depth(depth: usize, limits: &ResearchBundleLimits) -> Result<usize, LabError> {
    let child = depth.checked_add(1).ok_or_else(|| {
        LabError::ResearchBundle(resource_limit_u64(
            "bundle_graph_depth",
            u64::MAX,
            u64::try_from(limits.max_depth).unwrap_or(u64::MAX),
        ))
    })?;
    check_graph_depth(child, limits)?;
    Ok(child)
}

fn canonical_roots(
    roots: &[ResearchBundleRoot],
    limits: &ResearchBundleLimits,
    ledger: &mut AllocationLedger,
) -> Result<Vec<ResearchBundleRoot>, LabError> {
    if roots.is_empty() {
        return Err(LabError::ResearchBundle(
            ResearchBundleError::InvalidRequest {
                detail: "ResearchBundle requires at least one typed root".into(),
            },
        ));
    }
    check_count("bundle_roots", roots.len(), limits.max_roots).map_err(LabError::ResearchBundle)?;
    let mut canonical = Vec::new();
    alfars_core::resource::reserve_vec_exact(
        ledger,
        &mut canonical,
        roots.len(),
        "bundle_root_roster",
    )
    .map_err(ResearchBundleError::from)
    .map_err(LabError::ResearchBundle)?;
    for root in roots {
        let root = match root {
            ResearchBundleRoot::StratRun { fingerprint } => {
                validate_sha256(fingerprint, "bundle_strat_root_fingerprint")
                    .map_err(LabError::ResearchBundle)?;
                validate_name(fingerprint, limits, "bundle_root_id")
                    .map_err(LabError::ResearchBundle)?;
                ResearchBundleRoot::StratRun {
                    fingerprint: alfars_core::resource::copy_string(
                        ledger,
                        fingerprint,
                        "bundle_root_id",
                    )
                    .map_err(ResearchBundleError::from)
                    .map_err(LabError::ResearchBundle)?,
                }
            }
            ResearchBundleRoot::OptRun { id } => {
                validate_name(id.as_str(), limits, "bundle_root_id")
                    .map_err(LabError::ResearchBundle)?;
                let copied =
                    alfars_core::resource::copy_string(ledger, id.as_str(), "bundle_root_id")
                        .map_err(ResearchBundleError::from)
                        .map_err(LabError::ResearchBundle)?;
                ResearchBundleRoot::OptRun {
                    id: OptRunId::parse_owned(copied).map_err(|error| {
                        LabError::ResearchBundle(ResearchBundleError::InvalidRequest {
                            detail: format!("invalid OptRun bundle root: {error}"),
                        })
                    })?,
                }
            }
            ResearchBundleRoot::AccountBacktest { id } => {
                validate_name(id.as_str(), limits, "bundle_root_id")
                    .map_err(LabError::ResearchBundle)?;
                let copied =
                    alfars_core::resource::copy_string(ledger, id.as_str(), "bundle_root_id")
                        .map_err(ResearchBundleError::from)
                        .map_err(LabError::ResearchBundle)?;
                ResearchBundleRoot::AccountBacktest {
                    id: AccountBacktestId::parse_owned(copied).map_err(|error| {
                        LabError::ResearchBundle(ResearchBundleError::InvalidRequest {
                            detail: format!("invalid AccountBacktest bundle root: {error}"),
                        })
                    })?,
                }
            }
        };
        canonical.push(root);
    }
    canonical.sort_unstable();
    if canonical.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(LabError::ResearchBundle(
            ResearchBundleError::InvalidRequest {
                detail: "ResearchBundle roots must be unique".into(),
            },
        ));
    }
    Ok(canonical)
}

#[allow(clippy::too_many_arguments)]
fn derive_strat_graph_from_source<'a, F>(
    lab: &AlfarsLab,
    fingerprint: &str,
    depth: usize,
    graph: &mut DerivedResearchBundleGraph,
    limits: &ResearchBundleLimits,
    ledger: &mut AllocationLedger,
    probe: &mut FixedNodeProbe,
    source: &mut F,
) -> Result<(), LabError>
where
    F: FnMut(&str, usize) -> Result<Cow<'a, [u8]>, LabError>,
{
    check_graph_depth(depth, limits)?;
    child_graph_depth(depth, limits)?;
    let projection = lab
        .decode_committed_strat_projection(
            fingerprint,
            usize::try_from(limits.max_blob_bytes).unwrap_or(usize::MAX),
            ledger,
            probe,
            |key, maximum_bytes| source(key, maximum_bytes),
        )
        .map_err(|error| bundle_owner_error("committed Strat closure", error))?;

    let mut endpoint_error = None;
    projection.visit_materialized_endpoints(|prefix, id, codec| {
        if endpoint_error.is_none() {
            endpoint_error = add_owner_spec(graph, prefix, id, codec, limits, ledger).err();
        }
    });
    if let Some(error) = endpoint_error {
        return Err(LabError::ResearchBundle(error));
    }

    use super::strat_run::{
        STRAT_COMPARISON_KEY_PREFIX, STRAT_INPUT_KEY_PREFIX, STRAT_LABEL_KEY_PREFIX,
        STRAT_MODEL_KEY_PREFIX, STRAT_REFERENCE_KEY_PREFIX, STRAT_RUN_KEY_PREFIX,
    };
    let run_id = projection.run.deterministic_fingerprint.as_str();
    add_checkpoint_edge(
        graph,
        STRAT_RUN_KEY_PREFIX,
        run_id,
        0,
        ResearchBundleEdgeRole::StratInput,
        STRAT_INPUT_KEY_PREFIX,
        &projection.run.preparation_id,
        limits,
        ledger,
    )
    .map_err(LabError::ResearchBundle)?;
    add_checkpoint_edge(
        graph,
        STRAT_RUN_KEY_PREFIX,
        run_id,
        1,
        ResearchBundleEdgeRole::StratComparison,
        STRAT_COMPARISON_KEY_PREFIX,
        &projection.run.benchmark_comparison_fingerprint,
        limits,
        ledger,
    )
    .map_err(LabError::ResearchBundle)?;
    if projection.reference.is_some() {
        add_checkpoint_edge(
            graph,
            STRAT_RUN_KEY_PREFIX,
            run_id,
            2,
            ResearchBundleEdgeRole::StratReference,
            STRAT_REFERENCE_KEY_PREFIX,
            &projection.run.preparation_id,
            limits,
            ledger,
        )
        .map_err(LabError::ResearchBundle)?;
    }
    if let Some(model) = projection.model.as_ref() {
        add_checkpoint_edge(
            graph,
            STRAT_RUN_KEY_PREFIX,
            run_id,
            3,
            ResearchBundleEdgeRole::StratModel,
            STRAT_MODEL_KEY_PREFIX,
            &model.deterministic_fingerprint,
            limits,
            ledger,
        )
        .map_err(LabError::ResearchBundle)?;
    }

    let input_id = projection.run.preparation_id.as_str();
    add_checkpoint_edge(
        graph,
        STRAT_INPUT_KEY_PREFIX,
        input_id,
        0,
        ResearchBundleEdgeRole::StratCommonLabel,
        STRAT_LABEL_KEY_PREFIX,
        &projection.input.common_label_fingerprint,
        limits,
        ledger,
    )
    .map_err(LabError::ResearchBundle)?;
    add_external_edge(
        graph,
        STRAT_INPUT_KEY_PREFIX,
        input_id,
        1,
        ResearchBundleEdgeRole::StratResearchScope,
        projection.input.research_scope_id.as_str(),
        limits,
        ledger,
    )
    .map_err(LabError::ResearchBundle)?;
    for (index, input) in projection.input.inputs.iter().enumerate() {
        let base = index
            .checked_mul(7)
            .and_then(|value| value.checked_add(2))
            .ok_or_else(|| {
                LabError::ResearchBundle(resource_limit_u64(
                    "bundle_edge_ordinal",
                    u64::MAX,
                    u64::from(u32::MAX),
                ))
            })?;
        let external = [
            (
                ResearchBundleEdgeRole::StratFactorRelease,
                input.release_id.as_str(),
            ),
            (
                ResearchBundleEdgeRole::StratFactorEvaluation,
                input.evaluation_id.as_str(),
            ),
            (
                ResearchBundleEdgeRole::StratFactorValue,
                input.value_id.as_str(),
            ),
            (
                ResearchBundleEdgeRole::StratFactorValueContent,
                input.value_content_id.as_str(),
            ),
            (
                ResearchBundleEdgeRole::StratFactorPerformance,
                input.performance_id.as_str(),
            ),
            (
                ResearchBundleEdgeRole::StratFactorValueFingerprint,
                input.factor_value_fingerprint.as_str(),
            ),
            (
                ResearchBundleEdgeRole::StratStrictBindingFingerprint,
                input.strict_binding_fingerprint.as_str(),
            ),
        ];
        for (offset, (role, id)) in external.into_iter().enumerate() {
            add_external_edge(
                graph,
                STRAT_INPUT_KEY_PREFIX,
                input_id,
                base.checked_add(offset).ok_or_else(|| {
                    LabError::ResearchBundle(resource_limit_u64(
                        "bundle_edge_ordinal",
                        u64::MAX,
                        u64::from(u32::MAX),
                    ))
                })?,
                role,
                id,
                limits,
                ledger,
            )
            .map_err(LabError::ResearchBundle)?;
        }
    }

    if let Some(reference) = projection.reference.as_ref() {
        add_code_hash(
            graph,
            STRAT_REFERENCE_KEY_PREFIX,
            &projection.run.preparation_id,
            0,
            ResearchBundleCodeHashRole::StratTrainingProducer,
            reference.training.producer_code_hash(),
            limits,
            ledger,
        )
        .map_err(LabError::ResearchBundle)?;
    }
    if let Some(model) = projection.model.as_ref() {
        add_code_hash(
            graph,
            STRAT_MODEL_KEY_PREFIX,
            &model.deterministic_fingerprint,
            0,
            ResearchBundleCodeHashRole::StratModelProducer,
            &model.producer_code_hash,
            limits,
            ledger,
        )
        .map_err(LabError::ResearchBundle)?;
    }
    for (ordinal, version) in projection.run.model_versions.iter().enumerate() {
        add_code_hash(
            graph,
            STRAT_RUN_KEY_PREFIX,
            run_id,
            ordinal,
            ResearchBundleCodeHashRole::StratModelCodeCommit,
            &version.snapshot.code_commit,
            limits,
            ledger,
        )
        .map_err(LabError::ResearchBundle)?;
    }

    ledger.release(projection.live_bytes);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn derive_opt_graph_from_source<'a, F>(
    lab: &AlfarsLab,
    root_id: &OptRunId,
    base_depth: usize,
    require_root_account_source: bool,
    graph: &mut DerivedResearchBundleGraph,
    limits: &ResearchBundleLimits,
    ledger: &mut AllocationLedger,
    probe: &mut FixedNodeProbe,
    source: &mut F,
) -> Result<(), LabError>
where
    F: FnMut(&str, usize) -> Result<Cow<'a, [u8]>, LabError>,
{
    check_graph_depth(base_depth, limits)?;
    let local_max_depth = limits.max_depth.checked_sub(base_depth).ok_or_else(|| {
        LabError::ResearchBundle(resource_limit(
            "bundle_graph_depth",
            base_depth,
            limits.max_depth,
        ))
    })?;
    let retained_baseline = ledger.current();
    super::opt_run::walk_committed_opt_ids(
        root_id,
        local_max_depth,
        ledger.limit(),
        retained_baseline,
        |id, local_depth, _node_baseline| {
            let actual_depth = base_depth.checked_add(local_depth).ok_or_else(|| {
                LabError::ResearchBundle(resource_limit_u64(
                    "bundle_graph_depth",
                    u64::MAX,
                    u64::try_from(limits.max_depth).unwrap_or(u64::MAX),
                ))
            })?;
            check_graph_depth(actual_depth, limits)?;
            let strat_depth = child_graph_depth(actual_depth, limits)?;
            let node = super::opt_run::decode_committed_opt_node_from_source(
                id,
                usize::try_from(limits.max_blob_bytes).unwrap_or(usize::MAX),
                ledger,
                probe,
                require_root_account_source && local_depth == 0,
                |key, maximum_bytes| source(key, maximum_bytes),
            )
            .map_err(|error| bundle_owner_error("committed Opt closure", error))?;

            let mut endpoint_error = None;
            node.projection
                .visit_materialized_endpoints(|prefix, endpoint_id, codec| {
                    if endpoint_error.is_none() {
                        endpoint_error =
                            add_owner_spec(graph, prefix, endpoint_id, codec, limits, ledger).err();
                    }
                });
            if let Some(error) = endpoint_error {
                return Err(LabError::ResearchBundle(error));
            }

            use super::opt_run::{
                OPT_ACCOUNT_SOURCE_KEY_PREFIX, OPT_BOOK_KEY_PREFIX, OPT_COMPARISON_KEY_PREFIX,
                OPT_EVIDENCE_KEY_PREFIX, OPT_PREPARATION_KEY_PREFIX, OPT_PROBLEM_KEY_PREFIX,
                OPT_RUN_KEY_PREFIX, OPT_WEIGHT_KEY_PREFIX,
            };
            use super::strat_run::STRAT_RUN_KEY_PREFIX;
            let run = &node.projection.run;
            let run_id = run.id.as_str();
            let checkpoint_edges = [
                (
                    ResearchBundleEdgeRole::OptPreparation,
                    OPT_PREPARATION_KEY_PREFIX,
                    node.projection.preparation.id.as_str(),
                ),
                (
                    ResearchBundleEdgeRole::OptStrat,
                    STRAT_RUN_KEY_PREFIX,
                    run.strat_fingerprint.as_str(),
                ),
            ];
            for (ordinal, (role, prefix, target_id)) in checkpoint_edges.into_iter().enumerate() {
                add_checkpoint_edge(
                    graph,
                    OPT_RUN_KEY_PREFIX,
                    run_id,
                    ordinal,
                    role,
                    prefix,
                    target_id,
                    limits,
                    ledger,
                )
                .map_err(LabError::ResearchBundle)?;
            }
            let external_edges = [
                (
                    ResearchBundleEdgeRole::OptUniverse,
                    run.universe_fingerprint.as_str(),
                ),
                (
                    ResearchBundleEdgeRole::OptMembership,
                    run.membership_fingerprint.as_str(),
                ),
                (
                    ResearchBundleEdgeRole::OptBenchmark,
                    run.benchmark_fingerprint.as_str(),
                ),
                (
                    ResearchBundleEdgeRole::OptReturns,
                    run.return_fingerprint.as_str(),
                ),
                (
                    ResearchBundleEdgeRole::OptCovariance,
                    run.covariance_fingerprint.as_str(),
                ),
                (
                    ResearchBundleEdgeRole::OptStyles,
                    run.style_fingerprint.as_str(),
                ),
            ];
            for (offset, (role, external_id)) in external_edges.into_iter().enumerate() {
                add_external_edge(
                    graph,
                    OPT_RUN_KEY_PREFIX,
                    run_id,
                    2usize.checked_add(offset).ok_or_else(|| {
                        LabError::ResearchBundle(resource_limit_u64(
                            "bundle_edge_ordinal",
                            u64::MAX,
                            u64::from(u32::MAX),
                        ))
                    })?,
                    role,
                    external_id,
                    limits,
                    ledger,
                )
                .map_err(LabError::ResearchBundle)?;
            }
            let materialized = [
                (
                    ResearchBundleEdgeRole::OptProblem,
                    OPT_PROBLEM_KEY_PREFIX,
                    run.problem_fingerprint.as_str(),
                ),
                (
                    ResearchBundleEdgeRole::OptWeight,
                    OPT_WEIGHT_KEY_PREFIX,
                    run.weights_artifact.as_str(),
                ),
                (
                    ResearchBundleEdgeRole::OptSolveEvidence,
                    OPT_EVIDENCE_KEY_PREFIX,
                    run.solve_evidence_fingerprint.as_str(),
                ),
                (
                    ResearchBundleEdgeRole::OptComparison,
                    OPT_COMPARISON_KEY_PREFIX,
                    run.comparison.deterministic_fingerprint(),
                ),
                (
                    ResearchBundleEdgeRole::OptBook,
                    OPT_BOOK_KEY_PREFIX,
                    run.book_fingerprint.as_str(),
                ),
            ];
            for (offset, (role, prefix, target_id)) in materialized.into_iter().enumerate() {
                add_checkpoint_edge(
                    graph,
                    OPT_RUN_KEY_PREFIX,
                    run_id,
                    8usize.checked_add(offset).ok_or_else(|| {
                        LabError::ResearchBundle(resource_limit_u64(
                            "bundle_edge_ordinal",
                            u64::MAX,
                            u64::from(u32::MAX),
                        ))
                    })?,
                    role,
                    prefix,
                    target_id,
                    limits,
                    ledger,
                )
                .map_err(LabError::ResearchBundle)?;
            }

            let mut next_ordinal = 13usize;
            for style in &node.projection.preparation.style_owners {
                let style_edges = [
                    (
                        ResearchBundleEdgeRole::OptStyleRelease,
                        style.release_id.as_str(),
                    ),
                    (
                        ResearchBundleEdgeRole::OptStyleValue,
                        style.value_id.as_str(),
                    ),
                    (
                        ResearchBundleEdgeRole::OptStyleValueContent,
                        style.value_content_id.as_str(),
                    ),
                    (
                        ResearchBundleEdgeRole::OptStyleValueFingerprint,
                        style.factor_value_fingerprint.as_str(),
                    ),
                ];
                for (role, external_id) in style_edges {
                    add_external_edge(
                        graph,
                        OPT_RUN_KEY_PREFIX,
                        run_id,
                        next_ordinal,
                        role,
                        external_id,
                        limits,
                        ledger,
                    )
                    .map_err(LabError::ResearchBundle)?;
                    next_ordinal = next_ordinal.checked_add(1).ok_or_else(|| {
                        LabError::ResearchBundle(resource_limit_u64(
                            "bundle_edge_ordinal",
                            u64::MAX,
                            u64::from(u32::MAX),
                        ))
                    })?;
                }
            }
            if let Some(previous) = run.request.previous_run.as_ref() {
                add_checkpoint_edge(
                    graph,
                    OPT_RUN_KEY_PREFIX,
                    run_id,
                    next_ordinal,
                    ResearchBundleEdgeRole::OptPreviousRun,
                    OPT_RUN_KEY_PREFIX,
                    previous.as_str(),
                    limits,
                    ledger,
                )
                .map_err(LabError::ResearchBundle)?;
                next_ordinal = next_ordinal.checked_add(1).ok_or_else(|| {
                    LabError::ResearchBundle(resource_limit_u64(
                        "bundle_edge_ordinal",
                        u64::MAX,
                        u64::from(u32::MAX),
                    ))
                })?;
            }
            if node.projection.account_source.is_some() {
                add_checkpoint_edge(
                    graph,
                    OPT_RUN_KEY_PREFIX,
                    run_id,
                    next_ordinal,
                    ResearchBundleEdgeRole::OptAccountSource,
                    OPT_ACCOUNT_SOURCE_KEY_PREFIX,
                    run_id,
                    limits,
                    ledger,
                )
                .map_err(LabError::ResearchBundle)?;
            }
            add_code_hash(
                graph,
                OPT_EVIDENCE_KEY_PREFIX,
                &run.solve_evidence_fingerprint,
                0,
                ResearchBundleCodeHashRole::OptSolverProducer,
                node.projection.evidence.solver_producer_code_hash(),
                limits,
                ledger,
            )
            .map_err(LabError::ResearchBundle)?;

            derive_strat_graph_from_source(
                lab,
                &run.strat_fingerprint,
                strat_depth,
                graph,
                limits,
                ledger,
                probe,
                source,
            )?;

            let retained_with_node =
                ledger
                    .current()
                    .checked_sub(retained_baseline)
                    .ok_or_else(|| {
                        LabError::ResearchBundle(resource_limit_u64(
                            "bundle_opt_retained_bytes",
                            u64::MAX,
                            u64::try_from(limits.max_task_allocation_bytes).unwrap_or(u64::MAX),
                        ))
                    })?;
            let retained_root_bytes =
                retained_with_node
                    .checked_sub(node.live_bytes)
                    .ok_or_else(|| {
                        LabError::ResearchBundle(ResearchBundleError::Integrity {
                            detail: "committed Opt node live bytes exceed the bundle ledger".into(),
                        })
                    })?;
            let maximum_copy_bytes = limits
                .max_task_allocation_bytes
                .checked_sub(ledger.current())
                .ok_or_else(|| {
                    LabError::ResearchBundle(resource_limit_u64(
                        "bundle_opt_previous_id",
                        u64::MAX,
                        u64::try_from(limits.max_task_allocation_bytes).unwrap_or(u64::MAX),
                    ))
                })?;
            let visit = super::opt_run::CommittedOptVisit::from_previous(
                run.request.previous_run.as_ref(),
                retained_root_bytes,
                maximum_copy_bytes,
            )?;
            ledger.release(node.live_bytes);
            Ok(visit)
        },
    )
    .map_err(|error| bundle_owner_error("committed Opt dependency walk", error))
}

#[allow(clippy::too_many_arguments)]
fn derive_account_graph_from_source<'a, F>(
    lab: &AlfarsLab,
    id: &AccountBacktestId,
    depth: usize,
    graph: &mut DerivedResearchBundleGraph,
    limits: &ResearchBundleLimits,
    ledger: &mut AllocationLedger,
    probe: &mut FixedNodeProbe,
    source: &mut F,
) -> Result<(), LabError>
where
    F: FnMut(&str, usize) -> Result<Cow<'a, [u8]>, LabError>,
{
    check_graph_depth(depth, limits)?;
    let child_depth = child_graph_depth(depth, limits)?;
    let projection = super::account_backtest::decode_committed_account_projection_from_source(
        id,
        usize::try_from(limits.max_blob_bytes).unwrap_or(usize::MAX),
        ledger,
        probe,
        |key, maximum_bytes| source(key, maximum_bytes),
    )
    .map_err(|error| bundle_owner_error("committed AccountBacktest closure", error))?;

    let mut endpoint_error = None;
    projection.visit_materialized_endpoints(|prefix, endpoint_id, codec| {
        if endpoint_error.is_none() {
            endpoint_error =
                add_owner_spec(graph, prefix, endpoint_id, codec, limits, ledger).err();
        }
    });
    if let Some(error) = endpoint_error {
        return Err(LabError::ResearchBundle(error));
    }

    use super::account_backtest::{
        ACCOUNT_MARKET_KEY_PREFIX, ACCOUNT_REQUEST_KEY_PREFIX, ACCOUNT_RULES_KEY_PREFIX,
        ACCOUNT_RUN_KEY_PREFIX,
    };
    use super::opt_run::{OPT_BOOK_KEY_PREFIX, OPT_RUN_KEY_PREFIX, OPT_WEIGHT_KEY_PREFIX};
    use alfars_executor::account_matrix::AccountBacktestDependencyKind;
    let run_id = projection.run.id().as_str();
    let fixed_edges = [
        (
            ResearchBundleEdgeRole::T3Request,
            ACCOUNT_REQUEST_KEY_PREFIX,
            projection.run.request_fingerprint(),
        ),
        (
            ResearchBundleEdgeRole::T3Market,
            ACCOUNT_MARKET_KEY_PREFIX,
            projection.run.market_fingerprint(),
        ),
        (
            ResearchBundleEdgeRole::T3Rules,
            ACCOUNT_RULES_KEY_PREFIX,
            projection.run.rule_fingerprint(),
        ),
    ];
    for (ordinal, (role, prefix, target_id)) in fixed_edges.into_iter().enumerate() {
        add_checkpoint_edge(
            graph,
            ACCOUNT_RUN_KEY_PREFIX,
            run_id,
            ordinal,
            role,
            prefix,
            target_id,
            limits,
            ledger,
        )
        .map_err(LabError::ResearchBundle)?;
    }

    let expected_edges = projection
        .run
        .ordered_opt_runs()
        .len()
        .checked_mul(3)
        .and_then(|value| value.checked_add(4))
        .ok_or_else(|| {
            LabError::ResearchBundle(resource_limit_u64(
                "bundle_t3_dependency_edges",
                u64::MAX,
                u64::try_from(limits.max_edges).unwrap_or(u64::MAX),
            ))
        })?;
    if projection.run.dependency_edges().len() != expected_edges {
        return Err(LabError::ResearchBundle(ResearchBundleError::Integrity {
            detail: "AccountBacktest dependency roster has the wrong cardinality".into(),
        }));
    }
    for (index, opt_id) in projection.run.ordered_opt_runs().iter().enumerate() {
        let dependency_base = index
            .checked_mul(3)
            .and_then(|value| value.checked_add(3))
            .ok_or_else(|| {
                LabError::ResearchBundle(resource_limit_u64(
                    "bundle_t3_dependency_ordinal",
                    u64::MAX,
                    u64::from(u32::MAX),
                ))
            })?;
        let record_edges = &projection.run.dependency_edges()[dependency_base
            ..dependency_base.checked_add(3).ok_or_else(|| {
                LabError::ResearchBundle(resource_limit_u64(
                    "bundle_t3_dependency_ordinal",
                    u64::MAX,
                    u64::from(u32::MAX),
                ))
            })?];
        let book_fingerprint = projection
            .run
            .ordered_book_fingerprints()
            .get(index)
            .ok_or_else(|| {
                LabError::ResearchBundle(ResearchBundleError::Integrity {
                    detail: "AccountBacktest Book roster is incomplete".into(),
                })
            })?;
        if record_edges[0].kind != AccountBacktestDependencyKind::OptRun
            || record_edges[0].to_id != opt_id.as_str()
            || record_edges[1].kind != AccountBacktestDependencyKind::Book
            || record_edges[1].to_id != *book_fingerprint
            || record_edges[2].kind != AccountBacktestDependencyKind::WeightArtifact
            || record_edges[2].to_id != record_edges[2].to_fingerprint
        {
            return Err(LabError::ResearchBundle(ResearchBundleError::Integrity {
                detail: "AccountBacktest materialized dependency edges do not exact-join".into(),
            }));
        }
        let manifest_base = dependency_base;
        let edges = [
            (
                ResearchBundleEdgeRole::T3OptRun,
                OPT_RUN_KEY_PREFIX,
                opt_id.as_str(),
            ),
            (
                ResearchBundleEdgeRole::T3Book,
                OPT_BOOK_KEY_PREFIX,
                book_fingerprint.as_str(),
            ),
            (
                ResearchBundleEdgeRole::T3WeightArtifact,
                OPT_WEIGHT_KEY_PREFIX,
                record_edges[2].to_id.as_str(),
            ),
        ];
        for (offset, (role, prefix, target_id)) in edges.into_iter().enumerate() {
            add_checkpoint_edge(
                graph,
                ACCOUNT_RUN_KEY_PREFIX,
                run_id,
                manifest_base.checked_add(offset).ok_or_else(|| {
                    LabError::ResearchBundle(resource_limit_u64(
                        "bundle_edge_ordinal",
                        u64::MAX,
                        u64::from(u32::MAX),
                    ))
                })?,
                role,
                prefix,
                target_id,
                limits,
                ledger,
            )
            .map_err(LabError::ResearchBundle)?;
        }
        derive_opt_graph_from_source(
            lab,
            opt_id,
            child_depth,
            true,
            graph,
            limits,
            ledger,
            probe,
            source,
        )?;
    }
    let producer_edge = projection.run.dependency_edges().last().ok_or_else(|| {
        LabError::ResearchBundle(ResearchBundleError::Integrity {
            detail: "AccountBacktest producer dependency is missing".into(),
        })
    })?;
    if producer_edge.kind != AccountBacktestDependencyKind::Producer
        || producer_edge.to_id != projection.run.producer_code_hash()
        || producer_edge.to_fingerprint != projection.run.producer_code_hash()
    {
        return Err(LabError::ResearchBundle(ResearchBundleError::Integrity {
            detail: "AccountBacktest producer dependency does not exact-join".into(),
        }));
    }
    add_code_hash(
        graph,
        ACCOUNT_RUN_KEY_PREFIX,
        run_id,
        0,
        ResearchBundleCodeHashRole::AccountBacktestProducer,
        projection.run.producer_code_hash(),
        limits,
        ledger,
    )
    .map_err(LabError::ResearchBundle)?;

    ledger.release(projection.live_bytes);
    Ok(())
}

fn derive_research_bundle_graph<'a, F>(
    lab: &AlfarsLab,
    roots: &[ResearchBundleRoot],
    limits: &ResearchBundleLimits,
    ledger: &mut AllocationLedger,
    probe: &mut FixedNodeProbe,
    source: &mut F,
) -> Result<DerivedResearchBundleGraph, LabError>
where
    F: FnMut(&str, usize) -> Result<Cow<'a, [u8]>, LabError>,
{
    let mut graph = DerivedResearchBundleGraph::new();
    for root in roots {
        match root {
            ResearchBundleRoot::StratRun { fingerprint } => derive_strat_graph_from_source(
                lab,
                fingerprint,
                0,
                &mut graph,
                limits,
                ledger,
                probe,
                source,
            )?,
            ResearchBundleRoot::OptRun { id } => derive_opt_graph_from_source(
                lab, id, 0, false, &mut graph, limits, ledger, probe, source,
            )?,
            ResearchBundleRoot::AccountBacktest { id } => derive_account_graph_from_source(
                lab, id, 0, &mut graph, limits, ledger, probe, source,
            )?,
        }
    }
    graph.canonicalize();
    Ok(graph)
}

fn checkpoint_roster_charge(checkpoints: &Vec<Checkpoint>) -> Result<usize, ResearchBundleError> {
    let mut bytes = checkpoints
        .capacity()
        .checked_mul(std::mem::size_of::<Checkpoint>())
        .ok_or_else(|| resource_limit_u64("bundle_checkpoint_roster_bytes", u64::MAX, u64::MAX))?;
    for checkpoint in checkpoints {
        bytes = bytes.checked_add(checkpoint.0.capacity()).ok_or_else(|| {
            resource_limit_u64("bundle_checkpoint_roster_bytes", u64::MAX, u64::MAX)
        })?;
    }
    Ok(bytes)
}

fn checkpoint_batch_charge(
    entries: &Vec<CheckpointBatchEntry>,
) -> Result<usize, ResearchBundleError> {
    let mut bytes = entries
        .capacity()
        .checked_mul(std::mem::size_of::<CheckpointBatchEntry>())
        .ok_or_else(|| resource_limit_u64("bundle_checkpoint_batch_bytes", u64::MAX, u64::MAX))?;
    for entry in entries {
        bytes = bytes
            .checked_add(entry.checkpoint.0.capacity())
            .and_then(|value| value.checked_add(entry.state.capacity()))
            .ok_or_else(|| {
                resource_limit_u64("bundle_checkpoint_batch_bytes", u64::MAX, u64::MAX)
            })?;
    }
    Ok(bytes)
}

fn snapshot_graph_checkpoints(
    lab: &AlfarsLab,
    graph: &DerivedResearchBundleGraph,
    limits: &ResearchBundleLimits,
    ledger: &mut AllocationLedger,
) -> Result<Vec<CheckpointBatchEntry>, LabError> {
    let mut checkpoints = Vec::new();
    alfars_core::resource::reserve_vec_exact(
        ledger,
        &mut checkpoints,
        graph.owners.len(),
        "bundle_checkpoint_roster",
    )
    .map_err(ResearchBundleError::from)
    .map_err(LabError::ResearchBundle)?;
    for owner in &graph.owners {
        checkpoints.push(Checkpoint::new(
            alfars_core::resource::copy_string(ledger, &owner.key, "bundle_checkpoint_key")
                .map_err(ResearchBundleError::from)
                .map_err(LabError::ResearchBundle)?,
        ));
    }
    let available = ledger
        .limit()
        .checked_sub(ledger.current())
        .ok_or_else(|| {
            LabError::ResearchBundle(resource_limit_u64(
                "bundle_checkpoint_snapshot_bytes",
                u64::MAX,
                u64::try_from(ledger.limit()).unwrap_or(u64::MAX),
            ))
        })?;
    let batch = lab
        .checkpoint_store()
        .snapshot_exact_batch(
            &checkpoints,
            graph.owners.len(),
            limits.max_blob_bytes,
            u64::try_from(available).unwrap_or(u64::MAX),
            available,
        )
        .map_err(|error| checkpoint_error(error, "ResearchBundle owner closure"))?;
    let batch_charge = checkpoint_batch_charge(&batch).map_err(LabError::ResearchBundle)?;
    ledger
        .charge_capacity("bundle_checkpoint_snapshot_bytes", batch_charge)
        .map_err(ResearchBundleError::from)
        .map_err(LabError::ResearchBundle)?;
    let roster_charge = checkpoint_roster_charge(&checkpoints).map_err(LabError::ResearchBundle)?;
    ledger.release(roster_charge);
    drop(checkpoints);
    if batch.len() != graph.owners.len()
        || batch
            .iter()
            .zip(&graph.owners)
            .any(|(entry, owner)| entry.checkpoint.0 != owner.key)
    {
        return Err(LabError::ResearchBundle(ResearchBundleError::Integrity {
            detail: "authoritative checkpoint snapshot differs from the derived owner roster"
                .into(),
        }));
    }
    Ok(batch)
}

fn batch_owner_bytes<'a>(
    batch: &'a [CheckpointBatchEntry],
    key: &str,
    maximum_bytes: usize,
) -> Result<Cow<'a, [u8]>, LabError> {
    let entry = batch
        .iter()
        .find(|entry| entry.checkpoint.0 == key)
        .ok_or_else(|| {
            LabError::ResearchBundle(ResearchBundleError::MissingOwner { id: key.into() })
        })?;
    if entry.state.len() > maximum_bytes {
        return Err(LabError::ResearchBundle(resource_limit(
            "bundle_owner_bytes",
            entry.state.len(),
            maximum_bytes,
        )));
    }
    Ok(Cow::Borrowed(&entry.state))
}

fn owner_descriptors_from_batch(
    graph: &DerivedResearchBundleGraph,
    batch: &[CheckpointBatchEntry],
    limits: &ResearchBundleLimits,
    ledger: &mut AllocationLedger,
) -> Result<Vec<ResearchBundleOwnerDescriptor>, LabError> {
    if graph.owners.len() != batch.len() {
        return Err(LabError::ResearchBundle(ResearchBundleError::Integrity {
            detail: "owner descriptor roster differs from checkpoint snapshot".into(),
        }));
    }
    let mut descriptors = Vec::new();
    alfars_core::resource::reserve_vec_exact(
        ledger,
        &mut descriptors,
        graph.owners.len(),
        "bundle_owner_descriptor_roster",
    )
    .map_err(ResearchBundleError::from)
    .map_err(LabError::ResearchBundle)?;
    for owner in &graph.owners {
        let entry = batch
            .iter()
            .find(|entry| entry.checkpoint.0 == owner.key)
            .ok_or_else(|| {
                LabError::ResearchBundle(ResearchBundleError::MissingOwner {
                    id: owner.key.clone(),
                })
            })?;
        let descriptor = owner_descriptor_from_bytes(
            owner.kind.clone(),
            alfars_core::resource::copy_string(ledger, &owner.id, "bundle_owner_descriptor_id")
                .map_err(ResearchBundleError::from)
                .map_err(LabError::ResearchBundle)?,
            alfars_core::resource::copy_string(ledger, &owner.key, "bundle_owner_descriptor_key")
                .map_err(ResearchBundleError::from)
                .map_err(LabError::ResearchBundle)?,
            owner.codec.clone(),
            &entry.state,
            limits,
            ledger,
        )
        .map_err(LabError::ResearchBundle)?;
        if let Some(previous) = descriptors
            .iter()
            .find(|previous: &&ResearchBundleOwnerDescriptor| previous.sha256 == descriptor.sha256)
        {
            let previous_bytes = batch
                .iter()
                .find(|entry| entry.checkpoint.0 == previous.key)
                .map(|entry| entry.state.as_slice())
                .ok_or_else(|| {
                    LabError::ResearchBundle(ResearchBundleError::MissingOwner {
                        id: previous.key.clone(),
                    })
                })?;
            if previous.size != descriptor.size || previous_bytes != entry.state {
                return Err(LabError::ResearchBundle(ResearchBundleError::Integrity {
                    detail: "ResearchBundle full-digest collision has different owner bytes".into(),
                }));
            }
        }
        descriptors.push(descriptor);
    }
    Ok(descriptors)
}

fn owner_specs_charge(owners: &Vec<ResearchBundleOwnerSpec>) -> Result<usize, ResearchBundleError> {
    let mut bytes = owners
        .capacity()
        .checked_mul(std::mem::size_of::<ResearchBundleOwnerSpec>())
        .ok_or_else(|| resource_limit_u64("bundle_owner_spec_bytes", u64::MAX, u64::MAX))?;
    for owner in owners {
        bytes = bytes
            .checked_add(owner.id.capacity())
            .and_then(|value| value.checked_add(owner.key.capacity()))
            .ok_or_else(|| resource_limit_u64("bundle_owner_spec_bytes", u64::MAX, u64::MAX))?;
    }
    Ok(bytes)
}

fn owner_descriptors_charge(
    descriptors: &Vec<ResearchBundleOwnerDescriptor>,
) -> Result<usize, ResearchBundleError> {
    let mut bytes = descriptors
        .capacity()
        .checked_mul(std::mem::size_of::<ResearchBundleOwnerDescriptor>())
        .ok_or_else(|| resource_limit_u64("bundle_owner_descriptor_bytes", u64::MAX, u64::MAX))?;
    for descriptor in descriptors {
        bytes = bytes
            .checked_add(descriptor.id.capacity())
            .and_then(|value| value.checked_add(descriptor.key.capacity()))
            .and_then(|value| value.checked_add(descriptor.sha256.capacity()))
            .ok_or_else(|| {
                resource_limit_u64("bundle_owner_descriptor_bytes", u64::MAX, u64::MAX)
            })?;
    }
    Ok(bytes)
}

fn distinct_blob_totals(
    descriptors: &[ResearchBundleOwnerDescriptor],
    limits: &ResearchBundleLimits,
) -> Result<(u64, u64), ResearchBundleError> {
    let mut blob_count = 0_u64;
    let mut payload_bytes = 0_u64;
    for (index, descriptor) in descriptors.iter().enumerate() {
        if descriptors[..index]
            .iter()
            .any(|previous| previous.sha256 == descriptor.sha256)
        {
            continue;
        }
        blob_count = blob_count.checked_add(1).ok_or_else(|| {
            resource_limit_u64(
                "bundle_blob_count",
                u64::MAX,
                u64::try_from(limits.max_entries).unwrap_or(u64::MAX),
            )
        })?;
        payload_bytes = payload_bytes.checked_add(descriptor.size).ok_or_else(|| {
            resource_limit_u64("bundle_payload_bytes", u64::MAX, limits.max_payload_bytes)
        })?;
        if payload_bytes > limits.max_payload_bytes {
            return Err(resource_limit_u64(
                "bundle_payload_bytes",
                payload_bytes,
                limits.max_payload_bytes,
            ));
        }
    }
    Ok((blob_count, payload_bytes))
}

fn manifest_blob_digest_roster(
    manifest: &ResearchBundleManifest,
    ledger: &mut AllocationLedger,
) -> Result<Vec<String>, ResearchBundleError> {
    let expected = usize::try_from(manifest.blob_count).map_err(|_| {
        resource_limit_u64(
            "bundle_manifest_blob_roster",
            manifest.blob_count,
            u64::try_from(manifest.owners.len()).unwrap_or(u64::MAX),
        )
    })?;
    let mut digests = Vec::new();
    alfars_core::resource::reserve_vec_exact(
        ledger,
        &mut digests,
        expected,
        "bundle_manifest_blob_roster",
    )?;
    for owner in &manifest.owners {
        if digests.iter().any(|digest| digest == &owner.sha256) {
            continue;
        }
        digests.push(alfars_core::resource::copy_string(
            ledger,
            &owner.sha256,
            "bundle_manifest_blob_digest",
        )?);
    }
    digests.sort_unstable_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
    if digests.len() != expected {
        return Err(ResearchBundleError::Integrity {
            detail: "ResearchBundle unique digest roster differs from blob_count".into(),
        });
    }
    Ok(digests)
}

fn verify_graph_against_manifest(
    lab: &AlfarsLab,
    manifest: &ResearchBundleManifest,
    batch: &[CheckpointBatchEntry],
    limits: &ResearchBundleLimits,
    ledger: &mut AllocationLedger,
    probe: &mut FixedNodeProbe,
) -> Result<(), LabError> {
    let mut source = |key: &str, maximum_bytes: usize| batch_owner_bytes(batch, key, maximum_bytes);
    let graph =
        derive_research_bundle_graph(lab, &manifest.roots, limits, ledger, probe, &mut source)?;
    let descriptors = owner_descriptors_from_batch(&graph, batch, limits, ledger)?;
    if descriptors != manifest.owners
        || graph.edges != manifest.edges
        || graph.code_hashes != manifest.code_hashes
    {
        return Err(LabError::ResearchBundle(ResearchBundleError::Integrity {
            detail: "ResearchBundle manifest differs from the rederived owner closure".into(),
        }));
    }
    let descriptor_charge =
        owner_descriptors_charge(&descriptors).map_err(LabError::ResearchBundle)?;
    ledger.release(descriptor_charge);
    drop(descriptors);
    graph.release_allocation_charge(ledger);
    Ok(())
}

fn build_export_manifest(
    roots: Vec<ResearchBundleRoot>,
    graph: DerivedResearchBundleGraph,
    batch: &[CheckpointBatchEntry],
    limits: &ResearchBundleLimits,
    ledger: &mut AllocationLedger,
) -> Result<(ResearchBundleManifest, Vec<u8>, String), LabError> {
    let descriptors = owner_descriptors_from_batch(&graph, batch, limits, ledger)?;
    let (blob_count, payload_bytes) =
        distinct_blob_totals(&descriptors, limits).map_err(LabError::ResearchBundle)?;
    let DerivedResearchBundleGraph {
        owners,
        edges,
        code_hashes,
    } = graph;
    let spec_charge = owner_specs_charge(&owners).map_err(LabError::ResearchBundle)?;
    ledger.release(spec_charge);
    drop(owners);
    let mut manifest = ResearchBundleManifest {
        format: alfars_core::resource::copy_string(
            ledger,
            RESEARCH_BUNDLE_FORMAT,
            "bundle_manifest_format",
        )
        .map_err(ResearchBundleError::from)
        .map_err(LabError::ResearchBundle)?,
        format_version: RESEARCH_BUNDLE_FORMAT_VERSION,
        media_type: alfars_core::resource::copy_string(
            ledger,
            RESEARCH_BUNDLE_MEDIA_TYPE,
            "bundle_manifest_media_type",
        )
        .map_err(ResearchBundleError::from)
        .map_err(LabError::ResearchBundle)?,
        composition: ResearchBundleComposition::ComposedIndependentEvidence,
        producer: ResearchBundleProducer::current().map_err(LabError::ResearchBundle)?,
        roots,
        owners: descriptors,
        edges,
        code_hashes,
        blob_count,
        payload_bytes,
        bundle_id: String::new(),
    };
    let (manifest_bytes, manifest_sha256) =
        seal_manifest(&mut manifest, limits, ledger).map_err(LabError::ResearchBundle)?;
    Ok((manifest, manifest_bytes, manifest_sha256))
}

fn archive_members_charge(
    members: &Vec<super::research_bundle_transport::ResearchBundleArchiveMember>,
) -> Result<usize, ResearchBundleError> {
    let mut bytes = members
        .capacity()
        .checked_mul(std::mem::size_of::<
            super::research_bundle_transport::ResearchBundleArchiveMember,
        >())
        .ok_or_else(|| resource_limit_u64("bundle_archive_member_bytes", u64::MAX, u64::MAX))?;
    for member in members {
        bytes = bytes
            .checked_add(member.name.capacity())
            .and_then(|value| value.checked_add(member.bytes.capacity()))
            .ok_or_else(|| resource_limit_u64("bundle_archive_member_bytes", u64::MAX, u64::MAX))?;
    }
    Ok(bytes)
}

fn build_archive_members(
    manifest_bytes: Vec<u8>,
    manifest: &ResearchBundleManifest,
    batch: &[CheckpointBatchEntry],
    ledger: &mut AllocationLedger,
) -> Result<Vec<super::research_bundle_transport::ResearchBundleArchiveMember>, LabError> {
    let member_count = usize::try_from(manifest.blob_count)
        .ok()
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| {
            LabError::ResearchBundle(resource_limit_u64(
                "bundle_archive_members",
                u64::MAX,
                u64::try_from(manifest.owners.len()).unwrap_or(u64::MAX),
            ))
        })?;
    let mut members = Vec::new();
    alfars_core::resource::reserve_vec_exact(
        ledger,
        &mut members,
        member_count,
        "bundle_archive_member_roster",
    )
    .map_err(ResearchBundleError::from)
    .map_err(LabError::ResearchBundle)?;
    members.push(
        super::research_bundle_transport::ResearchBundleArchiveMember {
            name: alfars_core::resource::copy_string(
                ledger,
                "manifest.json",
                "bundle_manifest_member_name",
            )
            .map_err(ResearchBundleError::from)
            .map_err(LabError::ResearchBundle)?,
            bytes: manifest_bytes,
        },
    );
    for (index, descriptor) in manifest.owners.iter().enumerate() {
        if manifest.owners[..index]
            .iter()
            .any(|previous| previous.sha256 == descriptor.sha256)
        {
            continue;
        }
        let entry = batch
            .iter()
            .find(|entry| entry.checkpoint.0 == descriptor.key)
            .ok_or_else(|| {
                LabError::ResearchBundle(ResearchBundleError::MissingOwner {
                    id: descriptor.key.clone(),
                })
            })?;
        let name = joined_key(
            "blobs/sha256/",
            &descriptor.sha256,
            ledger,
            "bundle_blob_member_name",
        )
        .map_err(LabError::ResearchBundle)?;
        let bytes =
            alfars_core::resource::copy_bytes(ledger, &entry.state, "bundle_blob_member_bytes")
                .map_err(ResearchBundleError::from)
                .map_err(LabError::ResearchBundle)?;
        members.push(super::research_bundle_transport::ResearchBundleArchiveMember { name, bytes });
    }
    if members.len() != member_count {
        return Err(LabError::ResearchBundle(ResearchBundleError::Integrity {
            detail: "ResearchBundle archive member count differs from the manifest".into(),
        }));
    }
    members[1..].sort_unstable_by(|left, right| left.name.as_bytes().cmp(right.name.as_bytes()));
    Ok(members)
}

fn validate_owner_descriptor(
    owner: &ResearchBundleOwnerDescriptor,
    limits: &ResearchBundleLimits,
) -> Result<(), ResearchBundleError> {
    validate_name(&owner.id, limits, "bundle_owner_id")?;
    validate_name(&owner.key, limits, "bundle_owner_key")?;
    validate_sha256(&owner.sha256, "bundle_owner_sha256")?;
    let (prefix, codec) = owner_kind_contract(&owner.kind);
    if owner.key.strip_prefix(prefix) != Some(owner.id.as_str())
        || owner.codec != codec
        || owner.version != 1
    {
        return Err(ResearchBundleError::Integrity {
            detail: "ResearchBundle owner kind/id/key/codec/version mismatch".into(),
        });
    }
    if owner.size > limits.max_blob_bytes {
        return Err(resource_limit_u64(
            "bundle_blob_bytes",
            owner.size,
            limits.max_blob_bytes,
        ));
    }
    Ok(())
}

fn owner_descriptor_from_bytes(
    kind: ResearchBundleOwnerKind,
    id: String,
    key: String,
    codec: ResearchBundleOwnerCodec,
    bytes: &[u8],
    limits: &ResearchBundleLimits,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<ResearchBundleOwnerDescriptor, ResearchBundleError> {
    let size = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    if size > limits.max_blob_bytes {
        return Err(resource_limit_u64(
            "bundle_blob_bytes",
            size,
            limits.max_blob_bytes,
        ));
    }
    let digest = Sha256::digest(bytes);
    let mut digest_bytes = [0_u8; 32];
    digest_bytes.copy_from_slice(&digest);
    let descriptor = ResearchBundleOwnerDescriptor {
        kind,
        id,
        key,
        codec,
        version: 1,
        size,
        sha256: lower_hex_digest(&digest_bytes, ledger, "bundle_owner_sha256_bytes")?,
    };
    validate_owner_descriptor(&descriptor, limits)?;
    Ok(descriptor)
}

fn edge_role_rank(role: &ResearchBundleEdgeRole) -> u8 {
    match role {
        ResearchBundleEdgeRole::StratInput => 0,
        ResearchBundleEdgeRole::StratCommonLabel => 1,
        ResearchBundleEdgeRole::StratComparison => 2,
        ResearchBundleEdgeRole::StratReference => 3,
        ResearchBundleEdgeRole::StratModel => 4,
        ResearchBundleEdgeRole::StratResearchScope => 5,
        ResearchBundleEdgeRole::StratFactorRelease => 6,
        ResearchBundleEdgeRole::StratFactorEvaluation => 7,
        ResearchBundleEdgeRole::StratFactorValue => 8,
        ResearchBundleEdgeRole::StratFactorValueContent => 9,
        ResearchBundleEdgeRole::StratFactorPerformance => 10,
        ResearchBundleEdgeRole::StratFactorValueFingerprint => 11,
        ResearchBundleEdgeRole::StratStrictBindingFingerprint => 12,
        ResearchBundleEdgeRole::OptPreparation => 13,
        ResearchBundleEdgeRole::OptStrat => 14,
        ResearchBundleEdgeRole::OptUniverse => 15,
        ResearchBundleEdgeRole::OptMembership => 16,
        ResearchBundleEdgeRole::OptBenchmark => 17,
        ResearchBundleEdgeRole::OptReturns => 18,
        ResearchBundleEdgeRole::OptCovariance => 19,
        ResearchBundleEdgeRole::OptStyles => 20,
        ResearchBundleEdgeRole::OptProblem => 21,
        ResearchBundleEdgeRole::OptWeight => 22,
        ResearchBundleEdgeRole::OptSolveEvidence => 23,
        ResearchBundleEdgeRole::OptComparison => 24,
        ResearchBundleEdgeRole::OptBook => 25,
        ResearchBundleEdgeRole::OptStyleRelease => 26,
        ResearchBundleEdgeRole::OptStyleValue => 27,
        ResearchBundleEdgeRole::OptStyleValueContent => 28,
        ResearchBundleEdgeRole::OptStyleValueFingerprint => 29,
        ResearchBundleEdgeRole::OptPreviousRun => 30,
        ResearchBundleEdgeRole::OptAccountSource => 31,
        ResearchBundleEdgeRole::T3Request => 32,
        ResearchBundleEdgeRole::T3Market => 33,
        ResearchBundleEdgeRole::T3Rules => 34,
        ResearchBundleEdgeRole::T3OptRun => 35,
        ResearchBundleEdgeRole::T3Book => 36,
        ResearchBundleEdgeRole::T3WeightArtifact => 37,
    }
}

fn code_hash_role_rank(role: &ResearchBundleCodeHashRole) -> u8 {
    match role {
        ResearchBundleCodeHashRole::StratTrainingProducer => 0,
        ResearchBundleCodeHashRole::StratModelProducer => 1,
        ResearchBundleCodeHashRole::StratModelCodeCommit => 2,
        ResearchBundleCodeHashRole::OptSolverProducer => 3,
        ResearchBundleCodeHashRole::AccountBacktestProducer => 4,
    }
}

fn external_codec(role: &ResearchBundleEdgeRole) -> Option<&'static str> {
    Some(match role {
        ResearchBundleEdgeRole::StratResearchScope => "alfars-factor-research-scope-id-v1",
        ResearchBundleEdgeRole::StratFactorRelease | ResearchBundleEdgeRole::OptStyleRelease => {
            "alfars-factor-release-id-v1"
        }
        ResearchBundleEdgeRole::StratFactorEvaluation => "alfars-factor-evaluation-id-v1",
        ResearchBundleEdgeRole::StratFactorValue | ResearchBundleEdgeRole::OptStyleValue => {
            "alfars-factor-value-id-v1"
        }
        ResearchBundleEdgeRole::StratFactorValueContent
        | ResearchBundleEdgeRole::OptStyleValueContent => "alfars-factor-value-content-id-v1",
        ResearchBundleEdgeRole::StratFactorPerformance => {
            "alfars-factor-performance-snapshot-id-v1"
        }
        ResearchBundleEdgeRole::StratFactorValueFingerprint
        | ResearchBundleEdgeRole::OptStyleValueFingerprint => "alfars-factor-value-fingerprint-v1",
        ResearchBundleEdgeRole::StratStrictBindingFingerprint => {
            "alfars-factor-strict-binding-fingerprint-v1"
        }
        ResearchBundleEdgeRole::OptUniverse => "alfars-opt-universe-fingerprint-v1",
        ResearchBundleEdgeRole::OptMembership => "alfars-opt-membership-fingerprint-v1",
        ResearchBundleEdgeRole::OptBenchmark => "alfars-opt-benchmark-fingerprint-v1",
        ResearchBundleEdgeRole::OptReturns => "alfars-opt-returns-fingerprint-v1",
        ResearchBundleEdgeRole::OptCovariance => "alfars-opt-covariance-fingerprint-v1",
        ResearchBundleEdgeRole::OptStyles => "alfars-opt-styles-fingerprint-v1",
        _ => return None,
    })
}

fn validate_edge(
    edge: &ResearchBundleEdge,
    limits: &ResearchBundleLimits,
) -> Result<(), ResearchBundleError> {
    validate_name(&edge.from_key, limits, "bundle_edge_from_key")?;
    match (&edge.target, external_codec(&edge.role)) {
        (ResearchBundleEdgeTarget::Checkpoint { key }, None) => {
            validate_name(key, limits, "bundle_edge_checkpoint_key")?;
        }
        (
            ResearchBundleEdgeTarget::External {
                id,
                codec,
                fingerprint,
            },
            Some(expected_codec),
        ) => {
            validate_name(id, limits, "bundle_edge_external_id")?;
            validate_name(codec, limits, "bundle_edge_external_codec")?;
            validate_name(fingerprint, limits, "bundle_edge_external_fingerprint")?;
            if codec != expected_codec || id != fingerprint {
                return Err(ResearchBundleError::Integrity {
                    detail: "ResearchBundle external edge identity or codec is invalid".into(),
                });
            }
        }
        _ => {
            return Err(ResearchBundleError::Integrity {
                detail: "ResearchBundle edge role has the wrong target class".into(),
            });
        }
    }
    Ok(())
}

fn compare_edge_targets(
    left: &ResearchBundleEdgeTarget,
    right: &ResearchBundleEdgeTarget,
) -> Ordering {
    match (left, right) {
        (
            ResearchBundleEdgeTarget::Checkpoint { key: left },
            ResearchBundleEdgeTarget::Checkpoint { key: right },
        ) => left.as_bytes().cmp(right.as_bytes()),
        (
            ResearchBundleEdgeTarget::Checkpoint { .. },
            ResearchBundleEdgeTarget::External { .. },
        ) => Ordering::Less,
        (
            ResearchBundleEdgeTarget::External { .. },
            ResearchBundleEdgeTarget::Checkpoint { .. },
        ) => Ordering::Greater,
        (
            ResearchBundleEdgeTarget::External {
                id: left_id,
                codec: left_codec,
                fingerprint: left_fingerprint,
            },
            ResearchBundleEdgeTarget::External {
                id: right_id,
                codec: right_codec,
                fingerprint: right_fingerprint,
            },
        ) => left_id
            .as_bytes()
            .cmp(right_id.as_bytes())
            .then_with(|| left_codec.as_bytes().cmp(right_codec.as_bytes()))
            .then_with(|| {
                left_fingerprint
                    .as_bytes()
                    .cmp(right_fingerprint.as_bytes())
            }),
    }
}

fn compare_edges(left: &ResearchBundleEdge, right: &ResearchBundleEdge) -> Ordering {
    left.from_key
        .as_bytes()
        .cmp(right.from_key.as_bytes())
        .then_with(|| left.ordinal.cmp(&right.ordinal))
        .then_with(|| edge_role_rank(&left.role).cmp(&edge_role_rank(&right.role)))
        .then_with(|| compare_edge_targets(&left.target, &right.target))
}

fn compare_code_hashes(left: &ResearchBundleCodeHash, right: &ResearchBundleCodeHash) -> Ordering {
    left.owner_key
        .as_bytes()
        .cmp(right.owner_key.as_bytes())
        .then_with(|| left.ordinal.cmp(&right.ordinal))
        .then_with(|| code_hash_role_rank(&left.role).cmp(&code_hash_role_rank(&right.role)))
        .then_with(|| left.value.as_bytes().cmp(right.value.as_bytes()))
}

fn lower_hex_digest(
    digest: &[u8; 32],
    ledger: &mut alfars_core::resource::AllocationLedger,
    stage: &'static str,
) -> Result<String, ResearchBundleError> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::new();
    alfars_core::resource::reserve_string_exact(ledger, &mut output, 64, stage)?;
    for byte in digest {
        output.push(char::from(HEX[usize::from(byte >> 4)]));
        output.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    Ok(output)
}

fn bundle_identity_id(
    manifest: &ResearchBundleManifest,
    limits: &ResearchBundleLimits,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<String, ResearchBundleError> {
    let identity = ResearchBundleIdentity::from(manifest);
    let identity_bytes = alfars_core::resource::canonical_json_to_vec(
        &identity,
        ledger,
        "bundle_identity_json_bytes",
    )?;
    if u64::try_from(identity_bytes.len()).unwrap_or(u64::MAX) > limits.max_manifest_bytes {
        let error = resource_limit_u64(
            "bundle_identity_json_bytes",
            u64::try_from(identity_bytes.len()).unwrap_or(u64::MAX),
            limits.max_manifest_bytes,
        );
        ledger.release(identity_bytes.capacity());
        return Err(error);
    }
    let mut hasher = Sha256::new();
    hasher.update(RESEARCH_BUNDLE_ID_DOMAIN);
    hasher.update(
        u64::try_from(identity_bytes.len())
            .map_err(|_| {
                resource_limit_u64(
                    "bundle_identity_json_bytes",
                    u64::MAX,
                    limits.max_manifest_bytes,
                )
            })?
            .to_be_bytes(),
    );
    hasher.update(&identity_bytes);
    ledger.release(identity_bytes.capacity());
    drop(identity_bytes);
    let digest = hasher.finalize();
    let mut bytes = [0_u8; 32];
    bytes.copy_from_slice(&digest);
    let suffix = lower_hex_digest(&bytes, ledger, "bundle_id_bytes")?;
    let mut output = String::new();
    alfars_core::resource::reserve_string_exact(
        ledger,
        &mut output,
        RESEARCH_BUNDLE_ID_PREFIX.len() + suffix.len(),
        "bundle_id_bytes",
    )?;
    output.push_str(RESEARCH_BUNDLE_ID_PREFIX);
    output.push_str(&suffix);
    ledger.release(suffix.capacity());
    Ok(output)
}

fn seal_manifest(
    manifest: &mut ResearchBundleManifest,
    limits: &ResearchBundleLimits,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<(Vec<u8>, String), ResearchBundleError> {
    manifest.canonicalize();
    manifest.validate_shape(limits)?;
    if !manifest.bundle_id.is_empty() {
        return Err(ResearchBundleError::InvalidRequest {
            detail: "unsealed ResearchBundle manifest already has an id".into(),
        });
    }
    manifest.bundle_id = bundle_identity_id(manifest, limits, ledger)?;
    manifest.validate_bundle_id()?;
    let bytes = alfars_core::resource::canonical_json_to_vec(
        manifest,
        ledger,
        "bundle_manifest_json_bytes",
    )?;
    let manifest_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    if manifest_len > limits.max_manifest_bytes {
        return Err(resource_limit_u64(
            "bundle_manifest_json_bytes",
            manifest_len,
            limits.max_manifest_bytes,
        ));
    }
    let digest = Sha256::digest(&bytes);
    let mut digest_bytes = [0_u8; 32];
    digest_bytes.copy_from_slice(&digest);
    let manifest_sha256 = lower_hex_digest(&digest_bytes, ledger, "bundle_manifest_sha256_bytes")?;
    Ok((bytes, manifest_sha256))
}

fn validate_manifest_bytes(
    manifest: &ResearchBundleManifest,
    encoded: &[u8],
    limits: &ResearchBundleLimits,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<String, ResearchBundleError> {
    manifest.validate_shape(limits)?;
    manifest.validate_bundle_id()?;
    let encoded_len = u64::try_from(encoded.len()).unwrap_or(u64::MAX);
    if encoded_len > limits.max_manifest_bytes {
        return Err(resource_limit_u64(
            "bundle_manifest_json_bytes",
            encoded_len,
            limits.max_manifest_bytes,
        ));
    }
    let canonical = alfars_core::resource::canonical_json_to_vec(
        manifest,
        ledger,
        "bundle_manifest_validation_bytes",
    )?;
    if canonical.as_slice() != encoded {
        ledger.release(canonical.capacity());
        return Err(ResearchBundleError::Integrity {
            detail: "ResearchBundle manifest JSON is not canonical".into(),
        });
    }
    ledger.release(canonical.capacity());
    let expected_id = bundle_identity_id(manifest, limits, ledger)?;
    if expected_id != manifest.bundle_id {
        ledger.release(expected_id.capacity());
        return Err(ResearchBundleError::Integrity {
            detail: "ResearchBundle id does not match its canonical identity".into(),
        });
    }
    ledger.release(expected_id.capacity());
    let digest = Sha256::digest(encoded);
    let mut digest_bytes = [0_u8; 32];
    digest_bytes.copy_from_slice(&digest);
    lower_hex_digest(
        &digest_bytes,
        ledger,
        "bundle_manifest_sha256_validation_bytes",
    )
}

fn checked_json_budget(
    limits: &ResearchBundleLimits,
) -> Result<(usize, usize), ResearchBundleError> {
    let weighted_entries = limits
        .max_roots
        .checked_mul(3)
        .and_then(|value| {
            limits
                .max_entries
                .checked_mul(8)
                .and_then(|owners| value.checked_add(owners))
        })
        .and_then(|value| {
            limits
                .max_edges
                .checked_mul(9)
                .and_then(|edges| value.checked_add(edges))
        })
        .and_then(|value| {
            limits
                .max_code_hashes
                .checked_mul(5)
                .and_then(|hashes| value.checked_add(hashes))
        })
        .and_then(|value| value.checked_add(32))
        .ok_or_else(|| {
            resource_limit_u64(
                "bundle_manifest_json_entries",
                u64::MAX,
                u64::try_from(limits.max_task_allocation_bytes).unwrap_or(u64::MAX),
            )
        })?;
    let values = weighted_entries.checked_add(1).ok_or_else(|| {
        resource_limit_u64(
            "bundle_manifest_json_values",
            u64::MAX,
            u64::try_from(limits.max_task_allocation_bytes).unwrap_or(u64::MAX),
        )
    })?;
    Ok((weighted_entries, values))
}

const BOUNDED_RESEARCH_BUNDLE_DECODE_FAILED: &str = "bounded JSON typed deserialization failed";

fn required_bounded_field<T>(
    field: Option<T>,
) -> Result<T, alfars_core::resource::BoundedJsonDeserializeError> {
    field.ok_or(alfars_core::resource::BoundedJsonDeserializeError::Invalid(
        BOUNDED_RESEARCH_BUNDLE_DECODE_FAILED,
    ))
}

fn decode_manifest_value(
    value: alfars_core::resource::BoundedJsonValue,
    ledger: &mut alfars_core::resource::AllocationLedger,
    probe: &mut alfars_core::resource::FixedNodeProbe,
) -> Result<ResearchBundleManifest, alfars_core::resource::BoundedJsonDeserializeError> {
    alfars_core::resource::deserialize_bounded_object_with(
        value,
        ledger,
        probe,
        |fields, ledger, probe| {
            let mut format = None;
            let mut format_version = None;
            let mut media_type = None;
            let mut composition = None;
            let mut producer = None;
            let mut roots = None;
            let mut owners = None;
            let mut edges = None;
            let mut code_hashes = None;
            let mut blob_count = None;
            let mut payload_bytes = None;
            let mut bundle_id = None;

            for (key, value) in fields {
                match key.as_str() {
                    "format" => format = Some(value.deserialize_owned(ledger, probe)?),
                    "format_version" => {
                        format_version = Some(value.deserialize_owned(ledger, probe)?);
                    }
                    "media_type" => media_type = Some(value.deserialize_owned(ledger, probe)?),
                    "composition" => {
                        composition = Some(value.deserialize_owned(ledger, probe)?);
                    }
                    "producer" => producer = Some(value.deserialize_owned(ledger, probe)?),
                    "roots" => {
                        roots = Some(alfars_core::resource::deserialize_bounded_vec(
                            value,
                            ledger,
                            probe,
                            "typed owner sequence",
                        )?);
                    }
                    "owners" => {
                        owners = Some(alfars_core::resource::deserialize_bounded_vec(
                            value,
                            ledger,
                            probe,
                            "typed owner sequence",
                        )?);
                    }
                    "edges" => {
                        edges = Some(alfars_core::resource::deserialize_bounded_vec(
                            value,
                            ledger,
                            probe,
                            "typed owner sequence",
                        )?);
                    }
                    "code_hashes" => {
                        code_hashes = Some(alfars_core::resource::deserialize_bounded_vec(
                            value,
                            ledger,
                            probe,
                            "typed owner sequence",
                        )?);
                    }
                    "blob_count" => blob_count = Some(value.deserialize_owned(ledger, probe)?),
                    "payload_bytes" => {
                        payload_bytes = Some(value.deserialize_owned(ledger, probe)?);
                    }
                    "bundle_id" => bundle_id = Some(value.deserialize_owned(ledger, probe)?),
                    _ => {
                        return Err(alfars_core::resource::BoundedJsonDeserializeError::Invalid(
                            BOUNDED_RESEARCH_BUNDLE_DECODE_FAILED,
                        ));
                    }
                }
            }

            Ok(ResearchBundleManifest {
                format: required_bounded_field(format)?,
                format_version: required_bounded_field(format_version)?,
                media_type: required_bounded_field(media_type)?,
                composition: required_bounded_field(composition)?,
                producer: required_bounded_field(producer)?,
                roots: required_bounded_field(roots)?,
                owners: required_bounded_field(owners)?,
                edges: required_bounded_field(edges)?,
                code_hashes: required_bounded_field(code_hashes)?,
                blob_count: required_bounded_field(blob_count)?,
                payload_bytes: required_bounded_field(payload_bytes)?,
                bundle_id: required_bounded_field(bundle_id)?,
            })
        },
    )
}

fn decode_manifest(
    encoded: &[u8],
    limits: &ResearchBundleLimits,
    ledger: &mut alfars_core::resource::AllocationLedger,
    probe: &mut alfars_core::resource::FixedNodeProbe,
) -> Result<ResearchBundleManifest, ResearchBundleError> {
    let maximum_input = usize::try_from(limits.max_manifest_bytes).map_err(|_| {
        resource_limit_u64(
            "bundle_manifest_json_bytes",
            limits.max_manifest_bytes,
            u64::try_from(usize::MAX).unwrap_or(u64::MAX),
        )
    })?;
    if encoded.len() > maximum_input {
        return Err(resource_limit(
            "bundle_manifest_json_bytes",
            encoded.len(),
            maximum_input,
        ));
    }
    let (max_total_entries, max_total_values) = checked_json_budget(limits)?;
    let max_container_entries = [
        limits.max_roots,
        limits.max_entries,
        limits.max_edges,
        limits.max_code_hashes,
        16,
    ]
    .into_iter()
    .max()
    .unwrap_or(16);
    let value = alfars_core::resource::parse_bounded_json(
        encoded,
        alfars_core::resource::BoundedJsonLimits {
            max_input_bytes: maximum_input,
            max_depth: 8,
            max_string_bytes: limits.max_name_bytes,
            max_number_bytes: 20,
            max_container_entries,
            max_total_entries,
            max_total_values,
        },
        ledger,
    )
    .map_err(|error| match error {
        alfars_core::resource::BoundedJsonError::Allocation(error) => error.into(),
        alfars_core::resource::BoundedJsonError::Invalid { offset, detail } => {
            ResearchBundleError::Integrity {
                detail: format!("invalid ResearchBundle manifest at byte {offset}: {detail}"),
            }
        }
    })?;
    decode_manifest_value(value, ledger, probe).map_err(|error| match error {
        alfars_core::resource::BoundedJsonDeserializeError::Allocation(error) => error.into(),
        alfars_core::resource::BoundedJsonDeserializeError::Invalid(detail) => {
            ResearchBundleError::Integrity {
                detail: format!("ResearchBundle manifest decode failed: {detail}"),
            }
        }
    })
}

fn import_marker_key(
    bundle_id: &str,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<String, ResearchBundleError> {
    let required = "lab.research-bundle."
        .len()
        .checked_add(bundle_id.len())
        .ok_or_else(|| resource_limit_u64("bundle_marker_key_bytes", u64::MAX, u64::MAX))?;
    let mut key = String::new();
    alfars_core::resource::reserve_string_exact(
        ledger,
        &mut key,
        required,
        "bundle_marker_key_bytes",
    )?;
    key.push_str("lab.research-bundle.");
    key.push_str(bundle_id);
    Ok(key)
}

fn encode_import_marker(
    manifest: &ResearchBundleManifest,
    manifest_sha256: &str,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<Vec<u8>, ResearchBundleError> {
    validate_sha256(manifest_sha256, "bundle_marker_manifest_sha256")?;
    alfars_core::resource::canonical_json_to_vec(
        &ResearchBundleImportMarkerRef {
            format: RESEARCH_BUNDLE_IMPORT_FORMAT,
            version: RESEARCH_BUNDLE_IMPORT_VERSION,
            manifest_sha256,
            manifest,
        },
        ledger,
        "bundle_import_marker_json_bytes",
    )
    .map_err(Into::into)
}

fn marker_lookup_limits(
    manifest: &ResearchBundleManifest,
    max_artifact_bytes: usize,
    max_task_allocation_bytes: usize,
) -> ResearchBundleLimits {
    let mut max_name_bytes = "blobs/sha256/".len() + 64;
    for root in &manifest.roots {
        max_name_bytes = max_name_bytes.max(root_id(root).len());
    }
    for owner in &manifest.owners {
        max_name_bytes = max_name_bytes
            .max(owner.id.len())
            .max(owner.key.len())
            .max(owner.codec.as_str().len());
    }
    for edge in &manifest.edges {
        max_name_bytes = max_name_bytes.max(edge.from_key.len());
        match &edge.target {
            ResearchBundleEdgeTarget::Checkpoint { key } => {
                max_name_bytes = max_name_bytes.max(key.len());
            }
            ResearchBundleEdgeTarget::External {
                id,
                codec,
                fingerprint,
            } => {
                max_name_bytes = max_name_bytes
                    .max(id.len())
                    .max(codec.len())
                    .max(fingerprint.len());
            }
        }
    }
    for code_hash in &manifest.code_hashes {
        max_name_bytes = max_name_bytes
            .max(code_hash.owner_key.len())
            .max(code_hash.value.len());
    }
    let max_blob_bytes = manifest
        .owners
        .iter()
        .map(|owner| owner.size)
        .max()
        .unwrap_or(1)
        .max(1)
        .min(u64::try_from(max_artifact_bytes).unwrap_or(u64::MAX));
    ResearchBundleLimits {
        max_roots: manifest.roots.len().max(1),
        max_entries: manifest.owners.len().max(1),
        max_edges: manifest.edges.len().max(1),
        max_code_hashes: manifest.code_hashes.len().max(1),
        max_depth: manifest.owners.len().saturating_add(1).max(1),
        max_name_bytes: max_name_bytes.max(1),
        max_manifest_bytes: u64::try_from(max_artifact_bytes).unwrap_or(u64::MAX),
        max_blob_bytes,
        max_archive_bytes: u64::try_from(max_artifact_bytes).unwrap_or(u64::MAX),
        max_payload_bytes: manifest.payload_bytes.max(1),
        max_task_allocation_bytes,
    }
}

fn decode_import_marker_value(
    value: alfars_core::resource::BoundedJsonValue,
    ledger: &mut alfars_core::resource::AllocationLedger,
    probe: &mut alfars_core::resource::FixedNodeProbe,
) -> Result<ResearchBundleImportMarker, alfars_core::resource::BoundedJsonDeserializeError> {
    alfars_core::resource::deserialize_bounded_object_with(
        value,
        ledger,
        probe,
        |fields, ledger, probe| {
            let mut format = None;
            let mut version = None;
            let mut manifest_sha256 = None;
            let mut manifest = None;

            for (key, value) in fields {
                match key.as_str() {
                    "format" => format = Some(value.deserialize_owned(ledger, probe)?),
                    "version" => version = Some(value.deserialize_owned(ledger, probe)?),
                    "manifest_sha256" => {
                        manifest_sha256 = Some(value.deserialize_owned(ledger, probe)?);
                    }
                    "manifest" => manifest = Some(decode_manifest_value(value, ledger, probe)?),
                    _ => {
                        return Err(alfars_core::resource::BoundedJsonDeserializeError::Invalid(
                            BOUNDED_RESEARCH_BUNDLE_DECODE_FAILED,
                        ));
                    }
                }
            }

            Ok(ResearchBundleImportMarker {
                format: required_bounded_field(format)?,
                version: required_bounded_field(version)?,
                manifest_sha256: required_bounded_field(manifest_sha256)?,
                manifest: required_bounded_field(manifest)?,
            })
        },
    )
}

fn decode_import_marker(
    encoded: &[u8],
    max_artifact_bytes: usize,
    max_task_allocation_bytes: usize,
    ledger: &mut alfars_core::resource::AllocationLedger,
    probe: &mut alfars_core::resource::FixedNodeProbe,
) -> Result<ResearchBundleImportMarker, ResearchBundleError> {
    if max_artifact_bytes == 0 || max_task_allocation_bytes == 0 {
        return Err(ResearchBundleError::InvalidRequest {
            detail: "bundle marker caps must be positive".into(),
        });
    }
    if encoded.len() > max_artifact_bytes {
        return Err(resource_limit(
            "bundle_import_marker_json_bytes",
            encoded.len(),
            max_artifact_bytes,
        ));
    }
    let value = alfars_core::resource::parse_bounded_json(
        encoded,
        alfars_core::resource::BoundedJsonLimits {
            max_input_bytes: max_artifact_bytes,
            max_depth: 10,
            max_string_bytes: max_artifact_bytes,
            max_number_bytes: 20,
            max_container_entries: max_artifact_bytes,
            max_total_entries: max_artifact_bytes,
            max_total_values: max_artifact_bytes,
        },
        ledger,
    )
    .map_err(|error| match error {
        alfars_core::resource::BoundedJsonError::Allocation(error) => error.into(),
        alfars_core::resource::BoundedJsonError::Invalid { offset, detail } => {
            ResearchBundleError::Integrity {
                detail: format!("invalid ResearchBundle marker at byte {offset}: {detail}"),
            }
        }
    })?;
    let marker = decode_import_marker_value(value, ledger, probe).map_err(|error| match error {
        alfars_core::resource::BoundedJsonDeserializeError::Allocation(error) => error.into(),
        alfars_core::resource::BoundedJsonDeserializeError::Invalid(detail) => {
            ResearchBundleError::Integrity {
                detail: format!("ResearchBundle marker decode failed: {detail}"),
            }
        }
    })?;
    if marker.format != RESEARCH_BUNDLE_IMPORT_FORMAT
        || marker.version != RESEARCH_BUNDLE_IMPORT_VERSION
    {
        return Err(ResearchBundleError::UnsupportedFormat {
            found: "invalid ResearchBundle import marker".into(),
        });
    }
    validate_sha256(&marker.manifest_sha256, "bundle_marker_manifest_sha256")?;
    let canonical = alfars_core::resource::canonical_json_to_vec(
        &ResearchBundleImportMarkerRef {
            format: &marker.format,
            version: marker.version,
            manifest_sha256: &marker.manifest_sha256,
            manifest: &marker.manifest,
        },
        ledger,
        "bundle_import_marker_validation_bytes",
    )?;
    if canonical.as_slice() != encoded {
        ledger.release(canonical.capacity());
        return Err(ResearchBundleError::Integrity {
            detail: "ResearchBundle import marker is not canonical".into(),
        });
    }
    ledger.release(canonical.capacity());
    let lookup_limits = marker_lookup_limits(
        &marker.manifest,
        max_artifact_bytes,
        max_task_allocation_bytes,
    );
    let manifest_bytes = alfars_core::resource::canonical_json_to_vec(
        &marker.manifest,
        ledger,
        "bundle_marker_manifest_validation_bytes",
    )?;
    let manifest_sha256 =
        validate_manifest_bytes(&marker.manifest, &manifest_bytes, &lookup_limits, ledger)?;
    ledger.release(manifest_bytes.capacity());
    if manifest_sha256 != marker.manifest_sha256 {
        ledger.release(manifest_sha256.capacity());
        return Err(ResearchBundleError::Integrity {
            detail: "ResearchBundle marker manifest digest mismatch".into(),
        });
    }
    ledger.release(manifest_sha256.capacity());
    Ok(marker)
}

fn archive_blob_bytes<'a>(
    archive: &'a super::research_bundle_transport::ValidatedResearchBundleArchive,
    manifest: &ResearchBundleManifest,
    key: &str,
    maximum_bytes: usize,
) -> Result<Cow<'a, [u8]>, LabError> {
    let owner = manifest
        .owners
        .iter()
        .find(|owner| owner.key == key)
        .ok_or_else(|| {
            LabError::ResearchBundle(ResearchBundleError::MissingOwner { id: key.into() })
        })?;
    let (_, bytes) = archive
        .blobs
        .iter()
        .find(|(digest, _)| digest == &owner.sha256)
        .ok_or_else(|| {
            LabError::ResearchBundle(ResearchBundleError::MissingOwner {
                id: owner.sha256.clone(),
            })
        })?;
    if bytes.len() > maximum_bytes {
        return Err(LabError::ResearchBundle(resource_limit(
            "bundle_owner_bytes",
            bytes.len(),
            maximum_bytes,
        )));
    }
    Ok(Cow::Borrowed(bytes))
}

fn validate_archive_blob_roster(
    archive: &super::research_bundle_transport::ValidatedResearchBundleArchive,
    manifest: &ResearchBundleManifest,
    limits: &ResearchBundleLimits,
) -> Result<(), ResearchBundleError> {
    let expected = usize::try_from(manifest.blob_count).map_err(|_| {
        resource_limit_u64(
            "bundle_blob_count",
            manifest.blob_count,
            u64::try_from(limits.max_entries).unwrap_or(u64::MAX),
        )
    })?;
    if archive.blobs.len() != expected {
        return Err(ResearchBundleError::Integrity {
            detail: "ResearchBundle archive blob roster differs from the manifest".into(),
        });
    }
    for (index, (digest, bytes)) in archive.blobs.iter().enumerate() {
        validate_sha256(digest, "bundle_archive_blob_sha256")?;
        if index > 0 && archive.blobs[index - 1].0.as_bytes() >= digest.as_bytes() {
            return Err(ResearchBundleError::Integrity {
                detail: "ResearchBundle archive blob roster is duplicate or noncanonical".into(),
            });
        }
        let mut matched = false;
        let mut invalid = false;
        for owner in manifest
            .owners
            .iter()
            .filter(|owner| owner.sha256 == *digest)
        {
            matched = true;
            invalid |= usize::try_from(owner.size).ok() != Some(bytes.len())
                || owner.size > limits.max_blob_bytes;
        }
        if !matched || invalid {
            return Err(ResearchBundleError::Integrity {
                detail: "ResearchBundle archive blob length or reachability is invalid".into(),
            });
        }
        let actual = Sha256::digest(bytes);
        let mut actual_bytes = [0_u8; 32];
        actual_bytes.copy_from_slice(&actual);
        let expected_bytes = decode_lower_hex_sha256(digest)?;
        if actual_bytes != expected_bytes {
            return Err(ResearchBundleError::Integrity {
                detail: "ResearchBundle archive blob digest mismatch".into(),
            });
        }
    }
    Ok(())
}

fn decode_lower_hex_sha256(value: &str) -> Result<[u8; 32], ResearchBundleError> {
    validate_sha256(value, "bundle_sha256")?;
    let mut output = [0_u8; 32];
    for (index, pair) in value.as_bytes().chunks_exact(2).enumerate() {
        let high = match pair[0] {
            b'0'..=b'9' => pair[0] - b'0',
            b'a'..=b'f' => pair[0] - b'a' + 10,
            _ => unreachable!("validate_sha256 admitted only lowercase hexadecimal"),
        };
        let low = match pair[1] {
            b'0'..=b'9' => pair[1] - b'0',
            b'a'..=b'f' => pair[1] - b'a' + 10,
            _ => unreachable!("validate_sha256 admitted only lowercase hexadecimal"),
        };
        output[index] = (high << 4) | low;
    }
    Ok(output)
}

fn owner_descriptors_from_archive(
    graph: &DerivedResearchBundleGraph,
    archive: &super::research_bundle_transport::ValidatedResearchBundleArchive,
    manifest: &ResearchBundleManifest,
    limits: &ResearchBundleLimits,
    ledger: &mut AllocationLedger,
) -> Result<Vec<ResearchBundleOwnerDescriptor>, LabError> {
    let mut descriptors = Vec::new();
    alfars_core::resource::reserve_vec_exact(
        ledger,
        &mut descriptors,
        graph.owners.len(),
        "bundle_owner_descriptor_roster",
    )
    .map_err(ResearchBundleError::from)
    .map_err(LabError::ResearchBundle)?;
    for owner in &graph.owners {
        let bytes = archive_blob_bytes(
            archive,
            manifest,
            &owner.key,
            usize::try_from(limits.max_blob_bytes).unwrap_or(usize::MAX),
        )?;
        descriptors.push(
            owner_descriptor_from_bytes(
                owner.kind.clone(),
                alfars_core::resource::copy_string(ledger, &owner.id, "bundle_owner_descriptor_id")
                    .map_err(ResearchBundleError::from)
                    .map_err(LabError::ResearchBundle)?,
                alfars_core::resource::copy_string(
                    ledger,
                    &owner.key,
                    "bundle_owner_descriptor_key",
                )
                .map_err(ResearchBundleError::from)
                .map_err(LabError::ResearchBundle)?,
                owner.codec.clone(),
                &bytes,
                limits,
                ledger,
            )
            .map_err(LabError::ResearchBundle)?,
        );
    }
    Ok(descriptors)
}

fn verify_archive_graph(
    lab: &AlfarsLab,
    archive: &super::research_bundle_transport::ValidatedResearchBundleArchive,
    manifest: &ResearchBundleManifest,
    limits: &ResearchBundleLimits,
    ledger: &mut AllocationLedger,
    probe: &mut FixedNodeProbe,
) -> Result<(), LabError> {
    let mut source =
        |key: &str, maximum_bytes: usize| archive_blob_bytes(archive, manifest, key, maximum_bytes);
    let graph =
        derive_research_bundle_graph(lab, &manifest.roots, limits, ledger, probe, &mut source)?;
    let descriptors = owner_descriptors_from_archive(&graph, archive, manifest, limits, ledger)?;
    if descriptors != manifest.owners
        || graph.edges != manifest.edges
        || graph.code_hashes != manifest.code_hashes
    {
        return Err(LabError::ResearchBundle(ResearchBundleError::Integrity {
            detail: "ResearchBundle manifest differs from its decoded archive closure".into(),
        }));
    }
    let descriptor_charge =
        owner_descriptors_charge(&descriptors).map_err(LabError::ResearchBundle)?;
    ledger.release(descriptor_charge);
    drop(descriptors);
    graph.release_allocation_charge(ledger);
    Ok(())
}

fn dependency_first_owner_order(
    manifest: &ResearchBundleManifest,
    ledger: &mut AllocationLedger,
) -> Result<Vec<usize>, ResearchBundleError> {
    let mut placed = Vec::new();
    alfars_core::resource::reserve_vec_exact(
        ledger,
        &mut placed,
        manifest.owners.len(),
        "bundle_dependency_state",
    )?;
    placed.resize(manifest.owners.len(), 0_u8);
    let mut order = Vec::new();
    alfars_core::resource::reserve_vec_exact(
        ledger,
        &mut order,
        manifest.owners.len(),
        "bundle_dependency_order",
    )?;
    while order.len() < manifest.owners.len() {
        let before = order.len();
        for (index, owner) in manifest.owners.iter().enumerate() {
            if placed[index] != 0 {
                continue;
            }
            let dependencies_ready = manifest
                .edges
                .iter()
                .filter(|edge| edge.from_key == owner.key)
                .filter_map(|edge| match &edge.target {
                    ResearchBundleEdgeTarget::Checkpoint { key } => Some(key),
                    ResearchBundleEdgeTarget::External { .. } => None,
                })
                .all(|key| {
                    manifest
                        .owners
                        .iter()
                        .position(|candidate| candidate.key == *key)
                        .is_some_and(|dependency| placed[dependency] != 0)
                });
            if dependencies_ready {
                placed[index] = 1;
                order.push(index);
            }
        }
        if order.len() == before {
            ledger.release(placed.capacity());
            return Err(ResearchBundleError::Integrity {
                detail: "ResearchBundle checkpoint dependency graph contains a cycle".into(),
            });
        }
    }
    ledger.release(placed.capacity());
    drop(placed);
    Ok(order)
}

fn checkpoint_entries_from_archive(
    archive: &super::research_bundle_transport::ValidatedResearchBundleArchive,
    manifest: &ResearchBundleManifest,
    manifest_sha256: &str,
    ledger: &mut AllocationLedger,
) -> Result<Vec<CheckpointBatchEntry>, LabError> {
    let order = dependency_first_owner_order(manifest, ledger).map_err(LabError::ResearchBundle)?;
    let entry_count = manifest.owners.len().checked_add(1).ok_or_else(|| {
        LabError::ResearchBundle(resource_limit_u64(
            "bundle_import_checkpoint_entries",
            u64::MAX,
            u64::try_from(manifest.owners.len()).unwrap_or(u64::MAX),
        ))
    })?;
    let mut entries = Vec::new();
    alfars_core::resource::reserve_vec_exact(
        ledger,
        &mut entries,
        entry_count,
        "bundle_import_checkpoint_entries",
    )
    .map_err(ResearchBundleError::from)
    .map_err(LabError::ResearchBundle)?;
    for index in &order {
        let owner = &manifest.owners[*index];
        let bytes = archive_blob_bytes(archive, manifest, &owner.key, usize::MAX)?;
        entries.push(CheckpointBatchEntry {
            checkpoint: Checkpoint::new(
                alfars_core::resource::copy_string(
                    ledger,
                    &owner.key,
                    "bundle_import_checkpoint_key",
                )
                .map_err(ResearchBundleError::from)
                .map_err(LabError::ResearchBundle)?,
            ),
            state: alfars_core::resource::copy_bytes(
                ledger,
                &bytes,
                "bundle_import_checkpoint_state",
            )
            .map_err(ResearchBundleError::from)
            .map_err(LabError::ResearchBundle)?,
        });
    }
    let order_charge = order
        .capacity()
        .checked_mul(std::mem::size_of::<usize>())
        .ok_or_else(|| {
            LabError::ResearchBundle(resource_limit_u64(
                "bundle_dependency_order",
                u64::MAX,
                u64::try_from(ledger.limit()).unwrap_or(u64::MAX),
            ))
        })?;
    ledger.release(order_charge);
    drop(order);
    let marker_key =
        import_marker_key(&manifest.bundle_id, ledger).map_err(LabError::ResearchBundle)?;
    let marker_bytes = encode_import_marker(manifest, manifest_sha256, ledger)
        .map_err(LabError::ResearchBundle)?;
    entries.push(CheckpointBatchEntry {
        checkpoint: Checkpoint::new(marker_key),
        state: marker_bytes,
    });
    Ok(entries)
}

fn checkpoint_entries_total(
    entries: &[CheckpointBatchEntry],
) -> Result<(u64, u64), ResearchBundleError> {
    let mut total = 0_u64;
    let mut maximum = 0_u64;
    for entry in entries {
        let bytes = u64::try_from(entry.state.len()).map_err(|_| {
            resource_limit_u64("bundle_import_checkpoint_bytes", u64::MAX, u64::MAX)
        })?;
        total = total.checked_add(bytes).ok_or_else(|| {
            resource_limit_u64("bundle_import_checkpoint_bytes", u64::MAX, u64::MAX)
        })?;
        maximum = maximum.max(bytes);
    }
    Ok((maximum, total))
}

fn snapshot_manifest_checkpoints(
    lab: &AlfarsLab,
    manifest: &ResearchBundleManifest,
    limits: &ResearchBundleLimits,
    ledger: &mut AllocationLedger,
) -> Result<Vec<CheckpointBatchEntry>, LabError> {
    let mut checkpoints = Vec::new();
    alfars_core::resource::reserve_vec_exact(
        ledger,
        &mut checkpoints,
        manifest.owners.len(),
        "bundle_lookup_checkpoint_roster",
    )
    .map_err(ResearchBundleError::from)
    .map_err(LabError::ResearchBundle)?;
    for owner in &manifest.owners {
        checkpoints.push(Checkpoint::new(
            alfars_core::resource::copy_string(ledger, &owner.key, "bundle_lookup_checkpoint_key")
                .map_err(ResearchBundleError::from)
                .map_err(LabError::ResearchBundle)?,
        ));
    }
    let available = ledger
        .limit()
        .checked_sub(ledger.current())
        .ok_or_else(|| {
            LabError::ResearchBundle(resource_limit_u64(
                "bundle_lookup_checkpoint_snapshot",
                u64::MAX,
                u64::try_from(ledger.limit()).unwrap_or(u64::MAX),
            ))
        })?;
    let batch = lab
        .checkpoint_store()
        .snapshot_exact_batch(
            &checkpoints,
            manifest.owners.len(),
            limits.max_blob_bytes,
            u64::try_from(available).unwrap_or(u64::MAX),
            available,
        )
        .map_err(|error| checkpoint_error(error, "ResearchBundle imported owner closure"))?;
    let batch_charge = checkpoint_batch_charge(&batch).map_err(LabError::ResearchBundle)?;
    ledger
        .charge_capacity("bundle_lookup_checkpoint_snapshot", batch_charge)
        .map_err(ResearchBundleError::from)
        .map_err(LabError::ResearchBundle)?;
    let roster_charge = checkpoint_roster_charge(&checkpoints).map_err(LabError::ResearchBundle)?;
    ledger.release(roster_charge);
    drop(checkpoints);
    if batch.len() != manifest.owners.len()
        || batch
            .iter()
            .zip(&manifest.owners)
            .any(|(entry, owner)| entry.checkpoint.0 != owner.key)
    {
        return Err(LabError::ResearchBundle(ResearchBundleError::Integrity {
            detail: "imported ResearchBundle checkpoint roster differs from its marker".into(),
        }));
    }
    Ok(batch)
}

fn load_validated_import_marker(
    lab: &AlfarsLab,
    bundle_id: &str,
    max_artifact_bytes: usize,
    ledger: &mut AllocationLedger,
) -> Result<ResearchBundleImportMarker, LabError> {
    if max_artifact_bytes == 0 || ledger.limit() == 0 {
        return Err(LabError::ResearchBundle(
            ResearchBundleError::InvalidRequest {
                detail: "bundle lookup caps must be positive".into(),
            },
        ));
    }
    let Some(suffix) = bundle_id.strip_prefix(RESEARCH_BUNDLE_ID_PREFIX) else {
        return Err(LabError::ResearchBundle(
            ResearchBundleError::InvalidRequest {
                detail: "bundle lookup id has the wrong prefix".into(),
            },
        ));
    };
    validate_sha256(suffix, "bundle_lookup_id").map_err(LabError::ResearchBundle)?;
    lab.research_local_persistence("research_bundle_manifest")?;

    let marker_key = import_marker_key(bundle_id, ledger).map_err(LabError::ResearchBundle)?;
    let mut marker_checkpoints = Vec::new();
    alfars_core::resource::reserve_vec_exact(
        ledger,
        &mut marker_checkpoints,
        1,
        "bundle_marker_checkpoint_roster",
    )
    .map_err(ResearchBundleError::from)
    .map_err(LabError::ResearchBundle)?;
    marker_checkpoints.push(Checkpoint::new(marker_key));
    let available = ledger
        .limit()
        .checked_sub(ledger.current())
        .ok_or_else(|| {
            LabError::ResearchBundle(resource_limit_u64(
                "bundle_marker_checkpoint_snapshot",
                u64::MAX,
                u64::try_from(ledger.limit()).unwrap_or(u64::MAX),
            ))
        })?;
    let marker_batch = lab
        .checkpoint_store()
        .snapshot_exact_batch(
            &marker_checkpoints,
            1,
            u64::try_from(max_artifact_bytes).unwrap_or(u64::MAX),
            u64::try_from(max_artifact_bytes).unwrap_or(u64::MAX),
            available,
        )
        .map_err(|error| checkpoint_error(error, bundle_id))?;
    let marker_batch_charge =
        checkpoint_batch_charge(&marker_batch).map_err(LabError::ResearchBundle)?;
    ledger
        .charge_capacity("bundle_marker_checkpoint_snapshot", marker_batch_charge)
        .map_err(ResearchBundleError::from)
        .map_err(LabError::ResearchBundle)?;
    let marker_roster_charge =
        checkpoint_roster_charge(&marker_checkpoints).map_err(LabError::ResearchBundle)?;
    ledger.release(marker_roster_charge);
    drop(marker_checkpoints);
    let marker_entry = marker_batch.first().ok_or_else(|| {
        LabError::ResearchBundle(ResearchBundleError::MissingOwner {
            id: bundle_id.into(),
        })
    })?;
    let mut probe = FixedNodeProbe::disabled();
    let marker = decode_import_marker(
        &marker_entry.state,
        max_artifact_bytes,
        ledger.limit(),
        ledger,
        &mut probe,
    )
    .map_err(LabError::ResearchBundle)?;
    if marker.manifest.bundle_id != bundle_id {
        return Err(LabError::ResearchBundle(ResearchBundleError::Integrity {
            detail: "ResearchBundle marker key and manifest id differ".into(),
        }));
    }
    ledger.release(marker_batch_charge);
    drop(marker_batch);

    let lookup_limits = marker_lookup_limits(&marker.manifest, max_artifact_bytes, ledger.limit());
    marker
        .manifest
        .validate_shape(&lookup_limits)
        .map_err(LabError::ResearchBundle)?;
    let owner_batch = snapshot_manifest_checkpoints(lab, &marker.manifest, &lookup_limits, ledger)?;
    let mut closure_probe = FixedNodeProbe::disabled();
    verify_graph_against_manifest(
        lab,
        &marker.manifest,
        &owner_batch,
        &lookup_limits,
        ledger,
        &mut closure_probe,
    )?;
    let owner_batch_charge =
        checkpoint_batch_charge(&owner_batch).map_err(LabError::ResearchBundle)?;
    ledger.release(owner_batch_charge);
    drop(owner_batch);
    Ok(marker)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResearchBundleImportReceipt {
    pub bundle_id: String,
    pub manifest_sha256: String,
    pub roots: Vec<ResearchBundleRoot>,
    pub inserted_owners: u64,
    pub reused_owners: u64,
    pub verified_blobs: u64,
    pub payload_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResearchBundleError {
    InvalidRequest {
        detail: String,
    },
    UnsupportedFormat {
        found: String,
    },
    PlatformIncompatible {
        found: String,
    },
    Integrity {
        detail: String,
    },
    Conflict {
        detail: String,
    },
    SourceNotFound,
    MissingOwner {
        id: String,
    },
    ResourceLimit {
        stage: String,
        requested: u64,
        limit: u64,
    },
    Io {
        detail: String,
    },
    RecoveryRequired {
        detail: String,
    },
}

impl fmt::Display for ResearchBundleError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for ResearchBundleError {}

fn checkpoint_error(error: PersistenceError, missing_id: &str) -> LabError {
    match error {
        PersistenceError::NotFound => LabError::ResearchBundle(ResearchBundleError::MissingOwner {
            id: missing_id.into(),
        }),
        other => AlfarsLab::map_persistence_error(other, |legacy| {
            LabError::ResearchBundle(ResearchBundleError::Integrity {
                detail: format!("checkpoint operation failed: {legacy}"),
            })
        }),
    }
}

impl From<alfars_core::resource::AllocationError> for ResearchBundleError {
    fn from(error: alfars_core::resource::AllocationError) -> Self {
        Self::ResourceLimit {
            stage: error.stage.to_string(),
            requested: error.requested,
            limit: error.limit,
        }
    }
}

impl From<alfars_core::resource::CanonicalJsonError> for ResearchBundleError {
    fn from(error: alfars_core::resource::CanonicalJsonError) -> Self {
        match error {
            alfars_core::resource::CanonicalJsonError::Allocation(error) => error.into(),
            alfars_core::resource::CanonicalJsonError::LengthOverflow => Self::ResourceLimit {
                stage: "canonical_json_length".into(),
                requested: u64::MAX,
                limit: u64::MAX,
            },
            alfars_core::resource::CanonicalJsonError::OutputTooSmall {
                required,
                available,
            } => Self::ResourceLimit {
                stage: "canonical_json_output".into(),
                requested: u64::try_from(required).unwrap_or(u64::MAX),
                limit: u64::try_from(available).unwrap_or(u64::MAX),
            },
            alfars_core::resource::CanonicalJsonError::Serialization(error) => Self::Integrity {
                detail: format!("canonical JSON serialization failed: {error}"),
            },
            alfars_core::resource::CanonicalJsonError::LengthMismatch { expected, written } => {
                Self::Integrity {
                    detail: format!(
                        "canonical JSON length mismatch: expected {expected}, wrote {written}"
                    ),
                }
            }
        }
    }
}

impl AlfarsLab {
    pub fn export_research_bundle(
        &self,
        roots: &[ResearchBundleRoot],
        destination: &Path,
        limits: &ResearchBundleLimits,
    ) -> Result<ResearchBundleManifest, LabError> {
        ResearchBundleProducer::current().map_err(LabError::ResearchBundle)?;
        limits.validate().map_err(LabError::ResearchBundle)?;
        let mut ledger = AllocationLedger::new(limits.max_task_allocation_bytes);
        let roots = canonical_roots(roots, limits, &mut ledger)?;
        let mut discovery_probe = FixedNodeProbe::disabled();
        let mut discovery_source = |key: &str, maximum_bytes: usize| {
            self.checkpoint_store()
                .load_bounded(&Checkpoint::new(key), maximum_bytes)
                .map(Cow::Owned)
                .map_err(|error| checkpoint_error(error, key))
        };
        let discovery = derive_research_bundle_graph(
            self,
            &roots,
            limits,
            &mut ledger,
            &mut discovery_probe,
            &mut discovery_source,
        )?;
        let batch = snapshot_graph_checkpoints(self, &discovery, limits, &mut ledger)?;
        discovery.release_allocation_charge(&mut ledger);
        drop(discovery);

        let mut authoritative_probe = FixedNodeProbe::disabled();
        let mut authoritative_source =
            |key: &str, maximum_bytes: usize| batch_owner_bytes(&batch, key, maximum_bytes);
        let authoritative = derive_research_bundle_graph(
            self,
            &roots,
            limits,
            &mut ledger,
            &mut authoritative_probe,
            &mut authoritative_source,
        )?;
        let (manifest, manifest_bytes, manifest_sha256) =
            build_export_manifest(roots, authoritative, &batch, limits, &mut ledger)?;
        let members = build_archive_members(manifest_bytes, &manifest, &batch, &mut ledger)?;
        super::research_bundle_transport::write_bundle_atomic(
            destination,
            &members,
            limits,
            &mut ledger,
        )
        .map_err(LabError::ResearchBundle)?;

        let member_charge = archive_members_charge(&members).map_err(LabError::ResearchBundle)?;
        ledger.release(member_charge);
        drop(members);
        let batch_charge = checkpoint_batch_charge(&batch).map_err(LabError::ResearchBundle)?;
        ledger.release(batch_charge);
        drop(batch);
        ledger.release(manifest_sha256.capacity());
        drop(manifest_sha256);
        Ok(manifest)
    }

    pub fn import_research_bundle(
        &self,
        source: &Path,
        limits: &ResearchBundleLimits,
    ) -> Result<ResearchBundleImportReceipt, LabError> {
        ResearchBundleProducer::current().map_err(LabError::ResearchBundle)?;
        limits.validate().map_err(LabError::ResearchBundle)?;
        self.research_local_persistence("import_research_bundle")?;
        let mut ledger = AllocationLedger::new(limits.max_task_allocation_bytes);
        let (archive, (manifest, manifest_sha256)) =
            super::research_bundle_transport::read_validate_bundle(
                source,
                limits,
                &mut ledger,
                |manifest_bytes, ledger| {
                    let mut manifest_probe = FixedNodeProbe::disabled();
                    let manifest =
                        decode_manifest(manifest_bytes, limits, ledger, &mut manifest_probe)?;
                    let manifest_sha256 =
                        validate_manifest_bytes(&manifest, manifest_bytes, limits, ledger)?;
                    let digest_roster = manifest_blob_digest_roster(&manifest, ledger)?;
                    Ok(((manifest, manifest_sha256), digest_roster))
                },
            )
            .map_err(LabError::ResearchBundle)?;
        validate_archive_blob_roster(&archive, &manifest, limits)
            .map_err(LabError::ResearchBundle)?;
        let mut closure_probe = FixedNodeProbe::disabled();
        verify_archive_graph(
            self,
            &archive,
            &manifest,
            limits,
            &mut ledger,
            &mut closure_probe,
        )?;

        let entries =
            checkpoint_entries_from_archive(&archive, &manifest, &manifest_sha256, &mut ledger)?;
        let expected_entries = manifest.owners.len().checked_add(1).ok_or_else(|| {
            LabError::ResearchBundle(resource_limit_u64(
                "bundle_import_checkpoint_entries",
                u64::MAX,
                u64::try_from(limits.max_entries).unwrap_or(u64::MAX),
            ))
        })?;
        if entries.len() != expected_entries {
            return Err(LabError::ResearchBundle(ResearchBundleError::Integrity {
                detail: "ResearchBundle import batch does not end in exactly one marker".into(),
            }));
        }
        let (maximum_record_bytes, total_record_bytes) =
            checkpoint_entries_total(&entries).map_err(LabError::ResearchBundle)?;
        let entry_charge = checkpoint_batch_charge(&entries).map_err(LabError::ResearchBundle)?;
        let available = ledger
            .limit()
            .checked_sub(ledger.current())
            .ok_or_else(|| {
                LabError::ResearchBundle(resource_limit_u64(
                    "bundle_import_checkpoint_transaction",
                    u64::MAX,
                    u64::try_from(ledger.limit()).unwrap_or(u64::MAX),
                ))
            })?;
        let checkpoint_task_limit = available.checked_add(entry_charge).ok_or_else(|| {
            LabError::ResearchBundle(resource_limit_u64(
                "bundle_import_checkpoint_transaction",
                u64::MAX,
                u64::try_from(ledger.limit()).unwrap_or(u64::MAX),
            ))
        })?;
        let receipt = self
            .checkpoint_store()
            .insert_if_absent_exact_batch(
                entries,
                expected_entries,
                maximum_record_bytes,
                total_record_bytes,
                checkpoint_task_limit,
            )
            .map_err(AlfarsLab::research_persistence_error)?;
        if receipt.inserted.checked_add(receipt.existing_same) != Some(expected_entries) {
            return Err(LabError::ResearchBundle(ResearchBundleError::Integrity {
                detail: "ResearchBundle checkpoint receipt has an invalid entry total".into(),
            }));
        }
        let (inserted_owners, reused_owners) = if receipt.inserted == 0 {
            let reused = receipt.existing_same.checked_sub(1).ok_or_else(|| {
                LabError::ResearchBundle(ResearchBundleError::Integrity {
                    detail: "ResearchBundle replay receipt omits its import marker".into(),
                })
            })?;
            (0, reused)
        } else {
            let inserted = receipt.inserted.checked_sub(1).ok_or_else(|| {
                LabError::ResearchBundle(ResearchBundleError::Integrity {
                    detail: "ResearchBundle import receipt omits its new marker".into(),
                })
            })?;
            (inserted, receipt.existing_same)
        };
        if inserted_owners.checked_add(reused_owners) != Some(manifest.owners.len()) {
            return Err(LabError::ResearchBundle(ResearchBundleError::Integrity {
                detail: "ResearchBundle owner receipt differs from its manifest".into(),
            }));
        }

        archive.release_allocation_charge(&mut ledger);
        drop(archive);
        let ResearchBundleManifest {
            roots,
            bundle_id,
            blob_count,
            payload_bytes,
            ..
        } = manifest;
        let inserted_owners = u64::try_from(inserted_owners).map_err(|_| {
            LabError::ResearchBundle(resource_limit_u64(
                "bundle_import_inserted_owners",
                u64::MAX,
                u64::MAX,
            ))
        })?;
        let reused_owners = u64::try_from(reused_owners).map_err(|_| {
            LabError::ResearchBundle(resource_limit_u64(
                "bundle_import_reused_owners",
                u64::MAX,
                u64::MAX,
            ))
        })?;
        Ok(ResearchBundleImportReceipt {
            bundle_id,
            manifest_sha256,
            roots,
            inserted_owners,
            reused_owners,
            verified_blobs: blob_count,
            payload_bytes,
        })
    }

    pub fn research_bundle_manifest(
        &self,
        bundle_id: &str,
        max_artifact_bytes: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<ResearchBundleManifest, LabError> {
        ResearchBundleProducer::current().map_err(LabError::ResearchBundle)?;
        let mut ledger = AllocationLedger::new(max_task_allocation_bytes);
        let marker =
            load_validated_import_marker(self, bundle_id, max_artifact_bytes, &mut ledger)?;
        Ok(marker.manifest)
    }

    pub fn reopen_research_bundle_root(
        &self,
        manifest: &ResearchBundleManifest,
        root: &ResearchBundleRoot,
        max_artifact_bytes: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<ResearchBundleRootRecord, LabError> {
        ResearchBundleProducer::current().map_err(LabError::ResearchBundle)?;
        let mut ledger = AllocationLedger::new(max_task_allocation_bytes);
        let marker = load_validated_import_marker(
            self,
            &manifest.bundle_id,
            max_artifact_bytes,
            &mut ledger,
        )?;
        if marker.manifest != *manifest {
            return Err(LabError::ResearchBundle(ResearchBundleError::Integrity {
                detail: "caller ResearchBundle manifest differs from the committed marker".into(),
            }));
        }
        if !marker.manifest.roots.contains(root) {
            return Err(LabError::ResearchBundle(
                ResearchBundleError::InvalidRequest {
                    detail: "requested root is not declared by the committed ResearchBundle".into(),
                },
            ));
        }
        drop(marker);
        match root {
            ResearchBundleRoot::StratRun { fingerprint } => self
                .committed_strat(fingerprint, max_artifact_bytes, max_task_allocation_bytes)
                .map(ResearchBundleRootRecord::StratRun),
            ResearchBundleRoot::OptRun { id } => self
                .committed_opt(id, max_artifact_bytes, max_task_allocation_bytes)
                .map(ResearchBundleRootRecord::OptRun),
            ResearchBundleRoot::AccountBacktest { id } => self
                .reopen_committed_account_backtest_with_limits(
                    id,
                    max_artifact_bytes,
                    max_task_allocation_bytes,
                )
                .map(ResearchBundleRootRecord::AccountBacktest),
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
#[path = "research_bundle_tests.rs"]
mod tests;

#[cfg(all(test, not(target_os = "linux")))]
mod unsupported_platform_tests {
    use super::*;
    use alfars_audit::{AuditEngine, SignerHandle};
    use alfars_core::temporal::{FrozenClock, Timestamp};
    use alfars_data::StorageHandle;
    use alfars_persistence::PersistenceStore;

    fn memory_lab() -> AlfarsLab {
        let clock = FrozenClock::new(Timestamp::from_micros(1));
        let storage = StorageHandle::new(91_001);
        let audit = AuditEngine::new(&clock, SignerHandle::new(), storage.clone());
        AlfarsLab::new(
            Box::new(clock),
            PersistenceStore::new(storage, "unsupported-platform".into()),
            audit,
        )
    }

    fn limits() -> ResearchBundleLimits {
        ResearchBundleLimits {
            max_roots: 1,
            max_entries: 1,
            max_edges: 1,
            max_code_hashes: 1,
            max_depth: 1,
            max_name_bytes: 1,
            max_manifest_bytes: 1,
            max_blob_bytes: 1,
            max_archive_bytes: 1,
            max_payload_bytes: 1,
            max_task_allocation_bytes: 1,
        }
    }

    fn assert_platform_incompatible(error: LabError) {
        assert!(matches!(
            error,
            LabError::ResearchBundle(ResearchBundleError::PlatformIncompatible { found })
                if found == std::env::consts::OS
        ));
    }

    #[test]
    fn research_bundle_unsupported_platform_precedes_io_and_checkpoint_access() {
        let lab = memory_lab();
        let directory = tempfile::tempdir().expect("create unsupported bundle parent");
        let destination = directory.path().join("must-not-be-created.alfars-bundle");
        let source = directory.path().join("does-not-exist.alfars-bundle");

        assert_platform_incompatible(
            lab.export_research_bundle(&[], &destination, &limits())
                .expect_err("non-Linux export must reject before request and destination access"),
        );
        assert!(!destination.exists());
        assert_platform_incompatible(
            lab.import_research_bundle(&source, &limits())
                .expect_err("non-Linux import must reject before source and backend access"),
        );
        assert!(!source.exists());
        assert_platform_incompatible(
            lab.research_bundle_manifest("missing", 0, 0)
                .expect_err("non-Linux manifest lookup must reject before checkpoint access"),
        );

        let root = ResearchBundleRoot::StratRun {
            fingerprint: "invalid".into(),
        };
        let manifest = ResearchBundleManifest {
            format: String::new(),
            format_version: 0,
            media_type: String::new(),
            composition: ResearchBundleComposition::ComposedIndependentEvidence,
            producer: ResearchBundleProducer {
                operating_system: ResearchBundleOperatingSystem::Linux,
                architecture: ResearchBundleArchitecture::X86_64,
                execution_target: ResearchBundleExecutionTarget::Cpu,
                pointer_width_bits: 64,
                endianness: ResearchBundleEndianness::Little,
            },
            roots: Vec::new(),
            owners: Vec::new(),
            edges: Vec::new(),
            code_hashes: Vec::new(),
            blob_count: 0,
            payload_bytes: 0,
            bundle_id: String::new(),
        };
        assert_platform_incompatible(
            lab.reopen_research_bundle_root(&manifest, &root, 0, 0)
                .expect_err("non-Linux reopen must reject before manifest and checkpoint access"),
        );
    }
}
