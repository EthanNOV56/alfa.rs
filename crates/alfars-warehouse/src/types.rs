//! Pure core warehouse contracts, manifests, rows, batches, heads, query DTOs,
//! and the 5 core measurement enums (ADR-018 — pure leaf, zero internal deps).

use std::collections::BTreeMap;
use std::io::{self, Write};
use std::path::{Component, Path, PathBuf};

use alfars_contracts::domain_ids::diag::{CohortId, FamilyPolicyId};
use alfars_contracts::domain_ids::warehouse::{
    FactorValueContentId, FactorValueId, NamespaceHeadKey, PerformanceSnapshotId,
    WarehouseArtifactId, WarehouseBatchId, WarehouseDependencyEdgeId, WarehouseForeignId,
    WarehouseIdError,
};
use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_persistence::PersistenceError;
use serde::{Deserialize, Serialize};

pub const WAREHOUSE_FORMAT_VERSION: u16 = 1;
pub const ARTIFACT_STORAGE_FORMAT: &str = "warehouse-artifact-raw-sha256-8m";
pub const ARTIFACT_CHUNK_BYTES: usize = 8_388_608;
pub(crate) const QUERY_INDEX_FANOUT: usize = 128;
pub(crate) const QUERY_INDEX_SPLIT: usize = QUERY_INDEX_FANOUT / 2;
pub(crate) const EXECUTION_ARTIFACT_KIND: &str = "controlled-opt-execution-prices";

pub fn warehouse_id_error(error: WarehouseIdError) -> PersistenceError {
    match error {
        WarehouseIdError::Integrity(reason) => PersistenceError::Integrity(reason),
        WarehouseIdError::LimitExceeded(reason) => PersistenceError::LimitExceeded(reason),
    }
}

pub(crate) fn sha256_digest(bytes: &[u8]) -> [u8; 32] {
    let mut sink = Sha256Sink::new();
    let _ = sink.write_all(bytes);
    sink.finish().1
}

pub(crate) fn hex_digest(digest: [u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for byte in digest {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

pub(crate) fn refuse_ungranted_execution_artifact(kind: &str) -> Result<(), PersistenceError> {
    if kind == EXECUTION_ARTIFACT_KIND {
        return Err(PersistenceError::ResearchUnsupportedFormat(
            "execution artifacts require explicit bounded execution admission".into(),
        ));
    }
    Ok(())
}

pub(crate) fn content_path(root: &Path, id: &str) -> PathBuf {
    root.join(&id[..2]).join(format!("{id}.parquet"))
}

pub(crate) fn is_query_index_artifact(kind: &str) -> bool {
    kind.starts_with("family-query-index-node")
}

pub(crate) fn namespace_key(namespace: &str) -> Result<String, PersistenceError> {
    Ok(NamespaceHeadKey::derive(namespace)
        .map_err(warehouse_id_error)?
        .as_str()
        .to_string())
}

pub(crate) fn path_text(path: &Path) -> Result<&str, PersistenceError> {
    path.to_str()
        .ok_or_else(|| integrity("warehouse path is not UTF-8"))
}

pub(crate) fn fs_error(error: io::Error) -> PersistenceError {
    PersistenceError::Internal(format!("factor warehouse filesystem: {error}"))
}

pub(crate) fn operational_attempt(
    kind: &str,
    id: &str,
    context: &ArtifactWriteContext,
) -> Result<String, PersistenceError> {
    let mut canonical = Canonical::domain(b"alfars.warehouse-operational-attempt\0");
    canonical.string(kind)?;
    canonical.string(id)?;
    canonical.u64(context.attempted_at_micros);
    canonical.string(&context.code_git_hash)?;
    canonical.string(&uuid::Uuid::new_v4().to_string())?;
    Ok(hex_digest(canonical.finish()))
}

// ---------------------------------------------------------------------------
// Five core measurement enums kept in clean core (zero legacy allowlists
// needed by alfars-py or alfars-distributed; ADR-018 §D2)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum FalseDiscoveryRateMethod {
    BenjaminiHochberg,
    BenjaminiYekutieli,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum AttemptNonEvaluationReason {
    PhaseOneIncomplete,
    HoldoutInferenceUnavailable,
    HoldoutObservationReuse,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum AttemptPValue {
    Evaluated { raw_two_sided_p_value: f64 },
    NotEvaluated { reason: AttemptNonEvaluationReason },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum PowerNotEvaluatedReason {
    MissingStandardError,
    NonPositiveStandardError,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum PowerStatus {
    Adequate,
    InadequateForDeclaredEffect,
    NotEvaluated { reason: PowerNotEvaluatedReason },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum OutOfSampleVerdict {
    Fresh,
    Reused,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum MultipleTestingTrigger {
    Cohort(CohortId),
    PolicyRevision(FamilyPolicyId),
}

// ---------------------------------------------------------------------------
// Core Warehouse Checkpoint Manifest (re-exported by crate::checkpoint)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarehouseCheckpoint {
    pub format_version: u16,
    pub namespace: String,
    pub key: WarehouseForeignId,
    pub revision: u64,
    pub previous_fingerprint: Option<String>,
    pub state: WarehouseArtifactManifest,
    pub artifacts: Vec<WarehouseArtifactManifest>,
    pub deterministic_fingerprint: String,
}

impl WarehouseCheckpoint {
    pub(crate) fn refuse_ungranted_execution_artifacts(&self) -> Result<(), PersistenceError> {
        for manifest in std::iter::once(&self.state).chain(&self.artifacts) {
            refuse_ungranted_execution_artifact(&manifest.artifact_kind)?;
        }
        Ok(())
    }

    pub(crate) fn fingerprint(&self) -> Result<String, PersistenceError> {
        let bytes = serde_json::to_vec(&(
            "alfars.warehouse-checkpoint.v1",
            self.format_version,
            &self.namespace,
            &self.key,
            self.revision,
            &self.previous_fingerprint,
            &self.state,
            &self.artifacts,
        ))
        .map_err(|e| integrity(e.to_string()))?;
        Ok(hex_digest(sha256_digest(&bytes)))
    }

    pub fn validate(&self) -> Result<(), PersistenceError> {
        self.refuse_ungranted_execution_artifacts()?;
        if self.format_version != 1
            || self.revision == 0
            || self.namespace.is_empty()
            || (self.revision == 1) != self.previous_fingerprint.is_none()
            || self.deterministic_fingerprint != self.fingerprint()?
        {
            return Err(integrity(
                "invalid checkpoint version, revision or fingerprint",
            ));
        }
        if let Some(previous) = &self.previous_fingerprint {
            validate_sha256_hex(previous, "checkpoint predecessor")?;
        }
        self.state.validate()?;
        let mut ids = std::collections::BTreeSet::from([&self.state.id]);
        if self
            .artifacts
            .windows(2)
            .any(|pair| pair[0].id >= pair[1].id)
        {
            return Err(integrity("checkpoint artifact roster is not canonical"));
        }
        for manifest in &self.artifacts {
            manifest.validate()?;
            if is_query_index_artifact(&manifest.artifact_kind) || !ids.insert(&manifest.id) {
                return Err(integrity(
                    "checkpoint has duplicate or query-index artifacts",
                ));
            }
        }
        if is_query_index_artifact(&self.state.artifact_kind) {
            return Err(integrity("checkpoint state cannot be a query index"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StablePanelVersion {
    pub format_version: u16,
    pub canonical_owner_bytes: Vec<u8>,
    pub canonical_payload_sha256: String,
    pub owner_fingerprint: String,
}

impl StablePanelVersion {
    pub fn from_owner_bytes(
        canonical_owner_bytes: Vec<u8>,
        owner_fingerprint: impl Into<String>,
    ) -> Result<Self, PersistenceError> {
        if canonical_owner_bytes.is_empty() {
            return Err(integrity("stable panel owner bytes are empty"));
        }
        let owner_fingerprint = owner_fingerprint.into();
        validate_sha256_hex(&owner_fingerprint, "stable panel owner fingerprint")?;
        let version = Self {
            format_version: WAREHOUSE_FORMAT_VERSION,
            canonical_payload_sha256: hex_digest(sha256_digest(&canonical_owner_bytes)),
            canonical_owner_bytes,
            owner_fingerprint,
        };
        version.validate()?;
        Ok(version)
    }

    pub fn validate(&self) -> Result<(), PersistenceError> {
        if self.format_version != WAREHOUSE_FORMAT_VERSION || self.canonical_owner_bytes.is_empty()
        {
            return Err(integrity("stable panel version has invalid format/payload"));
        }
        validate_sha256_hex(&self.owner_fingerprint, "stable panel owner fingerprint")?;
        if self.canonical_payload_sha256 != hex_digest(sha256_digest(&self.canonical_owner_bytes)) {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorValueManifest {
    pub format_version: u16,
    pub id: FactorValueId,
    pub content_id: FactorValueContentId,
    pub release_id: WarehouseForeignId,
    pub value_semantics_fingerprint: String,
    pub factor_value_artifact_id: WarehouseArtifactId,
    pub factor_value_fingerprint: String,
    pub stable_panel_version: StablePanelVersion,
    pub revision_chain_fingerprint: String,
    pub quality_marks_fingerprint: String,
    pub build_fingerprint: String,
}

impl FactorValueManifest {
    pub fn validate(&self) -> Result<(), PersistenceError> {
        if self.format_version != WAREHOUSE_FORMAT_VERSION {
            return Err(integrity("unsupported factor-value manifest format"));
        }
        self.stable_panel_version.validate()?;
        for (name, value) in [
            (
                "value semantics fingerprint",
                &self.value_semantics_fingerprint,
            ),
            ("factor value fingerprint", &self.factor_value_fingerprint),
            (
                "revision chain fingerprint",
                &self.revision_chain_fingerprint,
            ),
            ("quality marks fingerprint", &self.quality_marks_fingerprint),
            ("build fingerprint", &self.build_fingerprint),
        ] {
            validate_sha256_hex(value, name)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PerformanceSnapshot {
    pub format_version: u16,
    pub id: PerformanceSnapshotId,
    pub value_id: FactorValueId,
    pub backtest_artifact_id: WarehouseArtifactId,
    pub backtest_fingerprint: String,
    pub strict_report_artifact_id: WarehouseArtifactId,
    pub strict_report_fingerprint: String,
    pub strict_binding_artifact_id: WarehouseArtifactId,
    pub strict_binding_fingerprint: String,
    pub label_input_version: StablePanelVersion,
    pub test_declaration_fingerprint: String,
    pub build_fingerprint: String,
}

impl PerformanceSnapshot {
    #[allow(
        clippy::too_many_arguments,
        reason = "Canonical 10-field performance snapshot digest contract"
    )]
    pub fn derive(
        value_id: FactorValueId,
        backtest_artifact_id: WarehouseArtifactId,
        backtest_fingerprint: impl Into<String>,
        strict_report_artifact_id: WarehouseArtifactId,
        strict_report_fingerprint: impl Into<String>,
        strict_binding_artifact_id: WarehouseArtifactId,
        strict_binding_fingerprint: impl Into<String>,
        label_input_version: StablePanelVersion,
        test_declaration_fingerprint: impl Into<String>,
        build_fingerprint: impl Into<String>,
    ) -> Result<Self, PersistenceError> {
        let backtest_fingerprint = backtest_fingerprint.into();
        let strict_report_fingerprint = strict_report_fingerprint.into();
        let strict_binding_fingerprint = strict_binding_fingerprint.into();
        let test_declaration_fingerprint = test_declaration_fingerprint.into();
        let build_fingerprint = build_fingerprint.into();
        label_input_version.validate()?;
        for (name, value) in [
            ("backtest fingerprint", &backtest_fingerprint),
            ("strict report fingerprint", &strict_report_fingerprint),
            ("strict binding fingerprint", &strict_binding_fingerprint),
            (
                "test declaration fingerprint",
                &test_declaration_fingerprint,
            ),
            ("build fingerprint", &build_fingerprint),
        ] {
            validate_sha256_hex(value, name)?;
        }
        let label_bytes = serde_json::to_vec(&label_input_version)
            .map_err(|error| integrity(format!("label version encode failed: {error}")))?;
        let mut canonical = Canonical::domain(b"alfars.performance-snapshot\0");
        canonical.string(value_id.as_str())?;
        canonical.string(backtest_artifact_id.as_str())?;
        canonical.string(&backtest_fingerprint)?;
        canonical.string(strict_report_artifact_id.as_str())?;
        canonical.string(&strict_report_fingerprint)?;
        canonical.string(strict_binding_artifact_id.as_str())?;
        canonical.string(&strict_binding_fingerprint)?;
        canonical.bytes(&label_bytes)?;
        canonical.string(&test_declaration_fingerprint)?;
        canonical.string(&build_fingerprint)?;
        Ok(Self {
            format_version: 2,
            id: PerformanceSnapshotId::from_digest(canonical.finish()),
            value_id,
            backtest_artifact_id,
            backtest_fingerprint,
            strict_report_artifact_id,
            strict_report_fingerprint,
            strict_binding_artifact_id,
            strict_binding_fingerprint,
            label_input_version,
            test_declaration_fingerprint,
            build_fingerprint,
        })
    }

    pub fn validate(&self) -> Result<(), PersistenceError> {
        let expected = Self::derive(
            self.value_id.clone(),
            self.backtest_artifact_id.clone(),
            self.backtest_fingerprint.clone(),
            self.strict_report_artifact_id.clone(),
            self.strict_report_fingerprint.clone(),
            self.strict_binding_artifact_id.clone(),
            self.strict_binding_fingerprint.clone(),
            self.label_input_version.clone(),
            self.test_declaration_fingerprint.clone(),
            self.build_fingerprint.clone(),
        )?;
        if self != &expected {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactWriteContext {
    pub attempted_at_micros: u64,
    pub code_git_hash: String,
}

impl ArtifactWriteContext {
    pub fn validate(&self) -> Result<(), PersistenceError> {
        if self.attempted_at_micros == 0 {
            return Err(integrity("artifact attempt time must be positive"));
        }
        validate_nonempty_canonical(&self.code_git_hash, "code git hash")
    }
}

pub trait CanonicalArtifactEncoder {
    fn artifact_kind(&self) -> &str;
    fn semantic_version(&self) -> &str;
    fn source_fingerprint(&self) -> &str;
    fn encode_canonical(&self, sink: &mut dyn Write) -> Result<(), PersistenceError>;
}

/// Borrowed canonical-bytes implementation of [`CanonicalArtifactEncoder`].
///
/// Consolidates slice-backed artifact encoders across `alfars-warehouse` and
/// downstream L3 crates (ADR-018 Stage 2).
#[derive(Debug, Clone, Copy)]
pub struct BytesArtifactEncoder<'a> {
    pub kind: &'a str,
    pub semantic_version: &'a str,
    pub source_fingerprint: &'a str,
    pub bytes: &'a [u8],
}

impl CanonicalArtifactEncoder for BytesArtifactEncoder<'_> {
    fn artifact_kind(&self) -> &str {
        self.kind
    }

    fn semantic_version(&self) -> &str {
        self.semantic_version
    }

    fn source_fingerprint(&self) -> &str {
        self.source_fingerprint
    }

    fn encode_canonical(&self, sink: &mut dyn Write) -> Result<(), PersistenceError> {
        sink.write_all(self.bytes).map_err(|error| {
            PersistenceError::Internal(format!("artifact byte-slice write failed: {error}"))
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarehouseArtifactManifest {
    pub format_version: u16,
    pub id: WarehouseArtifactId,
    pub artifact_kind: String,
    pub semantic_version: String,
    pub storage_format: String,
    pub ordered_chunk_hashes: Vec<String>,
    pub total_uncompressed_bytes: u64,
    pub complete_payload_sha256: String,
    pub source_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarehousePayloadRef {
    pub format_version: u16,
    pub owner_fingerprint: String,
    pub artifact_id: WarehouseArtifactId,
    pub artifact_kind: String,
    pub artifact_semantic_version: String,
    pub payload_len: u64,
    pub payload_sha256: String,
}

impl WarehousePayloadRef {
    pub fn from_manifest(
        manifest: &WarehouseArtifactManifest,
        owner_fingerprint: impl Into<String>,
    ) -> Result<Self, PersistenceError> {
        manifest.validate()?;
        let value = Self {
            format_version: 1,
            owner_fingerprint: owner_fingerprint.into(),
            artifact_id: manifest.id.clone(),
            artifact_kind: manifest.artifact_kind.clone(),
            artifact_semantic_version: manifest.semantic_version.clone(),
            payload_len: manifest.total_uncompressed_bytes,
            payload_sha256: manifest.complete_payload_sha256.clone(),
        };
        value.validate()?;
        Ok(value)
    }

    pub fn validate(&self) -> Result<(), PersistenceError> {
        if self.format_version != 1 {
            return Err(integrity("unsupported warehouse payload-ref format"));
        }
        validate_sha256_hex(&self.owner_fingerprint, "payload-ref owner fingerprint")?;
        validate_nonempty_canonical(&self.artifact_kind, "payload-ref artifact kind")?;
        validate_nonempty_canonical(
            &self.artifact_semantic_version,
            "payload-ref semantic version",
        )?;
        validate_sha256_hex(&self.payload_sha256, "payload-ref payload hash")?;
        if self.payload_len == 0 {
            return Err(integrity("payload-ref payload length must be positive"));
        }
        Ok(())
    }

    pub fn encode_canonical(&self) -> Result<Vec<u8>, PersistenceError> {
        self.validate()?;
        serde_json::to_vec(self)
            .map_err(|error| integrity(format!("payload-ref encode failed: {error}")))
    }

    pub fn decode_canonical(bytes: &[u8]) -> Result<Self, PersistenceError> {
        let value: Self = serde_json::from_slice(bytes)
            .map_err(|error| integrity(format!("payload-ref decode failed: {error}")))?;
        value.validate()?;
        if value.encode_canonical()? != bytes {
            return Err(integrity("payload-ref bytes are not canonical"));
        }
        Ok(value)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WarehouseArtifactChunk {
    pub artifact_id: WarehouseArtifactId,
    pub artifact_kind: String,
    pub storage_format: String,
    pub chunk_index: u32,
    pub chunk_count: u32,
    pub payload: Vec<u8>,
    pub payload_sha256: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WarehouseEntityKind {
    ArtifactChunk,
    ArtifactCommit,
    QueryIndexNode,
    Definition,
    Release,
    CandidateAlias,
    ValueManifest,
    PerformanceSnapshot,
    Family,
    FamilyAlias,
    FamilyPolicy,
    Cohort,
    HypothesisAttempt,
    CohortAttemptLink,
    MultipleTestingSnapshot,
    OutOfSampleLedgerEntry,
    SimilaritySnapshot,
    DecisionEvent,
    DependencyEdge,
}

impl WarehouseEntityKind {
    pub fn tag(self) -> u16 {
        match self {
            Self::ArtifactChunk => 1,
            Self::ArtifactCommit => 2,
            Self::QueryIndexNode => 3,
            Self::Definition => 4,
            Self::Release => 5,
            Self::CandidateAlias => 6,
            Self::ValueManifest => 7,
            Self::PerformanceSnapshot => 8,
            Self::Family => 9,
            Self::FamilyAlias => 10,
            Self::FamilyPolicy => 11,
            Self::Cohort => 12,
            Self::HypothesisAttempt => 13,
            Self::CohortAttemptLink => 14,
            Self::MultipleTestingSnapshot => 15,
            Self::OutOfSampleLedgerEntry => 16,
            Self::SimilaritySnapshot => 17,
            Self::DecisionEvent => 18,
            Self::DependencyEdge => 19,
        }
    }

    pub(crate) fn from_tag(tag: u16) -> Result<Self, PersistenceError> {
        match tag {
            1 => Ok(Self::ArtifactChunk),
            2 => Ok(Self::ArtifactCommit),
            3 => Ok(Self::QueryIndexNode),
            4 => Ok(Self::Definition),
            5 => Ok(Self::Release),
            6 => Ok(Self::CandidateAlias),
            7 => Ok(Self::ValueManifest),
            8 => Ok(Self::PerformanceSnapshot),
            9 => Ok(Self::Family),
            10 => Ok(Self::FamilyAlias),
            11 => Ok(Self::FamilyPolicy),
            12 => Ok(Self::Cohort),
            13 => Ok(Self::HypothesisAttempt),
            14 => Ok(Self::CohortAttemptLink),
            15 => Ok(Self::MultipleTestingSnapshot),
            16 => Ok(Self::OutOfSampleLedgerEntry),
            17 => Ok(Self::SimilaritySnapshot),
            18 => Ok(Self::DecisionEvent),
            19 => Ok(Self::DependencyEdge),
            _ => Err(integrity("unknown warehouse entity-kind tag")),
        }
    }
}

pub(crate) fn w2_payload_dispatch(
    kind: WarehouseEntityKind,
) -> Option<(&'static str, &'static str)> {
    match kind {
        WarehouseEntityKind::Family => Some(("factor-family", "factor-family-1")),
        WarehouseEntityKind::FamilyAlias => Some(("factor-family-alias", "factor-family-alias-1")),
        WarehouseEntityKind::FamilyPolicy => {
            Some(("factor-family-policy", "factor-family-policy-1"))
        }
        WarehouseEntityKind::Cohort => Some(("factor-cohort", "factor-cohort-1")),
        WarehouseEntityKind::HypothesisAttempt => {
            Some(("factor-hypothesis-attempt", "factor-hypothesis-attempt-1"))
        }
        WarehouseEntityKind::CohortAttemptLink => {
            Some(("factor-cohort-attempt-link", "factor-cohort-attempt-link-1"))
        }
        WarehouseEntityKind::MultipleTestingSnapshot => Some((
            "factor-multiple-testing-snapshot",
            "factor-multiple-testing-snapshot-1",
        )),
        WarehouseEntityKind::OutOfSampleLedgerEntry => {
            Some(("factor-oos-ledger-entry", "factor-oos-ledger-entry-1"))
        }
        WarehouseEntityKind::SimilaritySnapshot => {
            Some(("factor-similarity-snapshot", "factor-similarity-snapshot-1"))
        }
        _ => None,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarehouseDependencyEdge {
    pub format_version: u16,
    pub id: WarehouseDependencyEdgeId,
    pub from_id: WarehouseForeignId,
    pub to_id: WarehouseForeignId,
    pub owner_edge_kind: String,
    pub owner_source_fingerprint: String,
}

impl WarehouseDependencyEdge {
    pub fn derive(
        from_id: WarehouseForeignId,
        to_id: WarehouseForeignId,
        owner_edge_kind: impl Into<String>,
        owner_source_fingerprint: impl Into<String>,
    ) -> Result<Self, PersistenceError> {
        let owner_edge_kind = owner_edge_kind.into();
        let owner_source_fingerprint = owner_source_fingerprint.into();
        validate_nonempty_canonical(&owner_edge_kind, "owner edge kind")?;
        validate_nonempty_canonical(&owner_source_fingerprint, "owner source fingerprint")?;
        let mut canonical = Canonical::domain(b"alfars.warehouse-dependency-edge\0");
        canonical.string(from_id.as_str())?;
        canonical.string(to_id.as_str())?;
        canonical.string(&owner_edge_kind)?;
        canonical.string(&owner_source_fingerprint)?;
        Ok(Self {
            format_version: WAREHOUSE_FORMAT_VERSION,
            id: WarehouseDependencyEdgeId::from_digest(canonical.finish()),
            from_id,
            to_id,
            owner_edge_kind,
            owner_source_fingerprint,
        })
    }

    pub fn validate(&self) -> Result<(), PersistenceError> {
        let expected = Self::derive(
            self.from_id.clone(),
            self.to_id.clone(),
            self.owner_edge_kind.clone(),
            self.owner_source_fingerprint.clone(),
        )?;
        if self.format_version != WAREHOUSE_FORMAT_VERSION || *self != expected {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarehouseQueryRoots {
    pub current_releases: WarehouseArtifactId,
    pub decision_history: WarehouseArtifactId,
    pub candidate_aliases: WarehouseArtifactId,
    pub publication_order: WarehouseArtifactId,
    pub entity_lookup: WarehouseArtifactId,
    pub dependency_reverse: WarehouseArtifactId,
    pub reachable_artifacts: WarehouseArtifactId,
    pub deterministic_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FamilyQueryIndexEntry {
    pub key: Vec<u8>,
    pub value: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FamilyQueryIndexCursor {
    pub(crate) inner: FamilyQueryIndexCursorInner,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FamilyQueryIndexCursorInner {
    pub(crate) query_fingerprint: String,
    pub(crate) kind: FamilyQueryIndexKind,
    pub(crate) exclusive_key: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FamilyQueryIndexPage {
    pub entries: Vec<FamilyQueryIndexEntry>,
    pub next: Option<FamilyQueryIndexCursor>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FamilyQueryIndexKind {
    CurrentReleases,
    DecisionHistory,
    CandidateAliases,
    PublicationOrder,
    EntityLookup,
    DependencyReverse,
    ReachableArtifacts,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum FamilyQueryIndexValue {
    CurrentRelease {
        decision_event_id: String,
        decision_payload_sha256: String,
        alias_count: u64,
        display_candidate_id: String,
        sorted_tags: Vec<String>,
        alias_projection_fingerprint: String,
    },
    ImmutableRow {
        entity_kind: WarehouseEntityKind,
        entity_id: String,
        payload_sha256: String,
    },
}

impl FamilyQueryIndexValue {
    pub fn encode(&self) -> Result<Vec<u8>, PersistenceError> {
        self.validate()?;
        serde_json::to_vec(self)
            .map_err(|error| integrity(format!("query-index value encode failed: {error}")))
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, PersistenceError> {
        let value: Self = serde_json::from_slice(bytes)
            .map_err(|error| integrity(format!("query-index value decode failed: {error}")))?;
        value.validate()?;
        if value.encode()?.as_slice() != bytes {
            return Err(integrity("query-index value is not canonically encoded"));
        }
        Ok(value)
    }

    fn validate(&self) -> Result<(), PersistenceError> {
        match self {
            Self::CurrentRelease {
                decision_event_id,
                decision_payload_sha256,
                display_candidate_id,
                sorted_tags,
                alias_projection_fingerprint,
                ..
            } => {
                for (name, value) in [
                    ("decision event id", decision_event_id),
                    ("decision payload hash", decision_payload_sha256),
                    ("display candidate id", display_candidate_id),
                    ("alias projection fingerprint", alias_projection_fingerprint),
                ] {
                    validate_sha256_hex(value, name)?;
                }
                if sorted_tags
                    .iter()
                    .any(|tag| validate_nonempty_canonical(tag, "release tag").is_err())
                    || sorted_tags.windows(2).any(|pair| pair[0] >= pair[1])
                {
                    return Err(integrity(
                        "current-release tags must be canonical, sorted, and unique",
                    ));
                }
            }
            Self::ImmutableRow {
                entity_id,
                payload_sha256,
                ..
            } => {
                validate_sha256_hex(entity_id, "query-index entity id")?;
                validate_sha256_hex(payload_sha256, "query-index payload hash")?;
            }
        }
        Ok(())
    }
}

impl FamilyQueryIndexKind {
    pub(crate) fn tag(self) -> u16 {
        match self {
            Self::CurrentReleases => 1,
            Self::DecisionHistory => 2,
            Self::CandidateAliases => 3,
            Self::PublicationOrder => 4,
            Self::EntityLookup => 5,
            Self::DependencyReverse => 6,
            Self::ReachableArtifacts => 7,
        }
    }

    pub(crate) fn from_tag(tag: u16) -> Result<Self, PersistenceError> {
        match tag {
            1 => Ok(Self::CurrentReleases),
            2 => Ok(Self::DecisionHistory),
            3 => Ok(Self::CandidateAliases),
            4 => Ok(Self::PublicationOrder),
            5 => Ok(Self::EntityLookup),
            6 => Ok(Self::DependencyReverse),
            7 => Ok(Self::ReachableArtifacts),
            _ => Err(integrity("query-index kind tag is unknown")),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FamilyQueryIndexNode {
    pub format_version: u16,
    pub kind: FamilyQueryIndexKind,
    pub level: u16,
    pub ordered_keys: Vec<Vec<u8>>,
    pub ordered_values: Vec<Vec<u8>>,
    pub ordered_children: Vec<WarehouseArtifactId>,
    pub subtree_entry_count: u64,
    pub deterministic_fingerprint: String,
}

impl FamilyQueryIndexNode {
    pub fn empty(kind: FamilyQueryIndexKind) -> Self {
        let mut canonical = Canonical::domain(b"alfars.family-query-index-node\0");
        canonical.u16(kind.tag());
        canonical.u16(0);
        canonical.u64(0);
        canonical.u64(0);
        canonical.u64(0);
        canonical.u64(0);
        Self {
            format_version: WAREHOUSE_FORMAT_VERSION,
            kind,
            level: 0,
            ordered_keys: Vec::new(),
            ordered_values: Vec::new(),
            ordered_children: Vec::new(),
            subtree_entry_count: 0,
            deterministic_fingerprint: hex_digest(canonical.finish()),
        }
    }

    pub fn validate(&self) -> Result<(), PersistenceError> {
        if self.format_version != WAREHOUSE_FORMAT_VERSION
            || self.ordered_keys.len() > QUERY_INDEX_FANOUT
            || self.ordered_keys.windows(2).any(|pair| pair[0] >= pair[1])
            || self
                .ordered_keys
                .iter()
                .any(|key| validate_query_index_key(self.kind, key).is_err())
        {
            return Err(integrity(
                "query-index node has invalid version/order/fanout",
            ));
        }
        if self.level == 0 {
            if self.ordered_values.len() != self.ordered_keys.len()
                || !self.ordered_children.is_empty()
                || self.subtree_entry_count != self.ordered_keys.len() as u64
                || self
                    .ordered_values
                    .iter()
                    .any(|value| validate_query_index_value(self.kind, value).is_err())
            {
                return Err(integrity("query-index leaf shape is invalid"));
            }
        } else if !self.ordered_values.is_empty()
            || self.ordered_children.len() != self.ordered_keys.len() + 1
            || self.ordered_children.len() > QUERY_INDEX_FANOUT
            || self.subtree_entry_count == 0
        {
            return Err(integrity("query-index branch shape is invalid"));
        }
        let mut canonical = Canonical::domain(b"alfars.family-query-index-node\0");
        canonical.u16(self.kind.tag());
        canonical.u16(self.level);
        canonical.len(self.ordered_keys.len())?;
        for key in &self.ordered_keys {
            canonical.bytes(key)?;
        }
        canonical.len(self.ordered_values.len())?;
        for value in &self.ordered_values {
            canonical.bytes(value)?;
        }
        canonical.len(self.ordered_children.len())?;
        for child in &self.ordered_children {
            canonical.string(child.as_str())?;
        }
        canonical.u64(self.subtree_entry_count);
        if self.deterministic_fingerprint != hex_digest(canonical.finish()) {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }

    pub(crate) fn leaf(
        kind: FamilyQueryIndexKind,
        ordered_keys: Vec<Vec<u8>>,
        ordered_values: Vec<Vec<u8>>,
    ) -> Result<Self, PersistenceError> {
        let subtree_entry_count = u64::try_from(ordered_keys.len()).map_err(|_| {
            PersistenceError::LimitExceeded("query-index leaf count overflow".into())
        })?;
        Self::assemble(
            kind,
            0,
            ordered_keys,
            ordered_values,
            Vec::new(),
            subtree_entry_count,
        )
    }

    pub(crate) fn branch(
        kind: FamilyQueryIndexKind,
        level: u16,
        ordered_keys: Vec<Vec<u8>>,
        ordered_children: Vec<WarehouseArtifactId>,
        subtree_entry_count: u64,
    ) -> Result<Self, PersistenceError> {
        if level == 0 {
            return Err(integrity("query-index branch level must be positive"));
        }
        Self::assemble(
            kind,
            level,
            ordered_keys,
            Vec::new(),
            ordered_children,
            subtree_entry_count,
        )
    }

    pub(crate) fn assemble(
        kind: FamilyQueryIndexKind,
        level: u16,
        ordered_keys: Vec<Vec<u8>>,
        ordered_values: Vec<Vec<u8>>,
        ordered_children: Vec<WarehouseArtifactId>,
        subtree_entry_count: u64,
    ) -> Result<Self, PersistenceError> {
        let mut canonical = Canonical::domain(b"alfars.family-query-index-node\0");
        canonical.u16(kind.tag());
        canonical.u16(level);
        canonical.len(ordered_keys.len())?;
        for key in &ordered_keys {
            canonical.bytes(key)?;
        }
        canonical.len(ordered_values.len())?;
        for value in &ordered_values {
            canonical.bytes(value)?;
        }
        canonical.len(ordered_children.len())?;
        for child in &ordered_children {
            canonical.string(child.as_str())?;
        }
        canonical.u64(subtree_entry_count);
        let node = Self {
            format_version: WAREHOUSE_FORMAT_VERSION,
            kind,
            level,
            ordered_keys,
            ordered_values,
            ordered_children,
            subtree_entry_count,
            deterministic_fingerprint: hex_digest(canonical.finish()),
        };
        node.validate()?;
        Ok(node)
    }
}

pub(crate) struct FamilyQueryIndexNodeEncoder {
    kind: String,
    source_fingerprint: String,
    bytes: Vec<u8>,
}

impl FamilyQueryIndexNodeEncoder {
    pub(crate) fn new(node: &FamilyQueryIndexNode) -> Result<Self, PersistenceError> {
        node.validate()?;
        let bytes = serde_json::to_vec(node)
            .map_err(|error| integrity(format!("query-index node encode failed: {error}")))?;
        Ok(Self {
            kind: format!("family-query-index-node-{}", node.kind.tag()),
            source_fingerprint: node.deterministic_fingerprint.clone(),
            bytes,
        })
    }
}

impl CanonicalArtifactEncoder for FamilyQueryIndexNodeEncoder {
    fn artifact_kind(&self) -> &str {
        &self.kind
    }

    fn semantic_version(&self) -> &str {
        "family-query-index-node-v1"
    }

    fn source_fingerprint(&self) -> &str {
        &self.source_fingerprint
    }

    fn encode_canonical(&self, sink: &mut dyn Write) -> Result<(), PersistenceError> {
        sink.write_all(&self.bytes)
            .map_err(|error| integrity(format!("query-index node write failed: {error}")))
    }
}

pub(crate) struct StoredQueryIndexNode {
    pub(crate) id: WarehouseArtifactId,
    pub(crate) node: FamilyQueryIndexNode,
    pub(crate) first_key: Vec<u8>,
}

pub(crate) enum QueryIndexInsertResult {
    Single(StoredQueryIndexNode),
    Split {
        left: StoredQueryIndexNode,
        right: StoredQueryIndexNode,
    },
}

impl WarehouseQueryRoots {
    pub fn derive(
        current_releases: WarehouseArtifactId,
        decision_history: WarehouseArtifactId,
        candidate_aliases: WarehouseArtifactId,
        publication_order: WarehouseArtifactId,
        entity_lookup: WarehouseArtifactId,
        dependency_reverse: WarehouseArtifactId,
        reachable_artifacts: WarehouseArtifactId,
    ) -> Result<Self, PersistenceError> {
        let mut canonical = Canonical::domain(b"alfars.warehouse-query-roots\0");
        canonical.string(current_releases.as_str())?;
        canonical.string(decision_history.as_str())?;
        canonical.string(candidate_aliases.as_str())?;
        canonical.string(publication_order.as_str())?;
        canonical.string(entity_lookup.as_str())?;
        canonical.string(dependency_reverse.as_str())?;
        canonical.string(reachable_artifacts.as_str())?;
        Ok(Self {
            current_releases,
            decision_history,
            candidate_aliases,
            publication_order,
            entity_lookup,
            dependency_reverse,
            reachable_artifacts,
            deterministic_fingerprint: hex_digest(canonical.finish()),
        })
    }

    pub fn validate(&self) -> Result<(), PersistenceError> {
        let expected = Self::derive(
            self.current_releases.clone(),
            self.decision_history.clone(),
            self.candidate_aliases.clone(),
            self.publication_order.clone(),
            self.entity_lookup.clone(),
            self.dependency_reverse.clone(),
            self.reachable_artifacts.clone(),
        )?;
        if self != &expected {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarehouseRow {
    pub namespace: String,
    pub entity_kind: WarehouseEntityKind,
    pub entity_id: String,
    pub subject_id: String,
    pub family_id: Option<String>,
    pub cohort_id: Option<String>,
    pub event_sequence: u64,
    pub format_version: u16,
    pub semantic_version: String,
    pub payload: Vec<u8>,
    pub payload_sha256: String,
    pub source_fingerprint: String,
    pub publication_id: String,
    pub ordinal: u32,
    pub expected_row_count: u32,
    pub batch_digest: String,
    pub submitted_at_micros: u64,
    pub code_git_hash: String,
}

impl WarehouseRow {
    #[allow(
        clippy::too_many_arguments,
        reason = "Canonical warehouse row metadata fields"
    )]
    pub fn draft(
        namespace: impl Into<String>,
        entity_kind: WarehouseEntityKind,
        entity_id: impl Into<String>,
        subject_id: impl Into<String>,
        family_id: Option<String>,
        cohort_id: Option<String>,
        event_sequence: u64,
        semantic_version: impl Into<String>,
        payload: Vec<u8>,
        source_fingerprint: impl Into<String>,
        context: &ArtifactWriteContext,
    ) -> Result<Self, PersistenceError> {
        context.validate()?;
        let payload_sha256 = hex_digest(sha256_digest(&payload));
        let row = Self {
            namespace: namespace.into(),
            entity_kind,
            entity_id: entity_id.into(),
            subject_id: subject_id.into(),
            family_id,
            cohort_id,
            event_sequence,
            format_version: WAREHOUSE_FORMAT_VERSION,
            semantic_version: semantic_version.into(),
            payload,
            payload_sha256,
            source_fingerprint: source_fingerprint.into(),
            publication_id: String::new(),
            ordinal: 0,
            expected_row_count: 0,
            batch_digest: String::new(),
            submitted_at_micros: context.attempted_at_micros,
            code_git_hash: context.code_git_hash.clone(),
        };
        row.validate_semantic_draft()?;
        Ok(row)
    }

    fn validate_semantic_draft(&self) -> Result<(), PersistenceError> {
        validate_nonempty_canonical(&self.namespace, "row namespace")?;
        validate_sha256_hex(&self.entity_id, "row entity id")?;
        validate_sha256_hex(&self.subject_id, "row subject id")?;
        if let Some(family_id) = &self.family_id {
            validate_sha256_hex(family_id, "row family id")?;
        }
        if let Some(cohort_id) = &self.cohort_id {
            validate_sha256_hex(cohort_id, "row cohort id")?;
        }
        validate_nonempty_canonical(&self.semantic_version, "row semantic version")?;
        validate_nonempty_canonical(&self.source_fingerprint, "row source fingerprint")?;
        if self.payload.is_empty() && self.entity_kind != WarehouseEntityKind::ArtifactChunk {
            return Err(integrity("warehouse metadata row payload is empty"));
        }
        let expected_payload_hash = hex_digest(sha256_digest(&self.payload));
        if self.payload_sha256 != expected_payload_hash {
            return Err(PersistenceError::FingerprintMismatch);
        }
        if (self.entity_kind == WarehouseEntityKind::DecisionEvent) != (self.event_sequence > 0) {
            return Err(integrity(
                "only decision rows carry a positive event sequence",
            ));
        }
        if self.format_version != WAREHOUSE_FORMAT_VERSION {
            return Err(integrity("unsupported warehouse row format"));
        }
        Ok(())
    }

    pub fn validate_published(&self) -> Result<(), PersistenceError> {
        self.validate_semantic_draft()?;
        validate_sha256_hex(&self.publication_id, "row publication id")?;
        validate_sha256_hex(&self.batch_digest, "row batch digest")?;
        if self.expected_row_count == 0 || self.ordinal >= self.expected_row_count {
            return Err(integrity("published row ordinal/count is invalid"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WarehouseBatchTrigger {
    Cohort,
    PolicyRevision,
    AliasOnly,
}

impl WarehouseBatchTrigger {
    pub(crate) fn tag(self) -> u16 {
        match self {
            Self::Cohort => 1,
            Self::PolicyRevision => 2,
            Self::AliasOnly => 3,
        }
    }

    pub(crate) fn from_tag(tag: u16) -> Result<Self, PersistenceError> {
        match tag {
            1 => Ok(Self::Cohort),
            2 => Ok(Self::PolicyRevision),
            3 => Ok(Self::AliasOnly),
            _ => Err(integrity("unknown warehouse batch-trigger tag")),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarehouseBatchDraft {
    pub format_version: u16,
    pub trigger: WarehouseBatchTrigger,
    pub family_id: WarehouseForeignId,
    pub expected_prior_namespace_head: Option<WarehouseBatchId>,
    pub expected_prior_namespace_head_fingerprint: String,
    pub rows: Vec<WarehouseRow>,
}

impl WarehouseBatchDraft {
    #[allow(
        clippy::too_many_arguments,
        reason = "Canonical batch draft assembly inputs and bounds"
    )]
    pub fn assemble(
        namespace: &str,
        trigger: WarehouseBatchTrigger,
        family_id: WarehouseForeignId,
        expected_prior_namespace_head: Option<WarehouseBatchId>,
        expected_prior_namespace_head_fingerprint: impl Into<String>,
        mut rows: Vec<WarehouseRow>,
        max_metadata_rows: usize,
        max_metadata_bytes: usize,
    ) -> Result<Self, PersistenceError> {
        validate_nonempty_canonical(namespace, "batch namespace")?;
        let prior_fingerprint = expected_prior_namespace_head_fingerprint.into();
        validate_sha256_hex(&prior_fingerprint, "prior namespace head fingerprint")?;
        if rows.is_empty() {
            return Err(integrity("warehouse batch requires semantic rows"));
        }
        rows.sort_by(|left, right| {
            (
                left.entity_kind.tag(),
                left.entity_id.as_bytes(),
                left.event_sequence,
                left.payload_sha256.as_bytes(),
            )
                .cmp(&(
                    right.entity_kind.tag(),
                    right.entity_id.as_bytes(),
                    right.event_sequence,
                    right.payload_sha256.as_bytes(),
                ))
        });
        for pair in rows.windows(2) {
            if pair[0].entity_kind == pair[1].entity_kind
                && pair[0].entity_id == pair[1].entity_id
                && pair[0].event_sequence == pair[1].event_sequence
            {
                return Err(PersistenceError::Collision(
                    "duplicate warehouse semantic row identity".to_string(),
                ));
            }
        }
        if rows.iter().any(|row| row.namespace != namespace) {
            return Err(integrity("batch contains a foreign namespace row"));
        }
        if rows.len() > max_metadata_rows || rows.len() > u32::MAX as usize {
            return Err(PersistenceError::LimitExceeded(
                "batch exceeds max_batch_metadata_rows".to_string(),
            ));
        }
        let encoded_bytes = rows.iter().try_fold(0usize, |total, row| {
            row.validate_semantic_draft()?;
            let bytes = serde_json::to_vec(row)
                .map_err(|error| integrity(format!("row encode failed: {error}")))?;
            total
                .checked_add(bytes.len())
                .ok_or_else(|| PersistenceError::LimitExceeded("batch bytes overflow".into()))
        })?;
        if encoded_bytes > max_metadata_bytes {
            return Err(PersistenceError::LimitExceeded(
                "batch exceeds max_batch_metadata_bytes".to_string(),
            ));
        }
        let draft = Self {
            format_version: WAREHOUSE_FORMAT_VERSION,
            trigger,
            family_id,
            expected_prior_namespace_head,
            expected_prior_namespace_head_fingerprint: prior_fingerprint,
            rows,
        };
        draft.validate()?;
        Ok(draft)
    }

    pub fn validate(&self) -> Result<(), PersistenceError> {
        if self.format_version != WAREHOUSE_FORMAT_VERSION || self.rows.is_empty() {
            return Err(integrity("unsupported or empty warehouse batch draft"));
        }
        validate_sha256_hex(
            &self.expected_prior_namespace_head_fingerprint,
            "prior namespace head fingerprint",
        )?;
        let namespace = self.rows[0].namespace.as_str();
        let submitted_at_micros = self.rows[0].submitted_at_micros;
        let code_git_hash = self.rows[0].code_git_hash.as_str();
        let cohort_id = self.rows[0].cohort_id.as_deref();
        let mut prior_key: Option<(u16, &[u8], u64, &[u8])> = None;
        for row in &self.rows {
            row.validate_semantic_draft()?;
            if row.namespace != namespace
                || row.family_id.as_deref() != Some(self.family_id.as_str())
                || row.submitted_at_micros != submitted_at_micros
                || row.code_git_hash != code_git_hash
                || !row.publication_id.is_empty()
                || row.ordinal != 0
                || row.expected_row_count != 0
                || !row.batch_digest.is_empty()
            {
                return Err(integrity("draft row does not join its semantic batch"));
            }
            let key = (
                row.entity_kind.tag(),
                row.entity_id.as_bytes(),
                row.event_sequence,
                row.payload_sha256.as_bytes(),
            );
            if prior_key.is_some_and(|prior| prior >= key) {
                return Err(integrity("batch semantic rows are not strictly canonical"));
            }
            prior_key = Some(key);
        }
        match self.trigger {
            WarehouseBatchTrigger::Cohort => {
                if cohort_id.is_none()
                    || self
                        .rows
                        .iter()
                        .any(|row| row.cohort_id.as_deref() != cohort_id)
                {
                    return Err(integrity(
                        "cohort batch rows require one exact nonempty cohort id",
                    ));
                }
            }
            WarehouseBatchTrigger::PolicyRevision | WarehouseBatchTrigger::AliasOnly => {
                if self.rows.iter().any(|row| row.cohort_id.is_some()) {
                    return Err(integrity(
                        "policy/alias-only batch rows cannot carry a cohort id",
                    ));
                }
            }
        }
        Ok(())
    }

    pub(crate) fn semantic_commitment(&self) -> Result<String, PersistenceError> {
        self.validate()?;
        let namespace = &self.rows[0].namespace;
        let mut digest = Canonical::domain(b"alfars.warehouse-semantic-batch\0");
        digest.string(namespace)?;
        digest.u16(self.trigger.tag());
        digest.string(self.family_id.as_str())?;
        digest.option_string(
            self.expected_prior_namespace_head
                .as_ref()
                .map(WarehouseBatchId::as_str),
        )?;
        digest.string(&self.expected_prior_namespace_head_fingerprint)?;
        digest.len(self.rows.len())?;
        for row in &self.rows {
            digest.u16(row.entity_kind.tag());
            digest.string(&row.entity_id)?;
            digest.u64(row.event_sequence);
            digest.string(&row.payload_sha256)?;
        }
        Ok(hex_digest(digest.finish()))
    }

    pub(crate) fn publish(self) -> Result<WarehouseBatch, PersistenceError> {
        self.validate()?;
        let namespace = self.rows[0].namespace.clone();
        let semantic_batch_digest = self.semantic_commitment()?;
        let mut identity = Canonical::domain(b"alfars.warehouse-batch\0");
        identity.string(&namespace)?;
        identity.string(&semantic_batch_digest)?;
        let id = WarehouseBatchId::from_digest(identity.finish());
        let expected_row_count = u32::try_from(self.rows.len())
            .map_err(|_| PersistenceError::LimitExceeded("batch row count overflow".into()))?;
        let mut rows = self.rows;
        for (ordinal, row) in rows.iter_mut().enumerate() {
            row.publication_id = id.as_str().to_string();
            row.ordinal = u32::try_from(ordinal)
                .map_err(|_| PersistenceError::LimitExceeded("batch ordinal overflow".into()))?;
            row.expected_row_count = expected_row_count;
            row.batch_digest.clone_from(&semantic_batch_digest);
            row.validate_published()?;
        }
        let batch = WarehouseBatch {
            format_version: WAREHOUSE_FORMAT_VERSION,
            id,
            trigger: self.trigger,
            family_id: self.family_id,
            expected_prior_namespace_head: self.expected_prior_namespace_head,
            expected_prior_namespace_head_fingerprint: self
                .expected_prior_namespace_head_fingerprint,
            semantic_batch_digest,
            rows,
        };
        batch.validate()?;
        Ok(batch)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarehouseBatch {
    pub format_version: u16,
    pub id: WarehouseBatchId,
    pub trigger: WarehouseBatchTrigger,
    pub family_id: WarehouseForeignId,
    pub expected_prior_namespace_head: Option<WarehouseBatchId>,
    pub expected_prior_namespace_head_fingerprint: String,
    pub semantic_batch_digest: String,
    pub rows: Vec<WarehouseRow>,
}

impl WarehouseBatch {
    pub fn digest(&self) -> &str {
        &self.semantic_batch_digest
    }

    pub fn validate(&self) -> Result<(), PersistenceError> {
        if self.format_version != WAREHOUSE_FORMAT_VERSION || self.rows.is_empty() {
            return Err(integrity("unsupported or empty warehouse batch"));
        }
        validate_sha256_hex(&self.semantic_batch_digest, "semantic batch digest")?;
        validate_sha256_hex(
            &self.expected_prior_namespace_head_fingerprint,
            "prior namespace head fingerprint",
        )?;
        let namespace = self.rows[0].namespace.as_str();
        let expected_count = u32::try_from(self.rows.len())
            .map_err(|_| PersistenceError::LimitExceeded("batch row count overflow".into()))?;
        let mut prior_key: Option<(u16, &[u8], u64, &[u8])> = None;
        for (ordinal, row) in self.rows.iter().enumerate() {
            row.validate_published()?;
            if row.namespace != namespace
                || row.publication_id != self.id.as_str()
                || row.expected_row_count != expected_count
                || row.batch_digest != self.semantic_batch_digest
                || row.family_id.as_deref() != Some(self.family_id.as_str())
                || u32::try_from(ordinal).ok() != Some(row.ordinal)
            {
                return Err(integrity("published row does not join its semantic batch"));
            }
            let key = (
                row.entity_kind.tag(),
                row.entity_id.as_bytes(),
                row.event_sequence,
                row.payload_sha256.as_bytes(),
            );
            if prior_key.is_some_and(|prior| prior >= key) {
                return Err(integrity("batch semantic rows are not strictly canonical"));
            }
            prior_key = Some(key);
        }
        let mut digest = Canonical::domain(b"alfars.warehouse-semantic-batch\0");
        digest.string(namespace)?;
        digest.u16(self.trigger.tag());
        digest.string(self.family_id.as_str())?;
        digest.option_string(
            self.expected_prior_namespace_head
                .as_ref()
                .map(WarehouseBatchId::as_str),
        )?;
        digest.string(&self.expected_prior_namespace_head_fingerprint)?;
        digest.len(self.rows.len())?;
        for row in &self.rows {
            digest.u16(row.entity_kind.tag());
            digest.string(&row.entity_id)?;
            digest.u64(row.event_sequence);
            digest.string(&row.payload_sha256)?;
        }
        if self.semantic_batch_digest != hex_digest(digest.finish()) {
            return Err(PersistenceError::FingerprintMismatch);
        }
        let mut identity = Canonical::domain(b"alfars.warehouse-batch\0");
        identity.string(namespace)?;
        identity.string(&self.semantic_batch_digest)?;
        if self.id != WarehouseBatchId::from_digest(identity.finish()) {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarehouseBatchCommit {
    pub format_version: u16,
    pub batch_id: WarehouseBatchId,
    pub expected_semantic_row_count: u32,
    pub expected_prior_namespace_head: Option<WarehouseBatchId>,
    pub expected_prior_namespace_head_fingerprint: String,
    pub query_roots: WarehouseQueryRoots,
    pub semantic_batch_digest: String,
}

impl WarehouseBatchCommit {
    pub fn from_batch(
        batch: &WarehouseBatch,
        query_roots: WarehouseQueryRoots,
    ) -> Result<Self, PersistenceError> {
        query_roots.validate()?;
        let semantic = u32::try_from(batch.rows.len())
            .map_err(|_| PersistenceError::LimitExceeded("batch row count overflow".into()))?;
        Ok(Self {
            format_version: WAREHOUSE_FORMAT_VERSION,
            batch_id: batch.id.clone(),
            expected_semantic_row_count: semantic,
            expected_prior_namespace_head: batch.expected_prior_namespace_head.clone(),
            expected_prior_namespace_head_fingerprint: batch
                .expected_prior_namespace_head_fingerprint
                .clone(),
            query_roots,
            semantic_batch_digest: batch.digest().to_string(),
        })
    }

    pub fn validate_for(&self, batch: &WarehouseBatch) -> Result<(), PersistenceError> {
        batch.validate()?;
        let expected = Self::from_batch(batch, self.query_roots.clone())?;
        if self != &expected {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamespaceHeadRecord {
    pub format_version: u16,
    pub key: NamespaceHeadKey,
    pub namespace: String,
    pub family_id: WarehouseForeignId,
    pub batch_id: Option<WarehouseBatchId>,
    pub sequence: u64,
    pub query_roots: WarehouseQueryRoots,
    pub deterministic_fingerprint: String,
}

impl NamespaceHeadRecord {
    pub fn bootstrap(
        namespace: impl Into<String>,
        family_id: WarehouseForeignId,
        empty_roots: WarehouseQueryRoots,
    ) -> Result<Self, PersistenceError> {
        let namespace = namespace.into();
        empty_roots.validate()?;
        let key = NamespaceHeadKey::derive(&namespace).map_err(warehouse_id_error)?;
        Self::assemble(key, namespace, family_id, None, 0, empty_roots)
    }

    pub fn successor(
        &self,
        batch: &WarehouseBatch,
        query_roots: WarehouseQueryRoots,
    ) -> Result<Self, PersistenceError> {
        self.validate()?;
        if batch.family_id != self.family_id
            || batch.expected_prior_namespace_head != self.batch_id
            || batch.expected_prior_namespace_head_fingerprint != self.deterministic_fingerprint
        {
            return Err(PersistenceError::ConcurrentNamespaceUpdate);
        }
        let sequence = self
            .sequence
            .checked_add(1)
            .ok_or_else(|| PersistenceError::LimitExceeded("head sequence overflow".into()))?;
        Self::assemble(
            self.key.clone(),
            self.namespace.clone(),
            self.family_id.clone(),
            Some(batch.id.clone()),
            sequence,
            query_roots,
        )
    }

    pub(crate) fn assemble(
        key: NamespaceHeadKey,
        namespace: String,
        family_id: WarehouseForeignId,
        batch_id: Option<WarehouseBatchId>,
        sequence: u64,
        query_roots: WarehouseQueryRoots,
    ) -> Result<Self, PersistenceError> {
        if (sequence == 0) != batch_id.is_none() {
            return Err(integrity("bootstrap/head batch identity mismatch"));
        }
        let mut canonical = Canonical::domain(b"alfars.namespace-head-record\0");
        canonical.string(key.as_str())?;
        canonical.string(&namespace)?;
        canonical.string(family_id.as_str())?;
        canonical.option_string(batch_id.as_ref().map(|id| id.as_str()))?;
        canonical.u64(sequence);
        canonical.string(&query_roots.deterministic_fingerprint)?;
        Ok(Self {
            format_version: WAREHOUSE_FORMAT_VERSION,
            key,
            namespace,
            family_id,
            batch_id,
            sequence,
            query_roots,
            deterministic_fingerprint: hex_digest(canonical.finish()),
        })
    }

    pub fn validate(&self) -> Result<(), PersistenceError> {
        if self.format_version != WAREHOUSE_FORMAT_VERSION
            || self.key != NamespaceHeadKey::derive(&self.namespace).map_err(warehouse_id_error)?
        {
            return Err(PersistenceError::FingerprintMismatch);
        }
        self.query_roots.validate()?;
        let expected = Self::assemble(
            self.key.clone(),
            self.namespace.clone(),
            self.family_id.clone(),
            self.batch_id.clone(),
            self.sequence,
            self.query_roots.clone(),
        )?;
        if self != &expected {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }
}

impl WarehouseArtifactManifest {
    pub fn plan(
        encoder: &dyn CanonicalArtifactEncoder,
        max_artifact_bytes: u64,
    ) -> Result<Self, PersistenceError> {
        refuse_ungranted_execution_artifact(encoder.artifact_kind())?;
        if max_artifact_bytes < ARTIFACT_CHUNK_BYTES as u64 {
            return Err(PersistenceError::InvalidWarehouseConfig(
                "max_artifact_bytes must fit one canonical 8 MiB chunk".to_string(),
            ));
        }
        for (name, value) in [
            ("artifact kind", encoder.artifact_kind()),
            ("semantic version", encoder.semantic_version()),
            ("source fingerprint", encoder.source_fingerprint()),
        ] {
            validate_nonempty_canonical(value, name)?;
        }

        let mut sink = ArtifactPlanningSink::new(max_artifact_bytes);
        encoder.encode_canonical(&mut sink)?;
        let plan = sink.finish()?;
        let mut canonical = Canonical::domain(b"alfars.warehouse-artifact\0");
        canonical.string(encoder.artifact_kind())?;
        canonical.string(encoder.semantic_version())?;
        canonical.string(encoder.source_fingerprint())?;
        canonical.u64(plan.total_bytes);
        canonical.string(&plan.complete_hash)?;
        let id = WarehouseArtifactId::from_digest(canonical.finish());
        Ok(Self {
            format_version: WAREHOUSE_FORMAT_VERSION,
            id,
            artifact_kind: encoder.artifact_kind().to_string(),
            semantic_version: encoder.semantic_version().to_string(),
            storage_format: ARTIFACT_STORAGE_FORMAT.to_string(),
            ordered_chunk_hashes: plan.chunk_hashes,
            total_uncompressed_bytes: plan.total_bytes,
            complete_payload_sha256: plan.complete_hash,
            source_fingerprint: encoder.source_fingerprint().to_string(),
        })
    }

    pub fn validate(&self) -> Result<(), PersistenceError> {
        refuse_ungranted_execution_artifact(&self.artifact_kind)?;
        if self.format_version != WAREHOUSE_FORMAT_VERSION {
            return Err(integrity("unsupported artifact manifest format"));
        }
        if self.storage_format != ARTIFACT_STORAGE_FORMAT {
            return Err(integrity("noncanonical artifact storage format"));
        }
        if self.ordered_chunk_hashes.is_empty()
            || self
                .ordered_chunk_hashes
                .iter()
                .any(|hash| validate_sha256_hex(hash, "chunk hash").is_err())
        {
            return Err(integrity("invalid ordered artifact chunk hashes"));
        }
        validate_sha256_hex(&self.complete_payload_sha256, "complete payload hash")?;
        let expected_chunks = if self.total_uncompressed_bytes == 0 {
            1
        } else {
            self.total_uncompressed_bytes
                .div_ceil(ARTIFACT_CHUNK_BYTES as u64)
        };
        if u64::try_from(self.ordered_chunk_hashes.len()).ok() != Some(expected_chunks) {
            return Err(integrity("artifact chunk count does not match byte length"));
        }
        let mut canonical = Canonical::domain(b"alfars.warehouse-artifact\0");
        canonical.string(&self.artifact_kind)?;
        canonical.string(&self.semantic_version)?;
        canonical.string(&self.source_fingerprint)?;
        canonical.u64(self.total_uncompressed_bytes);
        canonical.string(&self.complete_payload_sha256)?;
        let expected = WarehouseArtifactId::from_digest(canonical.finish());
        if self.id != expected {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }

    /// Re-run the semantic owner encoder and require byte-identical length,
    /// complete hash, and canonical chunk hashes before publication.
    pub fn verify_second_pass(
        &self,
        encoder: &dyn CanonicalArtifactEncoder,
        max_artifact_bytes: u64,
    ) -> Result<(), PersistenceError> {
        self.validate()?;
        let reproduced = Self::plan(encoder, max_artifact_bytes)?;
        if self != &reproduced {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }

    pub fn emit_second_pass(
        &self,
        encoder: &dyn CanonicalArtifactEncoder,
        consumer: &mut dyn FnMut(WarehouseArtifactChunk) -> Result<(), PersistenceError>,
    ) -> Result<(), PersistenceError> {
        self.validate()?;
        if encoder.artifact_kind() != self.artifact_kind
            || encoder.semantic_version() != self.semantic_version
            || encoder.source_fingerprint() != self.source_fingerprint
        {
            return Err(PersistenceError::FingerprintMismatch);
        }
        let chunk_count = u32::try_from(self.ordered_chunk_hashes.len())
            .map_err(|_| PersistenceError::LimitExceeded("artifact chunk count overflow".into()))?;
        let mut sink = ArtifactEmissionSink {
            manifest: self,
            consumer,
            complete: Sha256Sink::new(),
            total_bytes: 0,
            chunk_payload: Vec::with_capacity(ARTIFACT_CHUNK_BYTES),
            chunk_index: 0,
            chunk_count,
            failure: None,
        };
        let encode_result = encoder.encode_canonical(&mut sink);
        if let Some(error) = sink.failure.take() {
            return Err(error);
        }
        encode_result?;
        sink.finish()
    }
}

// CR-075 local Parquet/DataFusion transport. Stable warehouse identities above
// remain backend-independent; only reachability and physical publication live
// in this section.

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorWarehouseConfig {
    pub format_version: u16,
    pub research_namespace: String,
    pub root: PathBuf,
    pub max_artifact_bytes: u64,
    pub max_inline_metadata_bytes: usize,
    pub max_batch_metadata_bytes: usize,
    pub max_batch_metadata_rows: usize,
    pub max_batch_candidates: usize,
    pub max_query_rows: usize,
    pub orphan_grace_micros: u64,
}

impl FactorWarehouseConfig {
    pub fn validate(&self) -> Result<(), PersistenceError> {
        if self.format_version != WAREHOUSE_FORMAT_VERSION {
            return Err(PersistenceError::InvalidWarehouseConfig(
                "unsupported format_version".to_string(),
            ));
        }
        validate_nonempty_canonical(&self.research_namespace, "research namespace")?;
        #[cfg(windows)]
        alfars_persistence::fs::windows::normalize_absolute_fixed_path(&self.root)?;
        #[cfg(not(windows))]
        if !self.root.is_absolute()
            || self.root == Path::new("/")
            || self
                .root
                .components()
                .any(|component| !matches!(component, Component::RootDir | Component::Normal(_)))
        {
            return Err(PersistenceError::InvalidWarehouseConfig(
                "root must be an absolute normalized local path".to_string(),
            ));
        }
        if self.max_artifact_bytes < ARTIFACT_CHUNK_BYTES as u64
            || self.max_inline_metadata_bytes == 0
            || self.max_batch_metadata_bytes < self.max_inline_metadata_bytes
            || self.max_batch_metadata_rows < 2
            || self.max_batch_candidates == 0
            || self.max_query_rows == 0
            || self.orphan_grace_micros == 0
        {
            return Err(PersistenceError::InvalidWarehouseConfig(
                "all warehouse bounds must be positive and internally ordered".to_string(),
            ));
        }
        let chunk_count = self
            .max_artifact_bytes
            .div_ceil(ARTIFACT_CHUNK_BYTES as u64);
        if chunk_count > u64::from(u32::MAX) || self.max_batch_metadata_rows > u32::MAX as usize {
            return Err(PersistenceError::InvalidWarehouseConfig(
                "warehouse count bound exceeds its u32 carrier".to_string(),
            ));
        }
        Ok(())
    }
}

/// Sealed owner projection consumed by `prepare_batch`. Its fields and
/// constructors are crate-private so Persistence never accepts caller-authored
/// roots or raw index entries.
#[derive(Debug)]
pub struct PreparedFamilyProjectionDelta {
    namespace: String,
    family_id: WarehouseForeignId,
    expected_predecessor_batch: Option<WarehouseBatchId>,
    expected_predecessor_head_fingerprint: String,
    predecessor_current_root: WarehouseArtifactId,
    predecessor_history_root: WarehouseArtifactId,
    predecessor_alias_root: WarehouseArtifactId,
    semantic_batch_commitment: String,
    pub(crate) current_release_entries: Vec<FamilyQueryIndexEntry>,
    pub(crate) decision_history_entries: Vec<FamilyQueryIndexEntry>,
    pub(crate) candidate_alias_entries: Vec<FamilyQueryIndexEntry>,
    audit_mode: FamilyProjectionAuditMode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FamilyProjectionAuditMode {
    W1CanonicalEmpty,
    W3OwnerValidated,
}

impl PreparedFamilyProjectionDelta {
    pub fn w1_empty_audit(
        draft: &WarehouseBatchDraft,
        predecessor: &NamespaceHeadRecord,
        candidate_alias_entries: Vec<FamilyQueryIndexEntry>,
    ) -> Result<Self, PersistenceError> {
        draft.validate()?;
        predecessor.validate()?;
        if draft
            .rows
            .iter()
            .any(|row| row.entity_kind == WarehouseEntityKind::DecisionEvent)
        {
            return Err(integrity("W1 rejects every Audit decision row"));
        }
        for (kind, actual) in [
            (
                FamilyQueryIndexKind::CurrentReleases,
                &predecessor.query_roots.current_releases,
            ),
            (
                FamilyQueryIndexKind::DecisionHistory,
                &predecessor.query_roots.decision_history,
            ),
        ] {
            let expected = canonical_empty_query_root(kind)?;
            if actual != &expected {
                return Err(integrity(
                    "W1 requires canonical empty current/history predecessor roots",
                ));
            }
        }
        validate_candidate_alias_projection(&draft.rows, &candidate_alias_entries)?;
        Ok(Self {
            namespace: draft.rows[0].namespace.clone(),
            family_id: draft.family_id.clone(),
            expected_predecessor_batch: predecessor.batch_id.clone(),
            expected_predecessor_head_fingerprint: predecessor.deterministic_fingerprint.clone(),
            predecessor_current_root: predecessor.query_roots.current_releases.clone(),
            predecessor_history_root: predecessor.query_roots.decision_history.clone(),
            predecessor_alias_root: predecessor.query_roots.candidate_aliases.clone(),
            semantic_batch_commitment: draft.semantic_commitment()?,
            current_release_entries: Vec::new(),
            decision_history_entries: Vec::new(),
            candidate_alias_entries,
            audit_mode: FamilyProjectionAuditMode::W1CanonicalEmpty,
        })
    }

    pub fn w3_owner_validated(
        draft: &WarehouseBatchDraft,
        predecessor: &NamespaceHeadRecord,
        current_release_entries: Vec<FamilyQueryIndexEntry>,
        decision_history_entries: Vec<FamilyQueryIndexEntry>,
        candidate_alias_entries: Vec<FamilyQueryIndexEntry>,
    ) -> Result<Self, PersistenceError> {
        draft.validate()?;
        predecessor.validate()?;
        validate_w3_audit_projection(
            &draft.rows,
            &current_release_entries,
            &decision_history_entries,
        )?;
        validate_candidate_alias_projection(&draft.rows, &candidate_alias_entries)?;
        Ok(Self {
            namespace: draft.rows[0].namespace.clone(),
            family_id: draft.family_id.clone(),
            expected_predecessor_batch: predecessor.batch_id.clone(),
            expected_predecessor_head_fingerprint: predecessor.deterministic_fingerprint.clone(),
            predecessor_current_root: predecessor.query_roots.current_releases.clone(),
            predecessor_history_root: predecessor.query_roots.decision_history.clone(),
            predecessor_alias_root: predecessor.query_roots.candidate_aliases.clone(),
            semantic_batch_commitment: draft.semantic_commitment()?,
            current_release_entries,
            decision_history_entries,
            candidate_alias_entries,
            audit_mode: FamilyProjectionAuditMode::W3OwnerValidated,
        })
    }

    pub(crate) fn validate_for(
        &self,
        draft: &WarehouseBatchDraft,
        predecessor: &NamespaceHeadRecord,
    ) -> Result<(), PersistenceError> {
        if self.namespace != draft.rows[0].namespace
            || self.family_id != draft.family_id
            || self.expected_predecessor_batch != predecessor.batch_id
            || self.expected_predecessor_head_fingerprint != predecessor.deterministic_fingerprint
            || self.predecessor_current_root != predecessor.query_roots.current_releases
            || self.predecessor_history_root != predecessor.query_roots.decision_history
            || self.predecessor_alias_root != predecessor.query_roots.candidate_aliases
            || self.semantic_batch_commitment != draft.semantic_commitment()?
        {
            return Err(PersistenceError::ConcurrentNamespaceUpdate);
        }
        match self.audit_mode {
            FamilyProjectionAuditMode::W1CanonicalEmpty => {
                if draft
                    .rows
                    .iter()
                    .any(|row| row.entity_kind == WarehouseEntityKind::DecisionEvent)
                    || predecessor.query_roots.current_releases
                        != canonical_empty_query_root(FamilyQueryIndexKind::CurrentReleases)?
                    || predecessor.query_roots.decision_history
                        != canonical_empty_query_root(FamilyQueryIndexKind::DecisionHistory)?
                    || !self.current_release_entries.is_empty()
                    || !self.decision_history_entries.is_empty()
                {
                    return Err(integrity("W1 Audit projection is not canonical empty"));
                }
            }
            FamilyProjectionAuditMode::W3OwnerValidated => validate_w3_audit_projection(
                &draft.rows,
                &self.current_release_entries,
                &self.decision_history_entries,
            )?,
        }
        validate_candidate_alias_projection(&draft.rows, &self.candidate_alias_entries)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WarehouseQuery {
    pub entity_kind: Option<WarehouseEntityKind>,
    pub entity_id: Option<String>,
    pub subject_id: Option<String>,
    pub family_id: Option<String>,
    pub cohort_id: Option<String>,
    pub after: Option<WarehouseCursor>,
    pub limit: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WarehouseCursor {
    pub(crate) inner: WarehouseCursorInner,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum WarehouseCursorInner {
    Publication {
        query_fingerprint: String,
        publication_id: String,
        ordinal: u32,
        entity_kind: WarehouseEntityKind,
        entity_id: String,
        event_sequence: u64,
    },
    DependencyReverse {
        query_fingerprint: String,
        subject_id: String,
        entity_kind: WarehouseEntityKind,
        entity_id: String,
        publication_id: String,
        ordinal: u32,
    },
    EntityLookup {
        query_fingerprint: String,
        entity_kind: WarehouseEntityKind,
        entity_id: String,
        publication_id: String,
        ordinal: u32,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WarehousePage {
    pub rows: Vec<WarehouseRow>,
    pub next: Option<WarehouseCursor>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct WarehousePublicationGeneration {
    pub(crate) format_version: u16,
    pub(crate) generation: u64,
    pub(crate) deterministic_fingerprint: String,
}

impl WarehousePublicationGeneration {
    pub(crate) fn new(generation: u64) -> Result<Self, PersistenceError> {
        let mut canonical = Canonical::domain(b"alfars.warehouse-publication-generation\0");
        canonical.u16(WAREHOUSE_FORMAT_VERSION);
        canonical.u64(generation);
        Ok(Self {
            format_version: WAREHOUSE_FORMAT_VERSION,
            generation,
            deterministic_fingerprint: hex_digest(canonical.finish()),
        })
    }

    pub(crate) fn validate(&self) -> Result<(), PersistenceError> {
        if self.format_version != WAREHOUSE_FORMAT_VERSION || self != &Self::new(self.generation)? {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WarehouseOrphanAuditPage {
    pub snapshot_fingerprint: String,
    pub publication_generation: u64,
    pub head_set_fingerprint: String,
    pub scanned_candidate_count: u64,
    pub referenced_ordinary_artifact_count: u64,
    pub referenced_query_index_node_count: u64,
    pub total_orphan_ordinary_artifact_count: u64,
    pub total_orphan_query_index_node_count: u64,
    pub total_orphan_batch_count: u64,
    pub orphan_objects: Vec<WarehouseOrphanObjectEntry>,
    pub orphan_batches: Vec<WarehouseOrphanBatchEntry>,
    pub done: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarehouseOrphanObjectEntry {
    pub artifact_id: WarehouseArtifactId,
    pub kind: WarehouseOrphanObjectKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WarehouseOrphanObjectKind {
    OrdinaryArtifact,
    QueryIndexNode,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarehouseOrphanBatchEntry {
    pub batch_id: WarehouseBatchId,
    pub state: WarehouseOrphanBatchState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WarehouseOrphanBatchState {
    CompletePair,
    BatchOnly,
    ManifestOnly,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind", content = "value")]
pub(crate) enum WarehouseOrphanSnapshotEntry {
    Object(WarehouseOrphanObjectEntry),
    Batch(WarehouseOrphanBatchEntry),
}

struct ArtifactPlan {
    total_bytes: u64,
    complete_hash: String,
    chunk_hashes: Vec<String>,
}

struct ArtifactPlanningSink {
    max_bytes: u64,
    total_bytes: u64,
    complete: Sha256Sink,
    chunk: Sha256Sink,
    chunk_len: usize,
    chunk_hashes: Vec<String>,
}

struct ArtifactEmissionSink<'a> {
    manifest: &'a WarehouseArtifactManifest,
    consumer: &'a mut dyn FnMut(WarehouseArtifactChunk) -> Result<(), PersistenceError>,
    complete: Sha256Sink,
    total_bytes: u64,
    chunk_payload: Vec<u8>,
    chunk_index: u32,
    chunk_count: u32,
    failure: Option<PersistenceError>,
}

impl ArtifactEmissionSink<'_> {
    fn emit_chunk(&mut self) -> io::Result<()> {
        let index = usize::try_from(self.chunk_index)
            .map_err(|_| io::Error::other("artifact chunk index overflows usize"))?;
        let payload_sha256 = hex_digest(sha256_digest(&self.chunk_payload));
        if self.manifest.ordered_chunk_hashes.get(index) != Some(&payload_sha256) {
            return Err(io::Error::other("artifact second-pass chunk hash mismatch"));
        }
        let chunk = WarehouseArtifactChunk {
            artifact_id: self.manifest.id.clone(),
            artifact_kind: self.manifest.artifact_kind.clone(),
            storage_format: self.manifest.storage_format.clone(),
            chunk_index: self.chunk_index,
            chunk_count: self.chunk_count,
            payload: std::mem::take(&mut self.chunk_payload),
            payload_sha256,
        };
        self.chunk_payload = Vec::with_capacity(ARTIFACT_CHUNK_BYTES);
        if let Err(error) = (self.consumer)(chunk) {
            self.failure = Some(error);
            return Err(io::Error::other("artifact chunk consumer rejected payload"));
        }
        self.chunk_index = self
            .chunk_index
            .checked_add(1)
            .ok_or_else(|| io::Error::other("artifact chunk index overflow"))?;
        Ok(())
    }

    fn finish(mut self) -> Result<(), PersistenceError> {
        if !self.chunk_payload.is_empty() || self.total_bytes == 0 {
            self.emit_chunk().map_err(|error| {
                self.failure.take().unwrap_or_else(|| {
                    PersistenceError::Integrity(format!(
                        "artifact second-pass emission failed: {error}"
                    ))
                })
            })?;
        }
        if self.chunk_index != self.chunk_count
            || self.total_bytes != self.manifest.total_uncompressed_bytes
            || hex_digest(self.complete.finish().1) != self.manifest.complete_payload_sha256
        {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }
}

impl Write for ArtifactEmissionSink<'_> {
    fn write(&mut self, mut buf: &[u8]) -> io::Result<usize> {
        let original = buf.len();
        let added = u64::try_from(original)
            .map_err(|_| io::Error::other("artifact write length overflows u64"))?;
        self.total_bytes = self
            .total_bytes
            .checked_add(added)
            .ok_or_else(|| io::Error::other("artifact byte length overflow"))?;
        if self.total_bytes > self.manifest.total_uncompressed_bytes {
            return Err(io::Error::other(
                "artifact second pass exceeds declared length",
            ));
        }
        self.complete.write_all(buf)?;
        while !buf.is_empty() {
            let remaining = ARTIFACT_CHUNK_BYTES - self.chunk_payload.len();
            let take = remaining.min(buf.len());
            self.chunk_payload.extend_from_slice(&buf[..take]);
            buf = &buf[take..];
            if self.chunk_payload.len() == ARTIFACT_CHUNK_BYTES {
                self.emit_chunk()?;
            }
        }
        Ok(original)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl ArtifactPlanningSink {
    fn new(max_bytes: u64) -> Self {
        Self {
            max_bytes,
            total_bytes: 0,
            complete: Sha256Sink::new(),
            chunk: Sha256Sink::new(),
            chunk_len: 0,
            chunk_hashes: Vec::new(),
        }
    }

    fn close_chunk(&mut self) {
        let digest = std::mem::take(&mut self.chunk).finish().1;
        self.chunk_hashes.push(hex_digest(digest));
        self.chunk_len = 0;
    }

    fn finish(mut self) -> Result<ArtifactPlan, PersistenceError> {
        if self.chunk_len > 0 || self.total_bytes == 0 {
            self.close_chunk();
        }
        let complete_hash = hex_digest(self.complete.finish().1);
        Ok(ArtifactPlan {
            total_bytes: self.total_bytes,
            complete_hash,
            chunk_hashes: self.chunk_hashes,
        })
    }
}

impl Write for ArtifactPlanningSink {
    fn write(&mut self, mut buf: &[u8]) -> io::Result<usize> {
        let original = buf.len();
        let added = u64::try_from(original)
            .map_err(|_| io::Error::other("artifact write length overflows u64"))?;
        let next = self
            .total_bytes
            .checked_add(added)
            .ok_or_else(|| io::Error::other("artifact byte length overflow"))?;
        if next > self.max_bytes {
            return Err(io::Error::other("artifact exceeds max_artifact_bytes"));
        }
        self.total_bytes = next;
        self.complete.write_all(buf)?;
        while !buf.is_empty() {
            let remaining = ARTIFACT_CHUNK_BYTES - self.chunk_len;
            let take = remaining.min(buf.len());
            self.chunk.write_all(&buf[..take])?;
            self.chunk_len += take;
            buf = &buf[take..];
            if self.chunk_len == ARTIFACT_CHUNK_BYTES {
                self.close_chunk();
            }
        }
        Ok(original)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub(crate) struct Canonical {
    sink: Sha256Sink,
}

impl Canonical {
    pub(crate) fn domain(domain: &[u8]) -> Self {
        let mut sink = Sha256Sink::new();
        let _ = sink.write_all(domain);
        Self { sink }
    }

    pub(crate) fn u8(&mut self, value: u8) {
        let _ = self.sink.write_all(&[value]);
    }

    pub(crate) fn u16(&mut self, value: u16) {
        let _ = self.sink.write_all(&value.to_be_bytes());
    }

    pub(crate) fn u64(&mut self, value: u64) {
        let _ = self.sink.write_all(&value.to_be_bytes());
    }

    pub(crate) fn len(&mut self, value: usize) -> Result<(), PersistenceError> {
        let value = u64::try_from(value)
            .map_err(|_| PersistenceError::LimitExceeded("length exceeds u64".to_string()))?;
        self.u64(value);
        Ok(())
    }

    pub(crate) fn bytes(&mut self, value: &[u8]) -> Result<(), PersistenceError> {
        self.len(value.len())?;
        let _ = self.sink.write_all(value);
        Ok(())
    }

    pub(crate) fn string(&mut self, value: &str) -> Result<(), PersistenceError> {
        self.bytes(value.as_bytes())
    }

    pub(crate) fn option_string(&mut self, value: Option<&str>) -> Result<(), PersistenceError> {
        match value {
            Some(value) => {
                self.u8(1);
                self.string(value)
            }
            None => {
                self.u8(0);
                Ok(())
            }
        }
    }

    pub(crate) fn finish(self) -> [u8; 32] {
        self.sink.finish().1
    }
}

pub(crate) fn validate_sha256_hex(value: &str, name: &str) -> Result<(), PersistenceError> {
    if value.len() != 64
        || !value
            .as_bytes()
            .iter()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
    {
        return Err(integrity(format!(
            "{name} must be canonical lowercase SHA-256 hex"
        )));
    }
    Ok(())
}

pub(crate) fn validate_nonempty_canonical(value: &str, name: &str) -> Result<(), PersistenceError> {
    if value.is_empty() || value.trim() != value || value.contains('\0') {
        return Err(integrity(format!(
            "{name} must be nonempty canonical UTF-8"
        )));
    }
    Ok(())
}

pub(crate) fn integrity(reason: impl Into<String>) -> PersistenceError {
    PersistenceError::Integrity(reason.into())
}

pub(crate) fn validate_query_index_key(
    kind: FamilyQueryIndexKind,
    key: &[u8],
) -> Result<(), PersistenceError> {
    let validate_hex_bytes = |bytes: &[u8]| {
        if bytes.len() != 64
            || !bytes
                .iter()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
        {
            return Err(integrity(
                "query-index key contains a noncanonical stable id",
            ));
        }
        Ok(())
    };
    match kind {
        FamilyQueryIndexKind::CurrentReleases => validate_hex_bytes(key),
        FamilyQueryIndexKind::DecisionHistory => {
            if key.len() != 136 {
                return Err(integrity("decision-history key has the wrong width"));
            }
            validate_hex_bytes(&key[..64])?;
            let sequence = u64::from_be_bytes(
                key[64..72]
                    .try_into()
                    .map_err(|_| integrity("decision-history sequence decode failed"))?,
            );
            if sequence == 0 {
                return Err(integrity("decision-history sequence must be positive"));
            }
            validate_hex_bytes(&key[72..])
        }
        FamilyQueryIndexKind::CandidateAliases => {
            if key.len() != 128 {
                return Err(integrity("candidate-alias key has the wrong width"));
            }
            validate_hex_bytes(&key[..64])?;
            validate_hex_bytes(&key[64..])
        }
        FamilyQueryIndexKind::PublicationOrder => {
            if key.len() != 142 {
                return Err(integrity("publication-order key has the wrong width"));
            }
            validate_hex_bytes(&key[..64])?;
            WarehouseEntityKind::from_tag(u16::from_be_bytes(
                key[68..70]
                    .try_into()
                    .map_err(|_| integrity("publication entity-kind decode failed"))?,
            ))?;
            validate_hex_bytes(&key[70..134])
        }
        FamilyQueryIndexKind::EntityLookup => {
            if key.len() != 134 {
                return Err(integrity("entity-lookup key has the wrong width"));
            }
            WarehouseEntityKind::from_tag(u16::from_be_bytes(
                key[..2]
                    .try_into()
                    .map_err(|_| integrity("entity kind decode failed"))?,
            ))?;
            validate_hex_bytes(&key[2..66])?;
            validate_hex_bytes(&key[66..130])
        }
        FamilyQueryIndexKind::DependencyReverse => {
            if key.len() != 198 {
                return Err(integrity("dependency-reverse key has the wrong width"));
            }
            validate_hex_bytes(&key[..64])?;
            WarehouseEntityKind::from_tag(u16::from_be_bytes(
                key[64..66]
                    .try_into()
                    .map_err(|_| integrity("dependency kind decode failed"))?,
            ))?;
            validate_hex_bytes(&key[66..130])?;
            validate_hex_bytes(&key[130..194])
        }
        FamilyQueryIndexKind::ReachableArtifacts => validate_hex_bytes(key),
    }
}

pub(crate) fn validate_query_index_seek_key(
    kind: FamilyQueryIndexKind,
    key: &[u8],
) -> Result<(), PersistenceError> {
    if kind == FamilyQueryIndexKind::DecisionHistory
        && key.len() == 136
        && key[64..72] == 0_u64.to_be_bytes()
        && key[72..].iter().all(|byte| *byte == b'0')
    {
        return validate_sha256_hex_bytes(&key[..64]);
    }
    validate_query_index_key(kind, key)
}

pub(crate) fn validate_sha256_hex_bytes(bytes: &[u8]) -> Result<(), PersistenceError> {
    if bytes.len() != 64
        || !bytes
            .iter()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
    {
        return Err(integrity(
            "query-index key contains a noncanonical stable id",
        ));
    }
    Ok(())
}

pub(crate) fn canonical_empty_query_root(
    kind: FamilyQueryIndexKind,
) -> Result<WarehouseArtifactId, PersistenceError> {
    let node = FamilyQueryIndexNode::empty(kind);
    let encoder = FamilyQueryIndexNodeEncoder::new(&node)?;
    Ok(WarehouseArtifactManifest::plan(&encoder, ARTIFACT_CHUNK_BYTES as u64)?.id)
}

pub(crate) fn validate_candidate_alias_projection(
    rows: &[WarehouseRow],
    entries: &[FamilyQueryIndexEntry],
) -> Result<(), PersistenceError> {
    let mut expected = rows
        .iter()
        .filter(|row| row.entity_kind == WarehouseEntityKind::CandidateAlias)
        .map(|row| {
            let mut key = row.subject_id.as_bytes().to_vec();
            key.extend_from_slice(row.entity_id.as_bytes());
            let value = FamilyQueryIndexValue::ImmutableRow {
                entity_kind: row.entity_kind,
                entity_id: row.entity_id.clone(),
                payload_sha256: row.payload_sha256.clone(),
            }
            .encode()?;
            Ok(FamilyQueryIndexEntry { key, value })
        })
        .collect::<Result<Vec<_>, PersistenceError>>()?;
    expected.sort_by(|left, right| left.key.cmp(&right.key));
    if entries != expected {
        return Err(integrity(
            "candidate-alias projection is not owner-complete for semantic rows",
        ));
    }
    Ok(())
}

pub(crate) fn validate_w3_audit_projection(
    rows: &[WarehouseRow],
    current_entries: &[FamilyQueryIndexEntry],
    history_entries: &[FamilyQueryIndexEntry],
) -> Result<(), PersistenceError> {
    if current_entries
        .windows(2)
        .any(|pair| pair[0].key >= pair[1].key)
        || history_entries
            .windows(2)
            .any(|pair| pair[0].key >= pair[1].key)
    {
        return Err(integrity(
            "W3 Audit projection keys must be strictly byte-sorted",
        ));
    }

    let decisions = rows
        .iter()
        .filter(|row| row.entity_kind == WarehouseEntityKind::DecisionEvent)
        .collect::<Vec<_>>();
    if decisions.is_empty() {
        return Err(integrity(
            "W3 Audit projection requires at least one decision row",
        ));
    }
    let mut expected_history = decisions
        .iter()
        .map(|row| {
            let mut key = row.subject_id.as_bytes().to_vec();
            key.extend_from_slice(&row.event_sequence.to_be_bytes());
            key.extend_from_slice(row.entity_id.as_bytes());
            let value = FamilyQueryIndexValue::ImmutableRow {
                entity_kind: WarehouseEntityKind::DecisionEvent,
                entity_id: row.entity_id.clone(),
                payload_sha256: row.payload_sha256.clone(),
            }
            .encode()?;
            Ok(FamilyQueryIndexEntry { key, value })
        })
        .collect::<Result<Vec<_>, PersistenceError>>()?;
    expected_history.sort_by(|left, right| left.key.cmp(&right.key));
    if history_entries != expected_history {
        return Err(integrity(
            "decision-history projection is not owner-complete for decision rows",
        ));
    }

    let mut latest_factor_decisions = BTreeMap::<&str, &WarehouseRow>::new();
    for row in decisions.into_iter().filter(|row| {
        matches!(
            row.semantic_version.as_str(),
            "factor-decision-event-1" | "factor-decision-event-2"
        )
    }) {
        let slot = latest_factor_decisions
            .entry(row.subject_id.as_str())
            .or_insert(row);
        if row.event_sequence > slot.event_sequence {
            *slot = row;
        }
    }
    for entry in current_entries {
        validate_query_index_key(FamilyQueryIndexKind::CurrentReleases, &entry.key)?;
        validate_query_index_value(FamilyQueryIndexKind::CurrentReleases, &entry.value)?;
    }
    for (release_id, row) in latest_factor_decisions {
        let entry = current_entries
            .iter()
            .find(|entry| entry.key == release_id.as_bytes())
            .ok_or_else(|| {
                integrity("current-release projection omits the latest factor decision")
            })?;
        if !matches!(
            FamilyQueryIndexValue::decode(&entry.value)?,
            FamilyQueryIndexValue::CurrentRelease {
                decision_event_id,
                decision_payload_sha256,
                ..
            } if decision_event_id == row.entity_id
                && decision_payload_sha256 == row.payload_sha256
        ) {
            return Err(PersistenceError::FingerprintMismatch);
        }
    }
    Ok(())
}

pub(crate) fn generic_row_index_entries(
    rows: &[WarehouseRow],
    kind: FamilyQueryIndexKind,
) -> Result<Vec<FamilyQueryIndexEntry>, PersistenceError> {
    if !matches!(
        kind,
        FamilyQueryIndexKind::PublicationOrder
            | FamilyQueryIndexKind::EntityLookup
            | FamilyQueryIndexKind::DependencyReverse
    ) {
        return Err(integrity("row index requested for a non-row tree"));
    }
    let mut entries = rows
        .iter()
        .map(|row| {
            row.validate_published()?;
            let key = match kind {
                FamilyQueryIndexKind::PublicationOrder => {
                    let mut key = row.publication_id.as_bytes().to_vec();
                    key.extend_from_slice(&row.ordinal.to_be_bytes());
                    key.extend_from_slice(&row.entity_kind.tag().to_be_bytes());
                    key.extend_from_slice(row.entity_id.as_bytes());
                    key.extend_from_slice(&row.event_sequence.to_be_bytes());
                    key
                }
                FamilyQueryIndexKind::EntityLookup => {
                    let mut key = row.entity_kind.tag().to_be_bytes().to_vec();
                    key.extend_from_slice(row.entity_id.as_bytes());
                    key.extend_from_slice(row.publication_id.as_bytes());
                    key.extend_from_slice(&row.ordinal.to_be_bytes());
                    key
                }
                FamilyQueryIndexKind::DependencyReverse => {
                    let mut key = row.subject_id.as_bytes().to_vec();
                    key.extend_from_slice(&row.entity_kind.tag().to_be_bytes());
                    key.extend_from_slice(row.entity_id.as_bytes());
                    key.extend_from_slice(row.publication_id.as_bytes());
                    key.extend_from_slice(&row.ordinal.to_be_bytes());
                    key
                }
                _ => return Err(integrity("row index requested for a non-row tree")),
            };
            let value = serde_json::to_vec(row)
                .map_err(|error| integrity(format!("indexed row encode failed: {error}")))?;
            validate_query_index_key(kind, &key)?;
            validate_query_index_value(kind, &value)?;
            Ok(FamilyQueryIndexEntry { key, value })
        })
        .collect::<Result<Vec<_>, PersistenceError>>()?;
    entries.sort_by(|left, right| left.key.cmp(&right.key));
    if entries.windows(2).any(|pair| pair[0].key == pair[1].key) {
        return Err(PersistenceError::Collision(
            "generic row index contains a duplicate key".to_string(),
        ));
    }
    Ok(entries)
}

pub(crate) fn reachable_artifact_index_entries(
    rows: &[WarehouseRow],
) -> Result<Vec<FamilyQueryIndexEntry>, PersistenceError> {
    let mut entries = rows
        .iter()
        .filter(|row| row.entity_kind == WarehouseEntityKind::ArtifactCommit)
        .map(|row| {
            let manifest: WarehouseArtifactManifest = serde_json::from_slice(&row.payload)
                .map_err(|error| integrity(format!("artifact manifest decode failed: {error}")))?;
            manifest.validate()?;
            if manifest.id.as_str() != row.entity_id {
                return Err(integrity("artifact row id does not match its manifest"));
            }
            let value = serde_json::to_vec(&manifest)
                .map_err(|error| integrity(format!("artifact manifest encode failed: {error}")))?;
            Ok(FamilyQueryIndexEntry {
                key: manifest.id.as_str().as_bytes().to_vec(),
                value,
            })
        })
        .collect::<Result<Vec<_>, PersistenceError>>()?;
    entries.sort_by(|left, right| left.key.cmp(&right.key));
    entries.dedup_by(|left, right| left.key == right.key && left.value == right.value);
    if entries.windows(2).any(|pair| pair[0].key == pair[1].key) {
        return Err(PersistenceError::Collision(
            "artifact id maps to different manifests".to_string(),
        ));
    }
    Ok(entries)
}

pub(crate) fn validate_query_index_value(
    kind: FamilyQueryIndexKind,
    bytes: &[u8],
) -> Result<(), PersistenceError> {
    if matches!(
        kind,
        FamilyQueryIndexKind::PublicationOrder
            | FamilyQueryIndexKind::EntityLookup
            | FamilyQueryIndexKind::DependencyReverse
    ) {
        let row: WarehouseRow = serde_json::from_slice(bytes)
            .map_err(|error| integrity(format!("indexed row decode failed: {error}")))?;
        row.validate_published()?;
        if serde_json::to_vec(&row)
            .map_err(|error| integrity(format!("indexed row encode failed: {error}")))?
            != bytes
        {
            return Err(integrity("indexed row is not canonical"));
        }
        return Ok(());
    }
    if kind == FamilyQueryIndexKind::ReachableArtifacts {
        let manifest: WarehouseArtifactManifest = serde_json::from_slice(bytes)
            .map_err(|error| integrity(format!("indexed manifest decode failed: {error}")))?;
        manifest.validate()?;
        if serde_json::to_vec(&manifest)
            .map_err(|error| integrity(format!("indexed manifest encode failed: {error}")))?
            != bytes
        {
            return Err(integrity("indexed artifact manifest is not canonical"));
        }
        return Ok(());
    }
    let value = FamilyQueryIndexValue::decode(bytes)?;
    match (kind, value) {
        (FamilyQueryIndexKind::CurrentReleases, FamilyQueryIndexValue::CurrentRelease { .. }) => {
            Ok(())
        }
        (
            FamilyQueryIndexKind::DecisionHistory,
            FamilyQueryIndexValue::ImmutableRow {
                entity_kind: WarehouseEntityKind::DecisionEvent,
                ..
            },
        ) => Ok(()),
        (
            FamilyQueryIndexKind::CandidateAliases,
            FamilyQueryIndexValue::ImmutableRow {
                entity_kind: WarehouseEntityKind::CandidateAlias,
                ..
            },
        ) => Ok(()),
        _ => Err(integrity("query-index value kind does not match its tree")),
    }
}
