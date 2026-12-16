//! Warehouse artifact manifests, encoders, entity kinds, dependency edges, config, and rows.

use std::io::{self, Write};
use std::path::PathBuf;
#[cfg(not(windows))]
use std::path::{Component, Path};

use alfars_contracts::domain_ids::warehouse::{
    WarehouseArtifactId, WarehouseDependencyEdgeId, WarehouseForeignId,
};
use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_persistence::PersistenceError;
use serde::{Deserialize, Serialize};

use super::metrics::{
    ARTIFACT_CHUNK_BYTES, ARTIFACT_STORAGE_FORMAT, Canonical, WAREHOUSE_FORMAT_VERSION, hex_digest,
    integrity, is_query_index_artifact, refuse_ungranted_execution_artifact, sha256_digest,
    validate_nonempty_canonical, validate_sha256_hex,
};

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

    pub(super) fn validate_semantic_draft(&self) -> Result<(), PersistenceError> {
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
