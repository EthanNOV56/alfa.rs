//! Shared L0 contracts for Research (RW) / Production (RO) warehouse isolation
//! and `audit`-signed content-addressed `ArtifactClosure` promotion (ADR-006 Wave 3b).
//!
//! Pure L0 definitions so `alfars-audit`, `alfars-warehouse`, `alfars-lab`, and
//! higher surfaces share exact immutable closure identities and promotion
//! receipts without introducing upward or cyclic dependencies.

use std::fmt;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};

use crate::contracts::audit_ids::ApprovalId;
use crate::contracts::warehouse_ids::WarehouseBatchId;

pub const ARTIFACT_CLOSURE_FORMAT_VERSION: u16 = 1;

/// Physical access mode for a `FactorWarehouseStore` deployment.
///
/// Research deployments open in `ResearchRw`; Production deployments open in
/// `ProductionRo` and fail closed on every mutating entrypoint before touching
/// the filesystem.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WarehouseMode {
    ResearchRw,
    ProductionRo,
}

impl WarehouseMode {
    pub fn is_read_only(self) -> bool {
        matches!(self, Self::ProductionRo)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::ResearchRw => "research_rw",
            Self::ProductionRo => "production_ro",
        }
    }
}

/// Authoritative artifact kinds covered by ADR-006 content-addressed closures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactKind {
    Factor,
    Model,
    Alpha,
    Book,
    Run,
    TrialLedger,
    ReleasePackage,
}

impl ArtifactKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Factor => "factor",
            Self::Model => "model",
            Self::Alpha => "alpha",
            Self::Book => "book",
            Self::Run => "run",
            Self::TrialLedger => "trial_ledger",
            Self::ReleasePackage => "release_package",
        }
    }
}

/// Errors returned during closure sealing, verification, promotion, or admission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClosureError {
    InvalidField(String),
    InvalidDependencyOrder(String),
    IntegrityMismatch(String),
    ReadOnlyViolation(String),
    ModeMismatch(String),
    UnsignedPromotion(String),
    AuditError(String),
    AuditBindingMismatch(String),
    PersistenceConflict(String),
    PersistenceError(String),
    SerializationError(String),
}

impl fmt::Display for ClosureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidField(msg) => write!(f, "invalid artifact closure field: {msg}"),
            Self::InvalidDependencyOrder(msg) => {
                write!(f, "artifact closure dependency order violation: {msg}")
            }
            Self::IntegrityMismatch(msg) => {
                write!(f, "artifact closure integrity mismatch: {msg}")
            }
            Self::ReadOnlyViolation(msg) => {
                write!(f, "artifact closure read-only violation: {msg}")
            }
            Self::ModeMismatch(msg) => write!(f, "warehouse mode mismatch: {msg}"),
            Self::UnsignedPromotion(msg) => {
                write!(f, "artifact closure promotion requires signed audit: {msg}")
            }
            Self::AuditError(msg) => write!(f, "artifact closure audit error: {msg}"),
            Self::AuditBindingMismatch(msg) => {
                write!(f, "artifact closure audit binding mismatch: {msg}")
            }
            Self::PersistenceConflict(msg) => {
                write!(f, "artifact closure persistence conflict: {msg}")
            }
            Self::PersistenceError(msg) => {
                write!(f, "artifact closure persistence error: {msg}")
            }
            Self::SerializationError(msg) => {
                write!(f, "artifact closure serialization error: {msg}")
            }
        }
    }
}

impl std::error::Error for ClosureError {}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .as_bytes()
            .iter()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
}

fn hex_digest(digest: [u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for byte in digest {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest: [u8; 32] = Sha256::digest(bytes).into();
    hex_digest(digest)
}

fn validate_nonempty_canonical(value: &str, name: &str) -> Result<(), ClosureError> {
    if value.is_empty() || value.trim() != value || value.contains('\0') {
        return Err(ClosureError::InvalidField(format!(
            "{name} must be nonempty canonical UTF-8"
        )));
    }
    Ok(())
}

fn validate_json_text(value: &str, name: &str) -> Result<(), ClosureError> {
    validate_nonempty_canonical(value, name)?;
    serde_json::from_str::<serde_json::Value>(value)
        .map_err(|err| ClosureError::InvalidField(format!("{name} must be valid JSON: {err}")))?;
    Ok(())
}

fn validate_sorted_unique_deps(deps: &[ArtifactClosureId]) -> Result<(), ClosureError> {
    if deps.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(ClosureError::InvalidDependencyOrder(
            "dependency_ids must be strictly sorted and deduplicated".to_string(),
        ));
    }
    Ok(())
}

struct CanonicalHasher {
    hash: Sha256,
}

impl CanonicalHasher {
    fn domain(domain: &[u8]) -> Self {
        let mut hash = Sha256::new();
        hash.update(domain);
        Self { hash }
    }

    fn u8(&mut self, value: u8) {
        self.hash.update([value]);
    }

    fn u16(&mut self, value: u16) {
        self.hash.update(value.to_be_bytes());
    }

    fn u64(&mut self, value: u64) {
        self.hash.update(value.to_be_bytes());
    }

    fn string(&mut self, value: &str) -> Result<(), ClosureError> {
        let len = u64::try_from(value.len())
            .map_err(|_| ClosureError::InvalidField("string length exceeds u64".to_string()))?;
        self.u64(len);
        self.hash.update(value.as_bytes());
        Ok(())
    }

    fn opt_string(&mut self, value: Option<&str>) -> Result<(), ClosureError> {
        match value {
            None => {
                self.u8(0);
                Ok(())
            }
            Some(text) => {
                self.u8(1);
                self.string(text)
            }
        }
    }

    fn opt_u64(&mut self, value: Option<u64>) {
        match value {
            None => self.u8(0),
            Some(v) => {
                self.u8(1);
                self.u64(v);
            }
        }
    }

    fn finish_hex(self) -> String {
        hex_digest(self.hash.finalize().into())
    }
}

/// Content-addressed 64-char lowercase hex SHA-256 identity of an `ArtifactClosure`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ArtifactClosureId(String);

/// Borrowed canonical inputs for deriving an [`ArtifactClosureId`].
///
/// Explicitly excludes `materialized_cache_hint`: materialized tables/paths
/// are strictly caches and never authoritative closure identity (ADR-006).
pub struct ArtifactClosureIdInputs<'a> {
    pub format_version: u16,
    pub kind: ArtifactKind,
    pub source_namespace: &'a str,
    pub source_artifact_id: &'a str,
    pub source_batch_id: Option<&'a WarehouseBatchId>,
    pub dependency_ids: &'a [ArtifactClosureId],
    pub recipe_canonical_json: &'a str,
    pub preprocessing_params_json: &'a str,
    pub payload_sha256: &'a str,
    pub payload_bytes: u64,
    pub code_git_hash: &'a str,
    pub created_at_micros: u64,
}

impl ArtifactClosureId {
    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn parse(value: impl Into<String>) -> Result<Self, ClosureError> {
        let value = value.into();
        if !is_sha256_hex(&value) {
            return Err(ClosureError::InvalidField(
                "ArtifactClosureId must be 64 lowercase hexadecimal characters".to_string(),
            ));
        }
        Ok(Self(value))
    }

    pub fn derive(inputs: &ArtifactClosureIdInputs<'_>) -> Result<Self, ClosureError> {
        if inputs.format_version != ARTIFACT_CLOSURE_FORMAT_VERSION {
            return Err(ClosureError::InvalidField(format!(
                "unsupported format_version: {}",
                inputs.format_version
            )));
        }
        validate_nonempty_canonical(inputs.source_namespace, "source_namespace")?;
        validate_nonempty_canonical(inputs.source_artifact_id, "source_artifact_id")?;
        validate_sorted_unique_deps(inputs.dependency_ids)?;
        validate_json_text(inputs.recipe_canonical_json, "recipe_canonical_json")?;
        validate_json_text(
            inputs.preprocessing_params_json,
            "preprocessing_params_json",
        )?;
        if !is_sha256_hex(inputs.payload_sha256) {
            return Err(ClosureError::InvalidField(
                "payload_sha256 must be 64 lowercase hexadecimal characters".to_string(),
            ));
        }
        validate_nonempty_canonical(inputs.code_git_hash, "code_git_hash")?;

        let mut hasher = CanonicalHasher::domain(b"alfars.artifact-closure.v1\0");
        hasher.u16(inputs.format_version);
        hasher.string(inputs.kind.as_str())?;
        hasher.string(inputs.source_namespace)?;
        hasher.string(inputs.source_artifact_id)?;
        hasher.opt_string(inputs.source_batch_id.map(WarehouseBatchId::as_str))?;
        let dep_count = u64::try_from(inputs.dependency_ids.len()).map_err(|_| {
            ClosureError::InvalidField("dependency_ids length exceeds u64".to_string())
        })?;
        hasher.u64(dep_count);
        for dep in inputs.dependency_ids {
            hasher.string(dep.as_str())?;
        }
        hasher.string(inputs.recipe_canonical_json)?;
        hasher.string(inputs.preprocessing_params_json)?;
        hasher.string(inputs.payload_sha256)?;
        hasher.u64(inputs.payload_bytes);
        hasher.string(inputs.code_git_hash)?;
        hasher.u64(inputs.created_at_micros);
        Ok(Self(hasher.finish_hex()))
    }
}

impl fmt::Display for ArtifactClosureId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl Serialize for ArtifactClosureId {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for ArtifactClosureId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = crate::resource::deserialize_string(deserializer)?;
        Self::parse(value).map_err(serde::de::Error::custom)
    }
}

/// Input specification for sealing an immutable [`ArtifactClosure`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactClosureInput {
    pub kind: ArtifactKind,
    pub source_namespace: String,
    pub source_artifact_id: String,
    pub source_batch_id: Option<WarehouseBatchId>,
    pub dependency_ids: Vec<ArtifactClosureId>,
    pub recipe_canonical_json: String,
    pub preprocessing_params_json: String,
    pub code_git_hash: String,
    pub created_at_micros: u64,
    pub payload: Vec<u8>,
}

/// Content-addressed immutable closure capturing an artifact's recipe,
/// preprocessing parameters, dependency graph, and frozen payload bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactClosure {
    pub format_version: u16,
    pub id: ArtifactClosureId,
    pub kind: ArtifactKind,
    pub source_namespace: String,
    pub source_artifact_id: String,
    pub source_batch_id: Option<WarehouseBatchId>,
    pub dependency_ids: Vec<ArtifactClosureId>,
    pub recipe_canonical_json: String,
    pub preprocessing_params_json: String,
    pub payload_sha256: String,
    pub payload_bytes: u64,
    pub code_git_hash: String,
    pub created_at_micros: u64,
    pub payload: Vec<u8>,
    /// Optional non-authoritative cache path/hint. Explicitly excluded from
    /// [`ArtifactClosureId::derive`] so materialized tables remain pure cache.
    pub materialized_cache_hint: Option<String>,
}

impl ArtifactClosure {
    pub fn seal(input: ArtifactClosureInput) -> Result<Self, ClosureError> {
        let payload_bytes = u64::try_from(input.payload.len())
            .map_err(|_| ClosureError::InvalidField("payload length exceeds u64".to_string()))?;
        let payload_sha256 = sha256_hex(&input.payload);
        let id = ArtifactClosureId::derive(&ArtifactClosureIdInputs {
            format_version: ARTIFACT_CLOSURE_FORMAT_VERSION,
            kind: input.kind,
            source_namespace: &input.source_namespace,
            source_artifact_id: &input.source_artifact_id,
            source_batch_id: input.source_batch_id.as_ref(),
            dependency_ids: &input.dependency_ids,
            recipe_canonical_json: &input.recipe_canonical_json,
            preprocessing_params_json: &input.preprocessing_params_json,
            payload_sha256: &payload_sha256,
            payload_bytes,
            code_git_hash: &input.code_git_hash,
            created_at_micros: input.created_at_micros,
        })?;
        Ok(Self {
            format_version: ARTIFACT_CLOSURE_FORMAT_VERSION,
            id,
            kind: input.kind,
            source_namespace: input.source_namespace,
            source_artifact_id: input.source_artifact_id,
            source_batch_id: input.source_batch_id,
            dependency_ids: input.dependency_ids,
            recipe_canonical_json: input.recipe_canonical_json,
            preprocessing_params_json: input.preprocessing_params_json,
            payload_sha256,
            payload_bytes,
            code_git_hash: input.code_git_hash,
            created_at_micros: input.created_at_micros,
            payload: input.payload,
            materialized_cache_hint: None,
        })
    }

    pub fn with_materialized_cache_hint(mut self, hint: Option<String>) -> Self {
        self.materialized_cache_hint = hint;
        self
    }

    pub fn verify_integrity(&self) -> Result<(), ClosureError> {
        let actual_len = u64::try_from(self.payload.len())
            .map_err(|_| ClosureError::InvalidField("payload length exceeds u64".to_string()))?;
        if actual_len != self.payload_bytes {
            return Err(ClosureError::IntegrityMismatch(format!(
                "payload_bytes {} does not match actual payload length {actual_len}",
                self.payload_bytes
            )));
        }
        let actual_sha256 = sha256_hex(&self.payload);
        if actual_sha256 != self.payload_sha256 {
            return Err(ClosureError::IntegrityMismatch(
                "payload_sha256 does not match payload bytes".to_string(),
            ));
        }
        let derived = ArtifactClosureId::derive(&ArtifactClosureIdInputs {
            format_version: self.format_version,
            kind: self.kind,
            source_namespace: &self.source_namespace,
            source_artifact_id: &self.source_artifact_id,
            source_batch_id: self.source_batch_id.as_ref(),
            dependency_ids: &self.dependency_ids,
            recipe_canonical_json: &self.recipe_canonical_json,
            preprocessing_params_json: &self.preprocessing_params_json,
            payload_sha256: &self.payload_sha256,
            payload_bytes: self.payload_bytes,
            code_git_hash: &self.code_git_hash,
            created_at_micros: self.created_at_micros,
        })?;
        if derived != self.id {
            return Err(ClosureError::IntegrityMismatch(format!(
                "closure id {} does not match derived digest {derived}",
                self.id
            )));
        }
        Ok(())
    }
}

/// Lightweight audit payload recorded in L3 `alfars-audit` when promoting an
/// [`ArtifactClosure`] from Research (RW) toward Production (RO).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PromotionBinding {
    pub closure_id: ArtifactClosureId,
    pub kind: ArtifactKind,
    pub payload_sha256: String,
    pub source_namespace: String,
    pub target_namespace: String,
    pub approval: Option<ApprovalId>,
}

impl PromotionBinding {
    pub fn validate(&self) -> Result<(), ClosureError> {
        if !is_sha256_hex(&self.payload_sha256) {
            return Err(ClosureError::InvalidField(
                "promotion binding payload_sha256 must be 64 lowercase hex chars".to_string(),
            ));
        }
        validate_nonempty_canonical(&self.source_namespace, "source_namespace")?;
        validate_nonempty_canonical(&self.target_namespace, "target_namespace")?;
        Ok(())
    }
}

/// Tamper-evident receipt binding an immutable [`ArtifactClosure`], its L3
/// `alfars-audit` signature, and its L1 `alfars-persistence` checkpoint key.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PromotionReceipt {
    pub closure_id: ArtifactClosureId,
    pub kind: ArtifactKind,
    pub payload_sha256: String,
    pub source_namespace: String,
    pub target_namespace: String,
    pub actor: String,
    pub approval: Option<ApprovalId>,
    pub audit_event_id: u64,
    pub audit_signature_id: u64,
    pub audit_timestamp: u64,
    pub persistence_key: String,
    pub receipt_digest: String,
}

impl PromotionReceipt {
    fn compute_digest(
        binding: &PromotionBinding,
        actor: &str,
        audit_event_id: u64,
        audit_signature_id: u64,
        audit_timestamp: u64,
        persistence_key: &str,
    ) -> Result<String, ClosureError> {
        let mut hasher = CanonicalHasher::domain(b"alfars.promotion-receipt.v1\0");
        hasher.string(binding.closure_id.as_str())?;
        hasher.string(binding.kind.as_str())?;
        hasher.string(&binding.payload_sha256)?;
        hasher.string(&binding.source_namespace)?;
        hasher.string(&binding.target_namespace)?;
        hasher.string(actor)?;
        hasher.opt_u64(binding.approval.as_ref().map(|a| a.0));
        hasher.u64(audit_event_id);
        hasher.u64(audit_signature_id);
        hasher.u64(audit_timestamp);
        hasher.string(persistence_key)?;
        Ok(hasher.finish_hex())
    }

    pub fn binding(&self) -> PromotionBinding {
        PromotionBinding {
            closure_id: self.closure_id.clone(),
            kind: self.kind,
            payload_sha256: self.payload_sha256.clone(),
            source_namespace: self.source_namespace.clone(),
            target_namespace: self.target_namespace.clone(),
            approval: self.approval.clone(),
        }
    }

    pub fn derive(
        binding: &PromotionBinding,
        actor: impl Into<String>,
        audit_event_id: u64,
        audit_signature_id: u64,
        audit_timestamp: u64,
        persistence_key: impl Into<String>,
    ) -> Result<Self, ClosureError> {
        binding.validate()?;
        let actor = actor.into();
        let persistence_key = persistence_key.into();
        validate_nonempty_canonical(&actor, "actor")?;
        validate_nonempty_canonical(&persistence_key, "persistence_key")?;
        let receipt_digest = Self::compute_digest(
            binding,
            &actor,
            audit_event_id,
            audit_signature_id,
            audit_timestamp,
            &persistence_key,
        )?;
        Ok(Self {
            closure_id: binding.closure_id.clone(),
            kind: binding.kind,
            payload_sha256: binding.payload_sha256.clone(),
            source_namespace: binding.source_namespace.clone(),
            target_namespace: binding.target_namespace.clone(),
            actor,
            approval: binding.approval.clone(),
            audit_event_id,
            audit_signature_id,
            audit_timestamp,
            persistence_key,
            receipt_digest,
        })
    }

    pub fn verify(&self, closure: &ArtifactClosure) -> Result<(), ClosureError> {
        closure.verify_integrity()?;
        if self.closure_id != closure.id {
            return Err(ClosureError::IntegrityMismatch(
                "receipt closure_id does not match closure".to_string(),
            ));
        }
        if self.kind != closure.kind {
            return Err(ClosureError::IntegrityMismatch(
                "receipt kind does not match closure".to_string(),
            ));
        }
        if self.payload_sha256 != closure.payload_sha256 {
            return Err(ClosureError::IntegrityMismatch(
                "receipt payload_sha256 does not match closure".to_string(),
            ));
        }
        if self.source_namespace != closure.source_namespace {
            return Err(ClosureError::IntegrityMismatch(
                "receipt source_namespace does not match closure".to_string(),
            ));
        }
        validate_nonempty_canonical(&self.target_namespace, "target_namespace")?;
        validate_nonempty_canonical(&self.actor, "actor")?;
        validate_nonempty_canonical(&self.persistence_key, "persistence_key")?;
        let binding = self.binding();
        binding.validate()?;
        let expected_digest = Self::compute_digest(
            &binding,
            &self.actor,
            self.audit_event_id,
            self.audit_signature_id,
            self.audit_timestamp,
            &self.persistence_key,
        )?;
        if expected_digest != self.receipt_digest {
            return Err(ClosureError::IntegrityMismatch(
                "promotion receipt digest mismatch".to_string(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_input(deps: Vec<ArtifactClosureId>) -> ArtifactClosureInput {
        ArtifactClosureInput {
            kind: ArtifactKind::Model,
            source_namespace: "research-ns".to_string(),
            source_artifact_id: "model-ridge-v1".to_string(),
            source_batch_id: Some(WarehouseBatchId::parse("1".repeat(64)).expect("valid batch id")),
            dependency_ids: deps,
            recipe_canonical_json: r#"{"estimator":"ridge","alpha":1.0}"#.to_string(),
            preprocessing_params_json: r#"{"winsorize":0.01,"zscore":true}"#.to_string(),
            code_git_hash: "abcdef1234567890".to_string(),
            created_at_micros: 1_700_000_000_000_000,
            payload: b"frozen-model-weights-v1".to_vec(),
        }
    }

    #[test]
    fn closure_seal_verify_and_json_roundtrip() {
        let dep_a = ArtifactClosureId::parse("0".repeat(64)).expect("dep_a");
        let dep_b = ArtifactClosureId::parse("a".repeat(64)).expect("dep_b");
        let closure = ArtifactClosure::seal(sample_input(vec![dep_a, dep_b])).expect("seal");
        assert_eq!(closure.format_version, ARTIFACT_CLOSURE_FORMAT_VERSION);
        assert_eq!(closure.payload_bytes, 23);
        closure.verify_integrity().expect("verify");

        let json = serde_json::to_vec(&closure).expect("serialize");
        let decoded: ArtifactClosure = serde_json::from_slice(&json).expect("deserialize");
        assert_eq!(decoded, closure);
        decoded.verify_integrity().expect("verify decoded");
    }

    #[test]
    fn closure_detects_tampering_on_recipe_preprocessing_payload_and_deps() {
        let dep_a = ArtifactClosureId::parse("1".repeat(64)).expect("dep_a");
        let dep_b = ArtifactClosureId::parse("2".repeat(64)).expect("dep_b");
        let base = ArtifactClosure::seal(sample_input(vec![dep_a, dep_b])).expect("seal");

        let mut bad_recipe = base.clone();
        bad_recipe.recipe_canonical_json = r#"{"estimator":"ridge","alpha":2.0}"#.to_string();
        assert!(matches!(
            bad_recipe.verify_integrity(),
            Err(ClosureError::IntegrityMismatch(_))
        ));

        let mut bad_preproc = base.clone();
        bad_preproc.preprocessing_params_json = r#"{"winsorize":0.05,"zscore":true}"#.to_string();
        assert!(matches!(
            bad_preproc.verify_integrity(),
            Err(ClosureError::IntegrityMismatch(_))
        ));

        let mut bad_payload = base.clone();
        bad_payload.payload[0] ^= 0xff;
        assert!(matches!(
            bad_payload.verify_integrity(),
            Err(ClosureError::IntegrityMismatch(_))
        ));

        let mut bad_deps = base.clone();
        bad_deps.dependency_ids.pop();
        assert!(matches!(
            bad_deps.verify_integrity(),
            Err(ClosureError::IntegrityMismatch(_))
        ));
    }

    #[test]
    fn closure_rejects_unsorted_or_duplicate_dependencies() {
        let dep_a = ArtifactClosureId::parse("1".repeat(64)).expect("dep_a");
        let dep_b = ArtifactClosureId::parse("2".repeat(64)).expect("dep_b");

        assert!(matches!(
            ArtifactClosure::seal(sample_input(vec![dep_b.clone(), dep_a.clone()])),
            Err(ClosureError::InvalidDependencyOrder(_))
        ));
        assert!(matches!(
            ArtifactClosure::seal(sample_input(vec![dep_a.clone(), dep_a])),
            Err(ClosureError::InvalidDependencyOrder(_))
        ));
    }

    #[test]
    fn materialized_cache_hint_does_not_change_closure_id() {
        let sealed = ArtifactClosure::seal(sample_input(vec![])).expect("seal");
        let with_hint = sealed
            .clone()
            .with_materialized_cache_hint(Some("cache/tables/factor_panel_v1.parquet".into()));
        let with_other_hint = sealed
            .clone()
            .with_materialized_cache_hint(Some("cache/other/location.parquet".into()));

        assert_eq!(sealed.id, with_hint.id);
        assert_eq!(sealed.id, with_other_hint.id);
        with_hint.verify_integrity().expect("verify with hint");
        with_other_hint
            .verify_integrity()
            .expect("verify with other hint");
    }

    #[test]
    fn promotion_receipt_roundtrip_and_tamper_detection() {
        let closure = ArtifactClosure::seal(sample_input(vec![])).expect("seal");
        let binding = PromotionBinding {
            closure_id: closure.id.clone(),
            kind: closure.kind,
            payload_sha256: closure.payload_sha256.clone(),
            source_namespace: closure.source_namespace.clone(),
            target_namespace: "prod-ns".to_string(),
            approval: Some(ApprovalId::new(42)),
        };
        let receipt = PromotionReceipt::derive(
            &binding,
            "release-bot",
            7,
            7,
            1_700_000_000,
            format!("artifact-closure/v1/{}", closure.id),
        )
        .expect("derive receipt");
        receipt.verify(&closure).expect("verify receipt");

        let mut forged = receipt.clone();
        forged.audit_signature_id = 999;
        assert!(matches!(
            forged.verify(&closure),
            Err(ClosureError::IntegrityMismatch(_))
        ));
    }

    #[test]
    fn warehouse_mode_read_only_flag() {
        assert!(!WarehouseMode::ResearchRw.is_read_only());
        assert!(WarehouseMode::ProductionRo.is_read_only());
    }
}
