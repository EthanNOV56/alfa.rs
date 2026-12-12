//! Warehouse format constants, canonical SHA-256 encoder, validation helpers,
//! and core measurement/checkpoint metric contracts.

use std::io::{self, Write};
use std::path::{Path, PathBuf};

use alfars_contracts::domain_ids::diag::{CohortId, FamilyPolicyId};
use alfars_contracts::domain_ids::warehouse::{
    FactorValueContentId, FactorValueId, NamespaceHeadKey, PerformanceSnapshotId,
    WarehouseArtifactId, WarehouseForeignId, WarehouseIdError,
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
