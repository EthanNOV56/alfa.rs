//! First-class computed artifacts with mandatory exchange format
//! (persistence-surface §1.4; algo A-05).

use alfars_core::temporal::Timestamp;
use sha2::{Digest, Sha256};
use std::sync::{Arc, Mutex};

use super::error::PersistenceError;
use super::keys::{ContentKey, KeySpec};
use super::{PersistenceStore, StoreState};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArtifactKind {
    FactorValues,
    ReturnSeries,
    ModelArtifact,
    PortfolioSnapshot,
    Other,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ArtifactFormat {
    pub name: String,
    pub version: String,
    pub schema: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ComputedArtifact {
    pub artifact_id: String,
    pub kind: ArtifactKind,
    pub key: ContentKey,
    pub format: ArtifactFormat,
    pub fingerprint: String,
    pub source_id: String,
    pub size: u64,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ArtifactExport {
    pub artifact_id: String,
    pub format: ArtifactFormat,
    pub fingerprint: String,
    pub payload: Vec<u8>,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ArtifactImport {
    pub format: ArtifactFormat,
    pub fingerprint: String,
    pub expected_kind: ArtifactKind,
    pub payload: Vec<u8>,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ModelArtifactId(pub String);

pub struct ArtifactStore {
    state: Arc<Mutex<StoreState>>,
}

impl ArtifactStore {
    pub fn new(store: &PersistenceStore) -> Self {
        Self {
            state: Arc::clone(&store.state),
        }
    }

    pub fn put(&self, artifact: &ComputedArtifact, payload: &[u8]) -> Result<(), PersistenceError> {
        if artifact.fingerprint.is_empty() {
            return Err(PersistenceError::KeyInvalid);
        }
        let mut st = super::lock_store_state(&self.state)?;
        st.artifacts.insert(
            artifact.artifact_id.clone(),
            (artifact.clone(), payload.to_vec()),
        );
        Ok(())
    }

    pub fn get(&self, artifact_id: &str) -> Result<(ComputedArtifact, Vec<u8>), PersistenceError> {
        let st = super::lock_store_state(&self.state)?;
        st.artifacts
            .get(artifact_id)
            .cloned()
            .ok_or(PersistenceError::NotFound)
    }

    pub fn export(
        &self,
        artifact_id: &str,
        format: &ArtifactFormat,
    ) -> Result<ArtifactExport, PersistenceError> {
        if format.name.is_empty() || format.version.is_empty() {
            return Err(PersistenceError::KeyInvalid);
        }
        let st = super::lock_store_state(&self.state)?;
        let (artifact, payload) = st
            .artifacts
            .get(artifact_id)
            .ok_or(PersistenceError::NotFound)?;
        Ok(ArtifactExport {
            artifact_id: artifact.artifact_id.clone(),
            format: format.clone(),
            fingerprint: artifact.fingerprint.clone(),
            payload: payload.clone(),
            at: artifact.at,
        })
    }

    /// Import re-registers a fresh content key derived from the payload;
    /// raw file reads are never allowed (I-18).
    pub fn import(&self, import: &ArtifactImport) -> Result<ComputedArtifact, PersistenceError> {
        if import.format.name.is_empty()
            || import.format.version.is_empty()
            || import.fingerprint.is_empty()
        {
            return Err(PersistenceError::KeyInvalid);
        }
        let payload_hash: String = Sha256::digest(&import.payload)
            .iter()
            .take(8)
            .map(|b| format!("{b:02x}"))
            .collect();
        let key = ContentKey::derive(&KeySpec::new(
            "artifact",
            vec![payload_hash],
            import.format.version.clone(),
        ))?;
        let artifact = ComputedArtifact {
            artifact_id: format!(
                "import-{}",
                &import.fingerprint[..import.fingerprint.len().min(12)]
            ),
            kind: import.expected_kind,
            key,
            format: import.format.clone(),
            fingerprint: import.fingerprint.clone(),
            source_id: "import".into(),
            size: import.payload.len() as u64,
            at: import.at,
        };
        let mut st = super::lock_store_state(&self.state)?;
        st.artifacts.insert(
            artifact.artifact_id.clone(),
            (artifact.clone(), import.payload.clone()),
        );
        Ok(artifact)
    }
}

#[cfg(test)]
mod lane4_tests {
    use super::*;
    use alfars_core::ids::StorageHandle;
    use alfars_core::temporal::Timestamp;

    fn store() -> PersistenceStore {
        PersistenceStore::new(StorageHandle(1), "v1".into())
    }

    fn fmt() -> ArtifactFormat {
        ArtifactFormat {
            name: "parquet".into(),
            version: "1.0".into(),
            schema: None,
        }
    }

    fn art(id: &str) -> ComputedArtifact {
        ComputedArtifact {
            artifact_id: id.into(),
            kind: ArtifactKind::FactorValues,
            key: super::super::keys::ContentKey::derive(&super::super::keys::KeySpec::new(
                "artifact",
                vec![id.into()],
                "v1",
            ))
            .unwrap(),
            format: fmt(),
            fingerprint: "fp-1".into(),
            source_id: "src".into(),
            size: 0,
            at: Timestamp(1),
        }
    }

    #[test]
    fn artifact_roundtrip_bitwise() {
        let s = store();
        let as_ = ArtifactStore::new(&s);
        let payload = b"artifact-bytes";
        let mut a = art("a1");
        a.size = payload.len() as u64;
        as_.put(&a, payload).unwrap();
        let (got, bytes) = as_.get("a1").unwrap();
        assert_eq!(got.artifact_id, "a1");
        assert_eq!(bytes, payload);
    }

    #[test]
    fn artifact_exchange_format_mandatory() {
        let s = store();
        let as_ = ArtifactStore::new(&s);
        let mut a = art("a2");
        a.size = 3;
        as_.put(&a, b"abc").unwrap();
        let bad = ArtifactFormat {
            name: String::new(),
            version: "1".into(),
            schema: None,
        };
        assert_eq!(as_.export("a2", &bad), Err(PersistenceError::KeyInvalid));
        let export = as_.export("a2", &fmt()).unwrap();
        assert_eq!(export.payload, b"abc");
        let import = ArtifactImport {
            format: fmt(),
            fingerprint: "fp-import".into(),
            expected_kind: ArtifactKind::FactorValues,
            payload: b"xyz".to_vec(),
            at: Timestamp(2),
        };
        let imported = as_.import(&import).unwrap();
        assert_eq!(imported.format.version, "1.0");
        let (got, bytes) = as_.get(&imported.artifact_id).unwrap();
        assert_eq!(bytes, b"xyz");
        assert_eq!(got.kind, ArtifactKind::FactorValues);
    }
}
