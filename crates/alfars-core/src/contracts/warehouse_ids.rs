//! Shared Factor Warehouse identity contracts (`WarehouseIdError`, SHA-256 hex
//! newtypes, and canonical content/value/namespace derivation inputs).
//!
//! Pure L0 definitions so L2 (`alfars-strat`), L3 (`alfars-warehouse`,
//! `alfars-lab`, `alfars-mine`), and L4 (`alfars-py`) share exact storage
//! identity contracts without pulling `alfars-persistence` or DataFusion into
//! lower layers.

use std::fmt;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WarehouseIdError {
    Integrity(String),
    LimitExceeded(String),
}

impl fmt::Display for WarehouseIdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Integrity(reason) => write!(f, "factor warehouse integrity error: {reason}"),
            Self::LimitExceeded(reason) => write!(f, "factor warehouse limit exceeded: {reason}"),
        }
    }
}

impl std::error::Error for WarehouseIdError {}

fn integrity(reason: impl Into<String>) -> WarehouseIdError {
    WarehouseIdError::Integrity(reason.into())
}

fn validate_sha256_hex(value: &str, name: &str) -> Result<(), WarehouseIdError> {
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

fn validate_nonempty_canonical(value: &str, name: &str) -> Result<(), WarehouseIdError> {
    if value.is_empty() || value.trim() != value || value.contains('\0') {
        return Err(integrity(format!(
            "{name} must be nonempty canonical UTF-8"
        )));
    }
    Ok(())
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

struct Canonical {
    hash: Sha256,
}

impl Canonical {
    fn domain(domain: &[u8]) -> Self {
        let mut hash = Sha256::new();
        hash.update(domain);
        Self { hash }
    }

    fn u8(&mut self, value: u8) {
        self.hash.update([value]);
    }

    fn u64(&mut self, value: u64) {
        self.hash.update(value.to_be_bytes());
    }

    fn len(&mut self, value: usize) -> Result<(), WarehouseIdError> {
        let value = u64::try_from(value)
            .map_err(|_| WarehouseIdError::LimitExceeded("length exceeds u64".to_string()))?;
        self.u64(value);
        Ok(())
    }

    fn bytes(&mut self, value: &[u8]) -> Result<(), WarehouseIdError> {
        self.len(value.len())?;
        self.hash.update(value);
        Ok(())
    }

    fn string(&mut self, value: &str) -> Result<(), WarehouseIdError> {
        self.bytes(value.as_bytes())
    }

    fn finish(self) -> [u8; 32] {
        self.hash.finalize().into()
    }
}

macro_rules! warehouse_id {
    ($name:ident) => {
        warehouse_id!(@common $name);

        impl $name {
            pub fn from_digest(digest: [u8; 32]) -> Self {
                Self(hex_digest(digest))
            }
        }
    };
    (foreign $name:ident) => {
        warehouse_id!(@common $name);
    };
    (@common $name:ident) => {
        #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(String);

        impl $name {
            pub fn as_str(&self) -> &str {
                &self.0
            }

            pub fn heap_capacity(&self) -> usize {
                self.0.capacity()
            }

            pub fn parse(value: impl Into<String>) -> Result<Self, WarehouseIdError> {
                let value = value.into();
                validate_sha256_hex(&value, stringify!($name))?;
                Ok(Self(value))
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }

        impl Serialize for $name {
            fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
            where
                S: Serializer,
            {
                serializer.serialize_str(&self.0)
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
            where
                D: Deserializer<'de>,
            {
                let value = crate::resource::deserialize_string(deserializer)?;
                Self::parse(value).map_err(serde::de::Error::custom)
            }
        }
    };
}

warehouse_id!(foreign WarehouseForeignId);
warehouse_id!(FactorValueId);
warehouse_id!(FactorValueContentId);
warehouse_id!(PerformanceSnapshotId);
warehouse_id!(WarehouseArtifactId);
warehouse_id!(WarehouseBatchId);
warehouse_id!(NamespaceHeadKey);
warehouse_id!(WarehouseDependencyEdgeId);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CanonicalMissingReason {
    Missing,
    NotTradable,
    Zero,
    NotInUniverse,
}

impl CanonicalMissingReason {
    fn tag(self) -> u8 {
        match self {
            Self::Missing => 1,
            Self::NotTradable => 2,
            Self::Zero => 3,
            Self::NotInUniverse => 4,
        }
    }
}

/// Owner-validated factor values projected into the exact warehouse content
/// identity. Stable panel bytes include axes and complete PIT lineage.
pub struct CanonicalFactorValueInput<'a> {
    pub value_semantics_fingerprint: &'a str,
    pub stable_panel_version: &'a [u8],
    pub quality_evidence: &'a [u8],
    pub values: &'a [Option<f64>],
    pub missing: &'a [Option<CanonicalMissingReason>],
}

impl FactorValueContentId {
    pub fn derive(input: &CanonicalFactorValueInput<'_>) -> Result<Self, WarehouseIdError> {
        validate_nonempty_canonical(
            input.value_semantics_fingerprint,
            "value semantics fingerprint",
        )?;
        if input.stable_panel_version.is_empty() {
            return Err(integrity("stable panel version bytes are empty"));
        }
        if input.quality_evidence.is_empty() {
            return Err(integrity("quality evidence bytes are empty"));
        }
        if input.values.is_empty() || input.values.len() != input.missing.len() {
            return Err(integrity(
                "factor values and missing-reason plane must have equal nonzero length",
            ));
        }

        let mut canonical = Canonical::domain(b"alfars.factor-value-content\0");
        canonical.string(input.value_semantics_fingerprint)?;
        canonical.bytes(input.stable_panel_version)?;
        canonical.bytes(input.quality_evidence)?;
        canonical.len(input.values.len())?;
        for (value, missing) in input.values.iter().zip(input.missing) {
            match (value, missing) {
                (Some(value), None) if value.is_finite() => {
                    canonical.u8(0);
                    canonical.u64(value.to_bits());
                }
                (Some(value), Some(reason)) if value.is_nan() => {
                    canonical.u8(reason.tag());
                }
                (None, Some(reason)) => {
                    canonical.u8(reason.tag());
                }
                (Some(value), _) if value.is_infinite() => {
                    return Err(integrity("infinite factor value is not canonical"));
                }
                (Some(_), Some(_)) => {
                    return Err(integrity(
                        "finite present factor value cannot carry a missing reason",
                    ));
                }
                (Some(_), None) => {
                    return Err(integrity(
                        "NaN factor value requires exactly one owner missing reason",
                    ));
                }
                (None, None) => {
                    return Err(integrity(
                        "missing factor cell requires exactly one owner missing reason",
                    ));
                }
            }
        }
        Ok(Self::from_digest(canonical.finish()))
    }
}

impl FactorValueId {
    pub fn derive(
        release_id: &WarehouseForeignId,
        content_id: &FactorValueContentId,
        evaluation_config: &[u8],
        revision_chain: &[u8],
        build_identity: &[u8],
    ) -> Result<Self, WarehouseIdError> {
        for (name, bytes) in [
            ("evaluation config", evaluation_config),
            ("revision chain", revision_chain),
            ("build identity", build_identity),
        ] {
            if bytes.is_empty() {
                return Err(integrity(format!("{name} bytes are empty")));
            }
        }
        let mut canonical = Canonical::domain(b"alfars.factor-value\0");
        canonical.string(release_id.as_str())?;
        canonical.string(content_id.as_str())?;
        canonical.bytes(evaluation_config)?;
        canonical.bytes(revision_chain)?;
        canonical.bytes(build_identity)?;
        Ok(Self::from_digest(canonical.finish()))
    }
}

impl NamespaceHeadKey {
    pub fn derive(namespace: &str) -> Result<Self, WarehouseIdError> {
        validate_nonempty_canonical(namespace, "research namespace")?;
        let mut canonical = Canonical::domain(b"alfars.namespace-head-key\0");
        canonical.string(namespace)?;
        Ok(Self::from_digest(canonical.finish()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warehouse_ids_parse_and_serde_roundtrip() {
        let valid = "0123456789abcdef".repeat(4);
        let id = FactorValueId::parse(valid.clone()).expect("valid sha256");
        assert_eq!(id.as_str(), valid);
        assert_eq!(id.to_string(), valid);

        let encoded = serde_json::to_string(&id).expect("serialize");
        assert_eq!(encoded, format!("\"{valid}\""));
        let decoded: FactorValueId = serde_json::from_str(&encoded).expect("deserialize");
        assert_eq!(decoded, id);

        let foreign = WarehouseForeignId::parse(valid.clone()).expect("foreign id");
        assert_eq!(foreign.as_str(), valid);
    }

    #[test]
    fn warehouse_ids_reject_non_canonical_hex() {
        assert!(WarehouseBatchId::parse("a".repeat(63)).is_err());
        assert!(WarehouseBatchId::parse("a".repeat(65)).is_err());
        assert!(WarehouseBatchId::parse("A".repeat(64)).is_err());
        assert!(WarehouseBatchId::parse("g".repeat(64)).is_err());

        let bad_json = format!("\"{}\"", "A".repeat(64));
        assert!(serde_json::from_str::<WarehouseArtifactId>(&bad_json).is_err());
    }

    #[test]
    fn namespace_head_key_and_content_id_derive_deterministically() {
        let k1 = NamespaceHeadKey::derive("research/default").expect("derive key");
        let k2 = NamespaceHeadKey::derive("research/default").expect("derive key");
        assert_eq!(k1, k2);
        assert_eq!(k1.as_str().len(), 64);
        assert!(NamespaceHeadKey::derive("  padded  ").is_err());
        assert!(NamespaceHeadKey::derive("").is_err());

        let values = [Some(1.5), None, Some(f64::NAN)];
        let missing = [
            None,
            Some(CanonicalMissingReason::NotInUniverse),
            Some(CanonicalMissingReason::Missing),
        ];
        let input = CanonicalFactorValueInput {
            value_semantics_fingerprint: "sem-v1",
            stable_panel_version: b"panel-v1",
            quality_evidence: b"qual-v1",
            values: &values,
            missing: &missing,
        };
        let c1 = FactorValueContentId::derive(&input).expect("content id");
        let c2 = FactorValueContentId::derive(&input).expect("content id");
        assert_eq!(c1, c2);

        let rel = WarehouseForeignId::parse("b".repeat(64)).expect("release id");
        let v1 = FactorValueId::derive(&rel, &c1, b"eval", b"rev", b"build").expect("value id");
        let v2 = FactorValueId::derive(&rel, &c2, b"eval", b"rev", b"build").expect("value id");
        assert_eq!(v1, v2);
    }
}
