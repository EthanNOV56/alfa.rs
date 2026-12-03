//! Content addressing keys and build fingerprints (persistence-surface §1.2;
//! algo A-01 / A-03).

use alfars_core::temporal::Timestamp;
use sha2::{Digest, Sha256};

use super::error::PersistenceError;

/// Content-addressed key: 16 hex chars from SHA-256 over a canonical pre-image.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ContentKey(pub String);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct KeySpec {
    pub layer: String,
    pub pre_image: Vec<String>,
    pub schema: String,
}

impl KeySpec {
    pub fn new(
        layer: impl Into<String>,
        pre_image: Vec<String>,
        schema: impl Into<String>,
    ) -> Self {
        Self {
            layer: layer.into(),
            pre_image,
            schema: schema.into(),
        }
    }

    pub fn validate(&self) -> Result<(), PersistenceError> {
        if self.layer.is_empty() || self.schema.is_empty() {
            return Err(PersistenceError::KeyInvalid);
        }
        for part in &self.pre_image {
            if looks_date_carrying(part) {
                return Err(PersistenceError::KeyInvalid);
            }
        }
        Ok(())
    }
}

/// Reject pre-image entries that look date-carrying: 8+ consecutive digits or
/// yyyy-mm-dd / yyyy/mm/dd shapes. The key system must stay free of date
/// intervals and research-boundary values (I-03).
fn looks_date_carrying(s: &str) -> bool {
    let bytes = s.as_bytes();
    let mut digit_run = 0usize;
    for &b in bytes {
        if b.is_ascii_digit() {
            digit_run += 1;
            if digit_run >= 8 {
                return true;
            }
        } else {
            digit_run = 0;
        }
    }
    let b = bytes;
    let digits = |i: usize, n: usize| -> bool {
        i + n <= b.len() && b[i..i + n].iter().all(u8::is_ascii_digit)
    };
    for i in 0..b.len() {
        if digits(i, 4)
            && i + 5 < b.len()
            && (b[i + 4] == b'-' || b[i + 4] == b'/')
            && digits(i + 5, 2)
            && i + 8 < b.len()
            && (b[i + 7] == b'-' || b[i + 7] == b'/')
            && digits(i + 8, 2)
        {
            return true;
        }
    }
    false
}

impl ContentKey {
    /// Derive a content key from a validated key spec (algo A-01).
    pub fn derive(spec: &KeySpec) -> Result<Self, PersistenceError> {
        spec.validate()?;
        let mut canonical = String::from("layer=");
        canonical.push_str(&spec.layer);
        canonical.push('\0');
        canonical.push_str("schema=");
        canonical.push_str(&spec.schema);
        canonical.push('\0');
        for part in &spec.pre_image {
            canonical.push_str(part);
            canonical.push('\0');
        }
        let digest = Sha256::digest(canonical.as_bytes());
        let hex: String = digest.iter().take(8).map(|b| format!("{b:02x}")).collect();
        Ok(ContentKey(hex))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct BuildFingerprint {
    pub dependency_lock: String,
    pub toolchain: String,
    pub built_at: Timestamp,
    pub fingerprint: String,
}

impl BuildFingerprint {
    /// Fingerprint = SHA-256 over dependency_lock + toolchain (algo A-03).
    /// `built_at` is display/audit only and does not participate in the hash.
    pub fn compute(
        dependency_lock: impl Into<String>,
        toolchain: impl Into<String>,
        built_at: Timestamp,
    ) -> Self {
        let dependency_lock = dependency_lock.into();
        let toolchain = toolchain.into();
        let digest = Sha256::digest(format!("{dependency_lock}\0{toolchain}").as_bytes());
        let fingerprint: String = digest.iter().take(8).map(|b| format!("{b:02x}")).collect();
        Self {
            dependency_lock,
            toolchain,
            built_at,
            fingerprint,
        }
    }

    pub fn matches(&self, other: &BuildFingerprint) -> bool {
        self.fingerprint == other.fingerprint
    }
}

#[cfg(test)]
mod lane4_tests {
    use super::*;
    use alfars_core::temporal::Timestamp;

    #[test]
    fn build_fingerprint_verified_before_reuse() {
        let a = BuildFingerprint::compute("Cargo.lock-v1", "rustc-1.85", Timestamp(1));
        let b = BuildFingerprint::compute("Cargo.lock-v1", "rustc-1.85", Timestamp(999));
        // built_at must not participate in the hash: same lock + toolchain is
        // always reusable after a rebuild (algo A-03 / I-15).
        assert!(a.matches(&b));
        let c = BuildFingerprint::compute("Cargo.lock-v2", "rustc-1.85", Timestamp(1));
        assert!(!a.matches(&c));
    }

    #[test]
    fn persistence_multi_instance_isolated() {
        // I-10: layer is a mandatory key dimension — same pre-image under
        // different layers derives different keys and never cross-hits.
        let a =
            ContentKey::derive(&KeySpec::new("market-a", vec!["000001.SZ".into()], "v1")).unwrap();
        let b =
            ContentKey::derive(&KeySpec::new("market-b", vec!["000001.SZ".into()], "v1")).unwrap();
        assert_ne!(a, b);
    }
}
