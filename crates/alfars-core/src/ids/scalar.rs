//! Core workspace-wide scalar identity and dataset-version primitives.

use serde::{Deserialize, Serialize};

use crate::time::Timestamp;

/// Opaque multi-asset surrogate identifier allocated by the Security Master.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct InstrumentId(pub u64);

impl InstrumentId {
    #[must_use]
    pub const fn new(v: u64) -> Self {
        Self(v)
    }

    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Opaque data-source identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SourceId(pub u64);

impl SourceId {
    #[must_use]
    pub const fn new(v: u64) -> Self {
        Self(v)
    }

    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Opaque logical dataset handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DatasetHandle(pub u64);

impl DatasetHandle {
    #[must_use]
    pub const fn new(v: u64) -> Self {
        Self(v)
    }

    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Opaque physical storage handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct StorageHandle(pub u64);

impl StorageHandle {
    #[must_use]
    pub const fn new(v: u64) -> Self {
        Self(v)
    }

    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Persisted schema version (`major.minor`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SchemaVersion {
    pub major: u32,
    pub minor: u32,
}

impl SchemaVersion {
    #[must_use]
    pub const fn new(major: u32, minor: u32) -> Self {
        Self { major, minor }
    }
}

/// Lineage-linked dataset snapshot version.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DataVersion {
    pub dataset: DatasetHandle,
    pub schema: SchemaVersion,
    pub fingerprint: String,
    pub created_at: Timestamp,
    pub supersedes: Option<Box<DataVersion>>,
}

impl DataVersion {
    #[must_use]
    pub fn new(
        dataset: DatasetHandle,
        fingerprint: impl Into<String>,
        created_at: Timestamp,
    ) -> Self {
        Self {
            dataset,
            schema: SchemaVersion::new(1, 0),
            fingerprint: fingerprint.into(),
            created_at,
            supersedes: None,
        }
    }
}
