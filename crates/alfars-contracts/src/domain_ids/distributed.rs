//! Shared distributed research identity types and error codes.

use std::fmt;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DistributedResearchErrorCode {
    InvalidRequest,
    UnsupportedVersion,
    UnsupportedCapability,
    AuthenticationFailed,
    ScopeMismatch,
    NotFound,
    Integrity,
    ResourceLimit,
    AuthorityBusy,
    AuthorityBindingMismatch,
    CoordinatorUnavailable,
    LeaseExpired,
    StaleSession,
    StaleGeneration,
    StaleFence,
    InvalidResult,
    NondeterministicResult,
    Conflict,
    Internal,
}

impl DistributedResearchErrorCode {
    /// Returns the wire-canonical `snake_case` string matching `#[serde(rename_all = "snake_case")]`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidRequest => "invalid_request",
            Self::UnsupportedVersion => "unsupported_version",
            Self::UnsupportedCapability => "unsupported_capability",
            Self::AuthenticationFailed => "authentication_failed",
            Self::ScopeMismatch => "scope_mismatch",
            Self::NotFound => "not_found",
            Self::Integrity => "integrity",
            Self::ResourceLimit => "resource_limit",
            Self::AuthorityBusy => "authority_busy",
            Self::AuthorityBindingMismatch => "authority_binding_mismatch",
            Self::CoordinatorUnavailable => "coordinator_unavailable",
            Self::LeaseExpired => "lease_expired",
            Self::StaleSession => "stale_session",
            Self::StaleGeneration => "stale_generation",
            Self::StaleFence => "stale_fence",
            Self::InvalidResult => "invalid_result",
            Self::NondeterministicResult => "nondeterministic_result",
            Self::Conflict => "conflict",
            Self::Internal => "internal",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DistributedIdError {
    pub code: DistributedResearchErrorCode,
    pub detail: String,
}

impl fmt::Display for DistributedIdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.detail)
    }
}

impl std::error::Error for DistributedIdError {}

use alfars_core::ids::Sha256Hex;

macro_rules! distributed_id {
    ($name:ident, $tag:ident, $label:literal) => {
        struct $tag;

        #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(Sha256Hex<$tag>);

        impl $name {
            pub fn parse(value: impl Into<String>) -> Result<Self, DistributedIdError> {
                Sha256Hex::parse(value)
                    .map(Self)
                    .map_err(|_| DistributedIdError {
                        code: DistributedResearchErrorCode::InvalidRequest,
                        detail: concat!($label, " must be lowercase SHA-256").into(),
                    })
            }

            #[must_use]
            pub fn as_str(&self) -> &str {
                self.0.as_str()
            }

            #[must_use]
            pub fn from_digest(digest: [u8; 32]) -> Self {
                Self(Sha256Hex::from_bytes(digest))
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(self.as_str())
            }
        }
    };
}

distributed_id!(MiningWaveSpecId, MiningWaveSpecTag, "mining wave spec id");
distributed_id!(MiningWaveId, MiningWaveTag, "mining wave id");
distributed_id!(ResearchTaskId, ResearchTaskTag, "research task id");
distributed_id!(ResearchWorkerId, ResearchWorkerTag, "research worker id");
distributed_id!(
    ResearchWorkerSessionId,
    ResearchWorkerSessionTag,
    "research worker session id"
);
distributed_id!(
    ResearchTaskCheckpointId,
    ResearchTaskCheckpointTag,
    "research task checkpoint id"
);
distributed_id!(
    ResearchTaskReceiptId,
    ResearchTaskReceiptTag,
    "research task receipt id"
);
distributed_id!(
    ResearchCoordinatorAuthorityId,
    ResearchCoordinatorAuthorityTag,
    "research coordinator authority id"
);
distributed_id!(
    ResearchCoordinatorJournalId,
    ResearchCoordinatorJournalTag,
    "research coordinator journal id"
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distributed_ids_compose_sha256_hex_and_preserve_domain_errors() {
        let id = MiningWaveId::from_digest([0xab; 32]);
        assert_eq!(id.as_str(), "ab".repeat(32));
        let encoded = serde_json::to_string(&id).expect("serialize");
        assert_eq!(encoded, format!("\"{}\"", "ab".repeat(32)));
        let decoded: MiningWaveId = serde_json::from_str(&encoded).expect("deserialize");
        assert_eq!(decoded, id);

        let err = ResearchTaskId::parse("AB".repeat(32)).expect_err("uppercase rejected");
        assert_eq!(err.code, DistributedResearchErrorCode::InvalidRequest);
        assert!(
            serde_json::from_str::<ResearchTaskId>(&format!("\"{}\"", "AB".repeat(32))).is_err()
        );
        let authority = ResearchCoordinatorAuthorityId::from_digest([0x11; 32]);
        assert_eq!(authority.as_str(), "11".repeat(32));
        let journal = ResearchCoordinatorJournalId::parse("22".repeat(32)).expect("valid journal");
        assert_eq!(journal.as_str(), "22".repeat(32));
        assert!(ResearchCoordinatorAuthorityId::parse("ZZ".repeat(32)).is_err());
        assert!(ResearchCoordinatorJournalId::parse("short").is_err());
    }

    #[test]
    fn distributed_error_code_as_str_matches_serde_wire_values() {
        let all = [
            DistributedResearchErrorCode::InvalidRequest,
            DistributedResearchErrorCode::UnsupportedVersion,
            DistributedResearchErrorCode::UnsupportedCapability,
            DistributedResearchErrorCode::AuthenticationFailed,
            DistributedResearchErrorCode::ScopeMismatch,
            DistributedResearchErrorCode::NotFound,
            DistributedResearchErrorCode::Integrity,
            DistributedResearchErrorCode::ResourceLimit,
            DistributedResearchErrorCode::AuthorityBusy,
            DistributedResearchErrorCode::AuthorityBindingMismatch,
            DistributedResearchErrorCode::CoordinatorUnavailable,
            DistributedResearchErrorCode::LeaseExpired,
            DistributedResearchErrorCode::StaleSession,
            DistributedResearchErrorCode::StaleGeneration,
            DistributedResearchErrorCode::StaleFence,
            DistributedResearchErrorCode::InvalidResult,
            DistributedResearchErrorCode::NondeterministicResult,
            DistributedResearchErrorCode::Conflict,
            DistributedResearchErrorCode::Internal,
        ];
        for code in all {
            let wire = serde_json::to_string(&code).expect("serialize error code");
            assert_eq!(wire, format!("\"{}\"", code.as_str()));
            let roundtrip: DistributedResearchErrorCode =
                serde_json::from_str(&wire).expect("deserialize error code");
            assert_eq!(roundtrip, code);
        }
        assert_eq!(
            DistributedResearchErrorCode::NondeterministicResult.as_str(),
            "nondeterministic_result"
        );
        assert_eq!(
            DistributedResearchErrorCode::AuthorityBusy.as_str(),
            "authority_busy"
        );
    }
}
