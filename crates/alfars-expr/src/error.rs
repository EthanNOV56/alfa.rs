//! Unified error type and leaf revision value types for the expression module
//! (expr-surface §1.8; ADR-010 zero-internal-dep leaf).

use alfars_core::time::{Frequency, TradingDate};

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum RevisionReason {
    Initial,
    ImplementationChange,
    UpstreamDataChange,
    ParameterChange,
    MarketReparameterized,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FactorVersion {
    pub seq: usize,
    pub reason: RevisionReason,
    pub supersedes: Option<Box<FactorVersion>>,
}

impl FactorVersion {
    #[cfg(test)]
    pub fn new(seq: usize, reason: RevisionReason) -> Self {
        Self {
            seq,
            reason,
            supersedes: None,
        }
    }
}

/// Reference kinds for `FactorError::Lookup`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReferenceKind {
    Operator,
    Factor,
    Contract,
}

/// Unified error type for every `Result` in the expression module.
#[derive(Debug, Clone, PartialEq)]
pub enum FactorError {
    Parse {
        source: String,
    },
    UnknownOperator {
        name: String,
    },
    ContractViolation {
        detail: String,
    },
    GateRejected {
        reason: String,
    },
    Numerical {
        detail: String,
    },
    ResourceLimit {
        detail: String,
    },
    InsufficientFormation {
        date: TradingDate,
        required_bins: usize,
        occupied_bins: usize,
    },
    NeverFormed {
        date: TradingDate,
        required_bins: usize,
        occupied_bins: usize,
    },
    NoLookahead {
        at: TradingDate,
    },
    VersionConflict {
        have: FactorVersion,
        want: FactorVersion,
    },
    Lookup {
        kind: ReferenceKind,
        key: String,
    },
    FrequencyGuardrail {
        from: Frequency,
        to: Frequency,
    },
}

impl From<alfars_contracts::domain_ids::expr::FactorIdError> for FactorError {
    fn from(error: alfars_contracts::domain_ids::expr::FactorIdError) -> Self {
        Self::ContractViolation {
            detail: error.detail,
        }
    }
}

/// Compute canonical lowercase 64-char SHA-256 hex via L0a `alfars-core`.
pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    let mut sink = alfars_core::codec::canonical_json::Sha256Sink::new();
    let _ = std::io::Write::write_all(&mut sink, bytes);
    let (_, digest) = sink.finish();
    alfars_core::ids::Sha256Hex::<()>::from_bytes(digest).into_inner()
}
