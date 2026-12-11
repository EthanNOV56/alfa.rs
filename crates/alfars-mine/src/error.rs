//! Native error domains for `alfars-mine` (pure internal leaf, zero internal deps).

use std::fmt;

use alfars_persistence::PersistenceError;

/// Native error domain for core deterministic mining, grammar admission,
/// panel evaluation, GP evolution, search finalization, and distributed tasks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MineError {
    /// Logical evaluation budget, AST complexity/allocation limit, or cache cap exceeded.
    BudgetExceeded,
    /// Distributed checkpoint failed canonical decode, version, digest, or payload match.
    CheckpointInvalid,
    /// Distributed discovery payload, phase alignment, or result contract validation failed.
    DistributedContractViolation,
    /// Internal invariant, expression parse/grammar, or serialization fault.
    Internal,
}

impl fmt::Display for MineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BudgetExceeded => f.write_str("mining budget or allocation limit exceeded"),
            Self::CheckpointInvalid => f.write_str("mining checkpoint is invalid"),
            Self::DistributedContractViolation => {
                f.write_str("distributed mining contract violation")
            }
            Self::Internal => f.write_str("internal mining error"),
        }
    }
}

impl std::error::Error for MineError {}

/// Runtime error domain for the External LLM v1 protocol (`llm`, serving `alfars-lab::scheduler`).
#[derive(Debug)]
pub enum ExternalRuntimeError {
    Invalid(&'static str),
    Resource(&'static str),
    Ambiguous(String),
    Persistence(PersistenceError),
}

impl fmt::Display for ExternalRuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(msg) | Self::Resource(msg) => f.write_str(msg),
            Self::Ambiguous(id) => {
                write!(f, "external request requires reconciliation: {id}")
            }
            Self::Persistence(err) => write!(f, "external request persistence error: {err}"),
        }
    }
}

impl std::error::Error for ExternalRuntimeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Persistence(err) => Some(err),
            _ => None,
        }
    }
}

impl From<PersistenceError> for ExternalRuntimeError {
    fn from(value: PersistenceError) -> Self {
        Self::Persistence(value)
    }
}

/// Runtime error domain for External LLM v2 named provider profiles (`provider`, serving `alfars-lab::local_mine`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProviderError {
    Invalid(&'static str),
    Resource(&'static str),
    Credential {
        profile: String,
        variable: String,
        detail: &'static str,
    },
    Persistence(String),
    Ambiguous(String),
}

impl fmt::Display for ProviderError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) | Self::Resource(message) => formatter.write_str(message),
            Self::Credential {
                profile,
                variable,
                detail,
            } => write!(
                formatter,
                "provider {profile}, credential variable {variable}: {detail}"
            ),
            Self::Persistence(message) => write!(formatter, "provider persistence: {message}"),
            Self::Ambiguous(key) => {
                write!(formatter, "provider request requires reconciliation: {key}")
            }
        }
    }
}

impl std::error::Error for ProviderError {}

impl ProviderError {
    /// Returns `true` iff a paid attempt is in an ambiguous in-flight state
    /// requiring operator reconciliation prior to any retry.
    #[must_use]
    pub fn requires_reconciliation(&self) -> bool {
        matches!(self, Self::Ambiguous(_))
    }
}
