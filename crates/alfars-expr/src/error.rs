//! Unified error type for the expression module (expr-surface §1.8).

use alfars_core::time::{Frequency, TradingDate};

use super::version::{FactorVersion, GoldenDiffReport};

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
    GoldenDrift {
        report: GoldenDiffReport,
    },
    Lookup {
        kind: ReferenceKind,
        key: String,
    },
    FrequencyGuardrail {
        from: Frequency,
        to: Frequency,
    },
    Storage {
        reason: String,
    },
}

impl From<alfars_contracts::domain_ids::expr::FactorIdError> for FactorError {
    fn from(error: alfars_contracts::domain_ids::expr::FactorIdError) -> Self {
        Self::ContractViolation {
            detail: error.detail,
        }
    }
}
