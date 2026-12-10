//! Declarative expression compiler and evaluator: checked AST -> DAG with CSE,
//! warmup inference, 35-limb exact summation, and rolling/cross-sectional kernels.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]

pub mod ast;
pub(crate) mod calendar_resample;
pub mod checked;
pub mod cs;
pub mod deps;
pub mod error;
pub mod eval;
pub(crate) mod ewm;
mod exact;
pub mod factor_warehouse;
pub mod fast_rolling;
mod group_stats;
pub mod kernels;
pub(crate) mod microstructure;
pub(crate) mod ols_qr;
pub mod operator;
pub mod parser;
pub(crate) mod peer_graph;
pub mod qcut;
pub mod registry;
mod regression_cs;
mod regression_exact;
pub(crate) mod tail_econ;

pub use ast::{Expr, FactorKey, GroupKeyDecl, Literal, ValueType, VecReduceOp};
pub use checked::{CheckedExpr, ExprStructuralStats, OperatorConstructionClosureEntry};
pub use cs::CsPipelineDecl;
pub use deps::{Dependency, DependencyGraph, DependencyKind};
pub use error::{FactorError, FactorVersion, ReferenceKind, RevisionReason};
pub use eval::{CheckedInputRequirement, EvalEngine, ExprInput, FactorValue, PreparedEvalRequest};
pub use factor_warehouse::{
    CheckedFactorReleaseInput, CheckedFactorReservationInput, FactorAliasProjection,
    FactorCandidate, FactorDefinition, FactorDependencyRole, FactorRelease,
    FactorReleaseDependency, FactorReleaseInput, FactorRevisionChain, FactorRevisionEntry,
    FactorUseScope, NamedUniverseSelectionSemantics, OperatorContractFingerprint,
    UniverseSelectionDecl, project_candidate_aliases,
};
pub use operator::{
    AllMissing, ArgSpec, BoundarySemantics, ConstructionArg, ConstructionArgRole,
    ConstructionDomain, DomainSemantics, EmptyInput, NegativeValue, OperatorCapability,
    OperatorContract, OperatorDep, OperatorDepKind, OperatorDescriptor, OperatorId,
    OperatorRegistry, OperatorSyntax, OperatorVersion, OutputSpec, RankSemantics, RankStability,
    TieRule, ValueDomain, WindowFill, ZeroDivision,
};
pub use parser::{parse_checked_expression, parse_checked_program};
pub use qcut::{
    FactorFormationPolicy, FactorWeightMatrix, FactorWeightSubject, QcutFormationState,
    QcutLabelId, QcutLabels, QcutRankMethod, QcutRule, factor_qcut_labels_from_panel,
    factor_weight_matrix, lag_factor_panel_once, signed_top_bottom_weights,
};
pub use registry::{
    CheckedFactorContract, CollinearPeer, CollinearVerdict, CollinearityReport,
    CommittedAdmissionEvidence, CommittedAdmissionInput, CommittedFactorAdmissionEvidence,
    CommittedMaintenanceEvidence, CommittedMaintenanceInput, CommittedMaintenanceTransition,
    CoverageDecl, ExprRegistryHandle, FactorAdmissionEvidence, FactorContract, FactorRegistry,
    FactorReservation, GateEvidence, MarketParams, MarketParamsDecl, Premise, PremiseDecl,
    ScopedFactorHandle,
};

#[cfg(test)]
mod test_evidence {
    pub(crate) fn load_evidence_bytes(rel: &str) -> Vec<u8> {
        let root = std::env::var("ALFARS_EXPR_EVIDENCE_ROOT")
            .expect("set ALFARS_EXPR_EVIDENCE_ROOT to run external evidence replay tests");
        std::fs::read(std::path::Path::new(&root).join(rel))
            .unwrap_or_else(|e| panic!("failed to read external evidence fixture {rel}: {e}"))
    }
}
#[cfg(test)]
pub(crate) use test_evidence::load_evidence_bytes;

#[cfg(test)]
mod property_tests;
#[cfg(test)]
mod tests;
