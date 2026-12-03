//! Declarative expression compiler and evaluator: checked AST -> DAG with CSE,
//! warmup inference, 35-limb exact summation, and rolling/cross-sectional kernels.

// Note: inherits `[workspace.lints.rust] unsafe_code = "deny"` (cannot use
// `forbid` because `ndarray::s![]` macro expands with `#[allow(unsafe_code)]`).
#![cfg_attr(not(test), deny(clippy::unwrap_used))]

pub mod ast;
mod bulk;
pub(crate) mod calendar_resample;
pub mod checked;
mod corpus;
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
pub mod mine;
pub(crate) mod ols_qr;
pub mod operator;
pub mod parser;
pub(crate) mod peer_graph;
pub mod qcut;
pub mod registry;
mod regression_cs;
mod regression_exact;
pub(crate) mod tail_econ;
pub mod version;

pub use ast::{Expr, FactorKey, GroupKeyDecl, Literal, ValueType, VecReduceOp};
#[doc(hidden)]
pub use bulk::run_expr_bulk_compare;
pub use checked::{
    CheckedExpr, ExprBuilder, ExprDraftId, ExprStructuralStats, OperatorConstructionClosureEntry,
};
#[doc(hidden)]
pub use corpus::run_expr_corpus_diagnostic;
pub use cs::{CsCtx, CsPipeline, CsPipelineDecl};
pub use deps::{ChangeKind, Dependency, DependencyGraph, DependencyKind, UpstreamChange};
pub use error::{FactorError, ReferenceKind};
pub use eval::{
    CheckedInputRequirement, DebugSnapshot, EvalEngine, EvalRequest, ExprInput, FactorStream,
    FactorValue, PreparedEvalRequest, SnapshotStage,
};
pub use factor_warehouse::{
    CheckedFactorReleaseInput, CheckedFactorReservationInput, FactorCandidate, FactorCandidateId,
    FactorDefinition, FactorDefinitionId, FactorDependencyRole, FactorEvaluationId, FactorRelease,
    FactorReleaseDependency, FactorReleaseId, FactorReleaseInput, FactorResearchScopeId,
    FactorReservationInput, FactorRevisionChain, FactorRevisionEntry, FactorUseScope,
    NamedUniverseSelectionSemantics, OperatorContractFingerprint, UniverseSelectionDecl,
};
pub use factor_warehouse::{FactorAliasProjection, project_candidate_aliases};
pub use mine::MineLanding;
pub use operator::{
    AllMissing, ArgSpec, BoundarySemantics, ConstructionArg, ConstructionArgRole,
    ConstructionDomain, DomainSemantics, EmptyInput, NegativeValue, OperatorCapability,
    OperatorContract, OperatorDep, OperatorDepKind, OperatorDescriptor, OperatorId,
    OperatorRegistry, OperatorSyntax, OperatorVersion, OutputSpec, PreflightBoundary,
    PreflightProbe, PreflightReport, RankSemantics, RankStability, TieRule, ValueDomain,
    WindowFill, ZeroDivision,
};
// CR-100 batch one deliberately retains these deprecated raw-parser shims for
// external 0.5.x callers; repository production code uses the checked entrypoints.
#[allow(deprecated)]
pub use parser::{
    parse_checked_expression, parse_checked_program, parse_expression, parse_program,
};
pub use qcut::lag_factor_panel_once;
pub use qcut::{
    FactorDirection, FactorFormationPolicy, FactorWeightMatrix, FactorWeightSubject,
    QcutFormationState, QcutLabelId, QcutLabels, QcutRankMethod, QcutRule, factor_qcut_labels,
    factor_qcut_labels_from_panel, factor_weight_matrix, signed_top_bottom_weights,
};
pub use registry::{
    CheckedFactorContract, CollinearPeer, CollinearVerdict, CollinearityReport,
    CommittedFactorAdmissionEvidence, CoverageDecl, ExprRegistryHandle, FactorAdmissionDisposition,
    FactorAdmissionEvidence, FactorAdmissionRejection, FactorAdmissionVerdict, FactorContract,
    FactorDueReason, FactorFreshness, FactorFreshnessVerdict, FactorId, FactorLifecycle,
    FactorRegistry, FactorReservation, GateEvidence, MarketParams, MarketParamsDecl, Premise,
    PremiseDecl, ScopedFactorHandle,
};
pub use registry::{
    CommittedAdmissionEvidence, CommittedAdmissionInput, CommittedMaintenanceEvidence,
    CommittedMaintenanceInput, CommittedMaintenanceTransition,
};
pub use version::{
    FactorVersion, GoldenBaseline, GoldenDiffReport, GoldenViolation, RevisionReason,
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
mod corpus_tests {
    use std::ffi::OsString;
    use std::fs;
    use std::path::Path;

    use super::{FactorError, run_expr_corpus_diagnostic};

    fn detail(error: FactorError) -> String {
        match error {
            FactorError::ContractViolation { detail }
            | FactorError::Numerical { detail }
            | FactorError::ResourceLimit { detail } => detail,
            other => format!("{other:?}"),
        }
    }

    fn pending_args(root: &Path) -> Vec<OsString> {
        [
            "--manifest",
            root.join("carrier-that-must-not-be-opened.toml")
                .to_str()
                .expect("UTF-8 temporary path"),
            "--contract",
            root.join("contract.toml")
                .to_str()
                .expect("UTF-8 temporary path"),
            "--catalog",
            root.join("catalog-that-must-not-be-opened.tsv")
                .to_str()
                .expect("UTF-8 temporary path"),
            "--generation",
            "a",
            "--output",
            root.join("output-that-must-not-be-created")
                .to_str()
                .expect("UTF-8 temporary path"),
        ]
        .into_iter()
        .map(OsString::from)
        .collect()
    }

    #[test]
    fn governed_pending_phase_fails_before_data_or_output_access() {
        let directory = tempfile::tempdir().expect("temporary directory");
        fs::write(
            directory.path().join("contract.toml"),
            "[catalog_selection]\nphase1_lowering_state = \"pre_numerical_review_pending\"\n",
        )
        .expect("write pending contract");
        let error = run_expr_corpus_diagnostic(pending_args(directory.path())).unwrap_err();
        assert!(detail(error).contains("must freeze authority lowerings"));
        assert!(
            !directory
                .path()
                .join("output-that-must-not-be-created")
                .exists()
        );
        assert!(!directory.path().join(".expr-corpus-run.lock").exists());
    }

    #[test]
    fn governed_cli_rejects_abbreviated_and_duplicate_arguments() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let mut abbreviated = pending_args(directory.path());
        abbreviated[0] = OsString::from("--man");
        assert!(detail(run_expr_corpus_diagnostic(abbreviated).unwrap_err()).contains("unknown"));

        let mut duplicate = pending_args(directory.path());
        duplicate.extend([OsString::from("--output"), OsString::from("second")]);
        assert!(detail(run_expr_corpus_diagnostic(duplicate).unwrap_err()).contains("duplicate"));
    }
}
#[cfg(test)]
mod tests;
