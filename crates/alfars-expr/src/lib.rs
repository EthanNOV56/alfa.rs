//! Declarative expression compiler and evaluator: checked AST -> DAG with CSE,
//! warmup inference, 35-limb exact summation, and rolling/cross-sectional kernels.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

pub mod ast;
pub mod checked;
pub mod error;
pub mod eval;
pub mod kernels;
pub mod legacy;
pub(crate) mod numerics;
pub mod operator;
pub mod parser;

pub use ast::{Expr, FactorKey, GroupKeyDecl, Literal, ValueType, VecReduceOp};
pub use checked::{
    CheckedExpr, ExprStructuralStats, OperatorConstructionClosureEntry, WarmupRequirements,
};
pub use error::{FactorError, FactorVersion, ReferenceKind, RevisionReason};
pub use eval::{
    CheckedInputRequirement, EvalEngine, ExprInput, FactorValue, PreparedEvalRequest,
    lag_factor_panel_once,
};
pub use operator::{
    AllMissing, ArgSpec, BoundarySemantics, ConstructionArg, ConstructionArgRole,
    ConstructionDomain, DomainSemantics, EmptyInput, NegativeValue, OperatorCapability,
    OperatorContract, OperatorDep, OperatorDepKind, OperatorDescriptor, OperatorId,
    OperatorRegistry, OperatorSyntax, OperatorVersion, OutputSpec, RankSemantics, RankStability,
    TieRule, ValueDomain, WindowFill, ZeroDivision,
};
pub use parser::{parse_checked_expression, parse_checked_program};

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
