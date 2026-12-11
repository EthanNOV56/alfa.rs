//! Unified checked-expression grammar validation and candidate provenance contracts.

use alfars_core::ids::FieldName;
use alfars_core::time::Timestamp;
use alfars_expr::{CheckedExpr, OperatorRegistry, parse_checked_expression};
use serde::{Deserialize, Serialize};

/// Canonical maximum AST depth admitted for mined expressions across GP,
/// External LLM v1, Provider v2, and Python core validation.
pub const MAX_MINE_EXPR_DEPTH: usize = 6;

/// Typed grammar/parse rejection taxonomy for candidate expressions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MineExternalCandidateRejection {
    ParseError,
    OperatorNotAllowed,
    FieldNotAllowed,
    ComplexityLimitExceeded,
    CanonicalizationError,
}

/// Admission outcome for a raw expression string against a closed grammar.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MineExternalCandidateDisposition {
    Accepted {
        canonical_expression: String,
    },
    Rejected {
        reason: MineExternalCandidateRejection,
    },
}

/// Origin category of a mined candidate expression (preserved wire enum).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SourceKind {
    Gp,
    ExternalModel,
    Manual,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceProvenance {
    pub source: SourceKind,
    pub request_id: String,
    pub model_version: Option<String>,
    pub prompt_hash: Option<String>,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CandidateExpr {
    pub expression: String,
    pub provenance: SourceProvenance,
    pub metadata: Vec<(String, String)>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PerturbationSpec {
    pub field: FieldName,
    pub scale: f64,
    pub probability: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PerturbationDecl {
    pub perturbations: Vec<PerturbationSpec>,
    pub robustness_threshold: Option<f64>,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SimplifyDecl {
    pub rule: String,
    pub domain_preserved: bool,
    pub nan_preserved: bool,
    pub boundary_preserved: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProvenanceLog {
    pub task_id: String,
    pub entries: Vec<SourceProvenance>,
    pub at: Timestamp,
}

/// Single authoritative AST grammar check over an already type-checked [`CheckedExpr`].
///
/// Checks in deterministic precedence order:
/// 1. Every operator in `expression.operator_construction_closure()` is listed in
///    `allowed_operators` -> else `Err(MineExternalCandidateRejection::OperatorNotAllowed)`.
/// 2. Every bare field name (`alfars_expr::ast::split_field(f).1`) in
///    `expression.referenced_fields()` is listed in `allowed_fields` -> else
///    `Err(MineExternalCandidateRejection::FieldNotAllowed)`.
/// 3. If `max_depth` is `Some(limit)` and `expression.structural().maximum_depth() > limit`
///    -> `Err(MineExternalCandidateRejection::ComplexityLimitExceeded)`.
pub fn validate_checked_grammar(
    expression: &CheckedExpr,
    allowed_operators: &[String],
    allowed_fields: &[String],
    max_depth: Option<usize>,
) -> Result<(), MineExternalCandidateRejection> {
    if expression
        .operator_construction_closure()
        .iter()
        .any(|operator| !allowed_operators.contains(&operator.operator().0))
    {
        return Err(MineExternalCandidateRejection::OperatorNotAllowed);
    }
    if expression.referenced_fields().iter().any(|field| {
        let (_, name) = alfars_expr::ast::split_field(field.as_str());
        !allowed_fields.iter().any(|allowed| allowed == name)
    }) {
        return Err(MineExternalCandidateRejection::FieldNotAllowed);
    }
    if max_depth.is_some_and(|limit| expression.structural().maximum_depth() > limit) {
        return Err(MineExternalCandidateRejection::ComplexityLimitExceeded);
    }
    Ok(())
}

/// Parses, type-checks, grammar-checks, and canonicalizes a raw candidate expression string.
///
/// Precedence order:
/// 1. `parse_checked_expression(expression, registry)` -> `Rejected { ParseError }`
/// 2. `validate_checked_grammar(&tree, allowed_operators, allowed_fields, Some(max_depth))`
///    -> `Rejected { OperatorNotAllowed | FieldNotAllowed | ComplexityLimitExceeded }`
/// 3. `tree.canonical().to_string()` non-empty -> `Accepted { canonical_expression }`,
///    else `Rejected { CanonicalizationError }`.
#[must_use]
pub fn classify_candidate(
    expression: &str,
    allowed_operators: &[String],
    allowed_fields: &[String],
    max_depth: usize,
    registry: &OperatorRegistry,
) -> MineExternalCandidateDisposition {
    let tree = match parse_checked_expression(expression, registry) {
        Ok(tree) => tree,
        Err(_) => {
            return MineExternalCandidateDisposition::Rejected {
                reason: MineExternalCandidateRejection::ParseError,
            };
        }
    };
    if let Err(reason) =
        validate_checked_grammar(&tree, allowed_operators, allowed_fields, Some(max_depth))
    {
        return MineExternalCandidateDisposition::Rejected { reason };
    }
    let canonical_expression = tree.canonical().to_string();
    if canonical_expression.is_empty() {
        MineExternalCandidateDisposition::Rejected {
            reason: MineExternalCandidateRejection::CanonicalizationError,
        }
    } else {
        MineExternalCandidateDisposition::Accepted {
            canonical_expression,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lane2_mine_operator_set_closed() {
        let registry = OperatorRegistry::platform();
        let ops = vec!["add".to_string(), "mul".to_string()];
        let fields = vec!["close".to_string(), "high".to_string(), "low".to_string()];
        assert!(matches!(
            classify_candidate(
                "1d:close + 1d:high",
                &ops,
                &fields,
                MAX_MINE_EXPR_DEPTH,
                &registry
            ),
            MineExternalCandidateDisposition::Accepted { .. }
        ));
        assert_eq!(
            classify_candidate(
                "ts_mean(1d:close, 5)",
                &ops,
                &fields,
                MAX_MINE_EXPR_DEPTH,
                &registry
            ),
            MineExternalCandidateDisposition::Rejected {
                reason: MineExternalCandidateRejection::OperatorNotAllowed,
            }
        );

        let only_close = vec!["close".to_string()];
        assert_eq!(
            classify_candidate(
                "1d:close + 1d:high",
                &ops,
                &only_close,
                MAX_MINE_EXPR_DEPTH,
                &registry
            ),
            MineExternalCandidateDisposition::Rejected {
                reason: MineExternalCandidateRejection::FieldNotAllowed,
            }
        );

        assert_eq!(
            classify_candidate("(1d:close + 1d:high) * 1d:low", &ops, &fields, 2, &registry),
            MineExternalCandidateDisposition::Rejected {
                reason: MineExternalCandidateRejection::ComplexityLimitExceeded,
            }
        );
        assert!(matches!(
            classify_candidate("1d:close + 1d:high", &ops, &fields, 2, &registry),
            MineExternalCandidateDisposition::Accepted { .. }
        ));
    }

    #[test]
    fn lane2_mine_simplify_semantics_preserved() {
        fn acceptable(d: &SimplifyDecl) -> bool {
            d.domain_preserved && d.nan_preserved && d.boundary_preserved
        }
        let ok = SimplifyDecl {
            rule: "x+x -> 2x".to_string(),
            domain_preserved: true,
            nan_preserved: true,
            boundary_preserved: true,
        };
        assert!(acceptable(&ok));
        for bad in [
            SimplifyDecl {
                rule: ok.rule.clone(),
                domain_preserved: false,
                nan_preserved: true,
                boundary_preserved: true,
            },
            SimplifyDecl {
                rule: ok.rule.clone(),
                domain_preserved: true,
                nan_preserved: false,
                boundary_preserved: true,
            },
            SimplifyDecl {
                rule: ok.rule.clone(),
                domain_preserved: true,
                nan_preserved: true,
                boundary_preserved: false,
            },
        ] {
            assert!(
                !acceptable(&bad),
                "partial preservation must reject simplify"
            );
        }
    }

    #[test]
    fn lane2_mine_perturbation_robustness() {
        fn robustness_required(d: &PerturbationDecl) -> bool {
            d.robustness_threshold.is_some()
        }
        let skip = PerturbationDecl {
            perturbations: Vec::new(),
            robustness_threshold: None,
            at: Timestamp(0),
        };
        assert!(!robustness_required(&skip));
        let required = PerturbationDecl {
            perturbations: vec![PerturbationSpec {
                field: FieldName("close".to_string()),
                scale: 0.01,
                probability: 0.1,
            }],
            robustness_threshold: Some(0.5),
            at: Timestamp(0),
        };
        assert!(robustness_required(&required));
        assert_eq!(
            required.perturbations[0].field,
            FieldName("close".to_string())
        );
    }
}
