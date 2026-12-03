//! Expression grammar validation (L2-P4; cr-l2-010 A-24.1).

use alfars_expr::OperatorRegistry;
use alfars_expr::parser::parse_checked_expression;

use super::{ExprGrammar, MineError};

/// Validate an expression against the source-agnostic grammar: syntax via the
/// expr parser (platform registry), operator names ⊆ grammar.operators,
/// terminals ⊆ grammar.terminals, depth ≤ max_depth (cr-l2-010 A-24.1).
pub fn validate_against_grammar(expr: &str, grammar: &ExprGrammar) -> Result<(), MineError> {
    let registry = OperatorRegistry::platform();
    let tree = parse_checked_expression(expr, &registry).map_err(|_| MineError::Internal)?;
    super::validate_checked_grammar(&tree, grammar)
}
