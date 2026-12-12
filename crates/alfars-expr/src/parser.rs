//! Explicit-stack factor-language parser (expr-surface §3.1; A-07/A-35).

mod expr;
mod label;
mod lexer;

pub use label::{
    CheckedLabelExpr, LabelFwdNode, LabelFwdOpKind, parse_checked_expression,
    parse_checked_label_expression, parse_checked_program, reject_label_only_ops,
};
pub use lexer::{MAX_LEXICAL_TOKENS, MAX_SOURCE_BYTES};
