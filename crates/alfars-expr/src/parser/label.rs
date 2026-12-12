//! Top-level program/expression entrypoints and forward-looking label expression validation.

use std::sync::Arc;

use crate::ast::{Expr, GroupKeyDecl, is_reserved_binding_name, split_field};
use crate::error::FactorError;
use crate::operator::OperatorRegistry;

use super::expr::{Parser, pop_value};
use super::lexer::{Tok, collapse_redundant_parentheses, is_label_fwd_op, lex, parse_error};

fn parse_program_raw(
    program: &str,
    registry: &OperatorRegistry,
) -> Result<(Expr, std::collections::BTreeMap<i64, Arc<str>>), FactorError> {
    let tokens = collapse_redundant_parentheses(lex(program)?);
    let mut parser = Parser {
        tokens,
        position: 0,
        registry,
        allow_label_ops: false,
        scope: Vec::new(),
        nodes: 0,
        edges: 0,
        pending_call_edges: 0,
        depths: std::collections::HashMap::new(),
        string_literals: std::collections::BTreeMap::new(),
    };
    let mut bindings = Vec::new();
    let mut names = Vec::new();
    loop {
        while matches!(parser.peek(), Tok::Semi | Tok::Newline) {
            parser.next();
        }
        let Tok::Ident(name) = parser.peek().clone() else {
            break;
        };
        if parser.tokens.get(parser.position + 1) != Some(&Tok::Assign) {
            break;
        }
        if names.contains(&name) {
            return Err(parse_error(&format!(
                "duplicate binding name '{name}' (SSA)"
            )));
        }
        if is_reserved_binding_name(&name) {
            return Err(parse_error(&format!("binding name '{name}' is reserved")));
        }
        parser.next();
        parser.next();
        let binding = parser.parse_expr(0)?;
        if !matches!(parser.peek(), Tok::Semi | Tok::Newline | Tok::Eof) {
            return Err(parse_error("expected ';' or newline after binding"));
        }
        parser.scope.push((name.clone(), Arc::clone(&binding)));
        bindings.push((name.clone(), binding));
        names.push(name);
    }
    let mut body = if parser.peek() == &Tok::Eof {
        bindings
            .last()
            .map(|(_, binding)| Arc::clone(binding))
            .ok_or_else(|| parse_error("program has no result expression"))?
    } else {
        parser.parse_expr(0)?
    };
    while matches!(parser.peek(), Tok::Semi | Tok::Newline) {
        parser.next();
    }
    if parser.peek() != &Tok::Eof {
        return Err(parse_error("unexpected trailing tokens"));
    }
    for (name, binding) in bindings.into_iter().rev() {
        body = parser.allocate(
            Expr::Let {
                name,
                binding,
                body,
            },
            2,
        )?;
    }
    reject_binding_field_collisions(&body)?;
    body.admit()?;
    Ok((into_expr(body), parser.string_literals))
}

fn parse_expression_raw_with_mode(
    expression: &str,
    registry: &OperatorRegistry,
    allow_label_ops: bool,
) -> Result<(Expr, std::collections::BTreeMap<i64, Arc<str>>), FactorError> {
    let tokens = collapse_redundant_parentheses(lex(expression)?);
    let mut parser = Parser {
        tokens,
        position: 0,
        registry,
        allow_label_ops,
        scope: Vec::new(),
        nodes: 0,
        edges: 0,
        pending_call_edges: 0,
        depths: std::collections::HashMap::new(),
        string_literals: std::collections::BTreeMap::new(),
    };
    while matches!(parser.peek(), Tok::Newline) {
        parser.next();
    }
    if matches!(parser.peek(), Tok::Ident(_))
        && parser.tokens.get(parser.position + 1) == Some(&Tok::Assign)
    {
        return Err(parse_error(
            "parse_checked_expression does not accept bindings",
        ));
    }
    let root = parser.parse_expr(0)?;
    while matches!(parser.peek(), Tok::Semi | Tok::Newline) {
        parser.next();
    }
    if parser.peek() != &Tok::Eof {
        return Err(parse_error("unexpected trailing tokens"));
    }
    root.admit()?;
    Ok((into_expr(root), parser.string_literals))
}

fn parse_expression_raw(
    expression: &str,
    registry: &OperatorRegistry,
) -> Result<(Expr, std::collections::BTreeMap<i64, Arc<str>>), FactorError> {
    parse_expression_raw_with_mode(expression, registry, false)
}

pub fn parse_checked_program(
    program: &str,
    registry: &OperatorRegistry,
) -> Result<crate::checked::CheckedExpr, FactorError> {
    let (raw, string_literals) = parse_program_raw(program, registry)?;
    Ok(registry
        .check_expr(raw)?
        .with_string_literals(string_literals))
}

pub fn parse_checked_expression(
    expression: &str,
    registry: &OperatorRegistry,
) -> Result<crate::checked::CheckedExpr, FactorError> {
    let (raw, string_literals) = parse_expression_raw(expression, registry)?;
    Ok(registry
        .check_expr(raw)?
        .with_string_literals(string_literals))
}

/// Forward-return label primitive semantics (non-causal label-mode only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LabelFwdOpKind {
    /// `fwd_ret(price, h)`: `price[t + h] / price[t] - 1.0`, settles at `t + h` -> `settlement_offset = h`.
    Forward,
    /// `fwd_ret_c2c(price, h)`: `price[t] / price[t - h] - 1.0`, settles at `t` -> `settlement_offset = 0`.
    CloseToClose,
}

/// Extracted forward-return node rewritten into a synthetic placeholder column.
#[derive(Debug, Clone, PartialEq)]
pub struct LabelFwdNode {
    pub placeholder: String,
    pub kind: LabelFwdOpKind,
    pub inner: crate::checked::CheckedExpr,
    pub horizon: usize,
}

impl LabelFwdNode {
    fn settlement_offset(&self) -> usize {
        match self.kind {
            LabelFwdOpKind::Forward => self.horizon,
            LabelFwdOpKind::CloseToClose => 0,
        }
    }
}

/// Compiled non-causal label expression with causal inner price expressions,
/// placeholder-rewritten outer expression, and exact walk-forward purge gap.
#[derive(Debug, Clone, PartialEq)]
pub struct CheckedLabelExpr {
    pub original_source: String,
    pub rewritten: crate::checked::CheckedExpr,
    pub fwd_nodes: Vec<LabelFwdNode>,
    pub required_purge_sessions: usize,
}

/// Fail-closed lexer-level causal firewall: rejects any call-position invocation
/// of `fwd_ret` or `fwd_ret_c2c` in causal factor/feature source, ignoring `#`
/// comments and quoted string literals.
pub fn reject_label_only_ops(source: &str) -> Result<(), FactorError> {
    let tokens = lex(source)?;
    let has_content = tokens
        .iter()
        .any(|tok| !matches!(tok, Tok::Newline | Tok::Semi | Tok::Eof));
    if !has_content {
        return Err(parse_error("expression must not be empty"));
    }
    for (idx, tok) in tokens.iter().enumerate() {
        if let Tok::Ident(name) = tok
            && is_label_fwd_op(name)
            && tokens.get(idx + 1) == Some(&Tok::LParen)
            && (idx == 0 || tokens.get(idx - 1) != Some(&Tok::Dot))
        {
            return Err(FactorError::ContractViolation {
                detail: "fwd_ret/fwd_ret_c2c is a label-only forward-return primitive and is forbidden in causal factor/feature expressions".to_string(),
            });
        }
    }
    Ok(())
}

fn contains_label_fwd_op(root: &Expr) -> bool {
    let mut stack = vec![root];
    let mut seen = std::collections::HashSet::new();
    while let Some(node) = stack.pop() {
        let ptr = std::ptr::from_ref(node) as usize;
        if !seen.insert(ptr) {
            continue;
        }
        if let Expr::Call { name, .. } = node
            && is_label_fwd_op(name)
        {
            return true;
        }
        node.for_each_child_rev(|child| stack.push(child.as_ref()));
    }
    false
}

/// Explicit non-causal label-mode AST compiler: lexes and parses `source`,
/// extracts every `fwd_ret(price, h)` / `fwd_ret_c2c(price, h)` node, validates
/// each causal `inner` price expression and the placeholder-rewritten outer
/// expression against `registry`, and computes `required_purge_sessions`.
pub fn parse_checked_label_expression(
    source: &str,
    registry: &OperatorRegistry,
) -> Result<CheckedLabelExpr, FactorError> {
    let trimmed = source.trim();
    if trimmed.is_empty() {
        return Err(parse_error("label expression must not be empty"));
    }
    let (raw, string_literals) = parse_expression_raw_with_mode(trimmed, registry, true)?;

    enum Frame<'a> {
        Enter(&'a Expr),
        Exit(&'a Expr),
    }

    let mut frames = vec![Frame::Enter(&raw)];
    let mut rebuilt: Vec<Arc<Expr>> = Vec::new();
    let mut fwd_nodes: Vec<LabelFwdNode> = Vec::new();

    while let Some(frame) = frames.pop() {
        match frame {
            Frame::Enter(node) => {
                if let Expr::Call { name, args } = node
                    && is_label_fwd_op(name)
                {
                    let kind = if name == "fwd_ret" {
                        LabelFwdOpKind::Forward
                    } else {
                        LabelFwdOpKind::CloseToClose
                    };
                    if args.len() != 2 {
                        return Err(FactorError::ContractViolation {
                            detail: format!(
                                "{name}(price, h) requires exactly 2 arguments (got {})",
                                args.len()
                            ),
                        });
                    }
                    if contains_label_fwd_op(&args[0]) || contains_label_fwd_op(&args[1]) {
                        return Err(FactorError::ContractViolation {
                            detail: "nested fwd_ret inside fwd_ret is not supported".to_string(),
                        });
                    }
                    let horizon = match crate::checked::evaluate_parameter_literal(&args[1]) {
                        Some(crate::checked::ParameterLiteral::Integer(v)) => {
                            usize::try_from(v).ok().filter(|&h| h >= 1)
                        }
                        _ => None,
                    }
                    .ok_or_else(|| FactorError::ContractViolation {
                        detail: format!("{name} horizon must be a positive integer >= 1"),
                    })?;
                    let inner = registry
                        .check_expr(args[0].as_ref().clone())?
                        .with_string_literals(string_literals.clone());
                    let placeholder = format!("__alfars_fwd_ret_{}__", fwd_nodes.len());
                    fwd_nodes.push(LabelFwdNode {
                        placeholder: placeholder.clone(),
                        kind,
                        inner,
                        horizon,
                    });
                    rebuilt.push(Arc::new(Expr::Column(format!("1d:{placeholder}"))));
                    continue;
                }
                frames.push(Frame::Exit(node));
                node.for_each_child_rev(|child| frames.push(Frame::Enter(child.as_ref())));
            }
            Frame::Exit(node) => {
                let expr = match node {
                    Expr::Literal(v) => Expr::Literal(*v),
                    Expr::Column(c) => Expr::Column(c.clone()),
                    Expr::VectorInput(v) => Expr::VectorInput(v.clone()),
                    Expr::VectorReduce { op, .. } => Expr::VectorReduce {
                        expr: pop_value(&mut rebuilt)?,
                        op: *op,
                    },
                    Expr::VectorIndex { index, .. } => Expr::VectorIndex {
                        expr: pop_value(&mut rebuilt)?,
                        index: *index,
                    },
                    Expr::Binary { op, .. } => {
                        let right = pop_value(&mut rebuilt)?;
                        let left = pop_value(&mut rebuilt)?;
                        Expr::Binary {
                            left,
                            op: op.clone(),
                            right,
                        }
                    }
                    Expr::Unary { op, .. } => Expr::Unary {
                        op: op.clone(),
                        expr: pop_value(&mut rebuilt)?,
                    },
                    Expr::Call { name, args } => {
                        let start = rebuilt
                            .len()
                            .checked_sub(args.len())
                            .ok_or_else(|| parse_error("label rewrite stack underflow"))?;
                        let new_args = rebuilt.split_off(start);
                        Expr::Call {
                            name: name.clone(),
                            args: new_args,
                        }
                    }
                    Expr::Let { name, .. } => {
                        let body = pop_value(&mut rebuilt)?;
                        let binding = pop_value(&mut rebuilt)?;
                        Expr::Let {
                            name: name.clone(),
                            binding,
                            body,
                        }
                    }
                    Expr::Align { rule, target, .. } => Expr::Align {
                        expr: pop_value(&mut rebuilt)?,
                        rule: *rule,
                        target: *target,
                    },
                    Expr::GroupBy { keys, .. } => Expr::GroupBy {
                        expr: pop_value(&mut rebuilt)?,
                        keys: keys.clone(),
                    },
                    Expr::Conditional { .. } => {
                        let else_expr = pop_value(&mut rebuilt)?;
                        let then_expr = pop_value(&mut rebuilt)?;
                        let condition = pop_value(&mut rebuilt)?;
                        Expr::Conditional {
                            condition,
                            then_expr,
                            else_expr,
                        }
                    }
                };
                rebuilt.push(Arc::new(expr));
            }
        }
    }

    let root = pop_value(&mut rebuilt)?;
    if !rebuilt.is_empty() {
        return Err(parse_error("label rewrite produced unbalanced AST stack"));
    }
    let rewritten = registry
        .check_expr(into_expr(root))?
        .with_string_literals(string_literals);
    let required_purge_sessions = fwd_nodes
        .iter()
        .map(LabelFwdNode::settlement_offset)
        .max()
        .unwrap_or(0);
    Ok(CheckedLabelExpr {
        original_source: trimmed.to_string(),
        rewritten,
        fwd_nodes,
        required_purge_sessions,
    })
}

fn into_expr(root: Arc<Expr>) -> Expr {
    Arc::try_unwrap(root).unwrap_or_else(|shared| shared.as_ref().clone())
}

fn reject_binding_field_collisions(root: &Expr) -> Result<(), FactorError> {
    let mut fields = Vec::new();
    let mut bindings = Vec::new();
    let mut stack = vec![root];
    let mut seen = std::collections::HashSet::new();
    while let Some(node) = stack.pop() {
        let pointer = std::ptr::from_ref(node) as usize;
        if !seen.insert(pointer) {
            continue;
        }
        match node {
            Expr::Column(field) => {
                let (_, name) = split_field(field);
                if !fields.iter().any(|field| field == name) {
                    fields.push(name.to_string());
                }
            }
            Expr::VectorInput(field) => {
                if !fields.contains(field) {
                    fields.push(field.clone());
                }
            }
            Expr::GroupBy { keys, .. } => {
                for key in keys {
                    if let GroupKeyDecl::Field(field) = key {
                        let (_, name) = split_field(&field.0);
                        if !fields.iter().any(|existing| existing == name) {
                            fields.push(name.to_string());
                        }
                    }
                }
            }
            Expr::Let { name, .. } => bindings.push(name.clone()),
            _ => {}
        }
        node.for_each_child_rev(|child| stack.push(child));
    }
    for binding in bindings {
        if fields.contains(&binding) {
            return Err(parse_error(&format!(
                "binding name '{binding}' collides with a data field"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::lexer::{MAX_LEXICAL_TOKENS, MAX_SOURCE_BYTES};
    use super::*;
    use crate::ast::{Literal, MAX_PROGRAM_DEPTH, MAX_PROGRAM_EDGES, MAX_PROGRAM_NODES};

    #[test]
    fn parser_registry_is_sole_operator_spelling_authority() {
        let registry = OperatorRegistry::empty_for_tests();
        for source in ["1 + 2", "not 1", "-1", "~1", "abs(1)"] {
            assert!(matches!(
                parse_checked_expression(source, &registry),
                Err(FactorError::UnknownOperator { .. })
            ));
        }
    }

    #[test]
    fn parser_tilde_resolves_to_not() {
        let registry = OperatorRegistry::platform();
        let tilde = parse_checked_expression("~1d:close", &registry).unwrap();
        let word = parse_checked_expression("not 1d:close", &registry).unwrap();
        assert_eq!(tilde.canonical(), word.canonical());
    }

    #[test]
    fn parser_call_elementwise_forms_share_the_infix_ast() {
        let registry = OperatorRegistry::platform();
        for (call, infix) in [
            ("vec_mean(add(vec(a), vec(b)))", "vec_mean(vec(a) + vec(b))"),
            ("pow(1d:close, 2)", "1d:close ^ 2"),
            ("not(1d:close)", "not 1d:close"),
            ("neg(0.0)", "-0.0"),
        ] {
            assert_eq!(
                parse_checked_expression(call, &registry)
                    .unwrap()
                    .into_normalized(),
                parse_checked_expression(infix, &registry)
                    .unwrap()
                    .into_normalized()
            );
        }
    }

    #[test]
    fn parser_accepts_scientific_float_literals() {
        let registry = OperatorRegistry::platform();
        assert_eq!(
            parse_checked_expression("1e-12", &registry)
                .unwrap()
                .normalized(),
            &Expr::Literal(Literal::Float(1.0e-12))
        );
        assert_eq!(
            parse_checked_expression("1E+3", &registry)
                .unwrap()
                .normalized(),
            &Expr::Literal(Literal::Float(1.0e3))
        );
    }

    #[test]
    fn parser_accepts_formula_program_layout_and_final_assignment() {
        let registry = OperatorRegistry::platform();
        let expression = parse_checked_program(
            "  prior = ts_delay(close, 1); # source note\n\
             chosen = if(\n\
                 gt(close, prior),\n\
                 close,\n\
                 prior\n\
             );\n\
             result = chosen * 100\n",
            &registry,
        )
        .expect("formula programs may end in an assignment");
        assert!(expression.normalized().admit().unwrap().unique_nodes > 1);

        let continued = parse_checked_program("result = close * 100\n / 20", &registry)
            .expect("an infix-leading line continues the prior expression");
        assert!(continued.normalized().canonical().contains("div("));

        parse_checked_program("ts_ema_var(high - low, 2/11)", &registry)
            .expect("constant parameter arithmetic remains a checked expression");
    }

    #[test]
    fn parser_rejects_unknown_frequency_prefix() {
        assert!(matches!(
            parse_checked_expression("2h:close", &OperatorRegistry::platform()),
            Err(FactorError::Parse { .. })
        ));
    }

    #[test]
    fn parser_vector_input_binding_collision_rejected() {
        assert!(matches!(
            parse_checked_program(
                "book_l1 = vec(book_l1); book_l1",
                &OperatorRegistry::platform()
            ),
            Err(FactorError::Parse { .. })
        ));
    }

    #[test]
    fn parser_deep_parentheses_uses_caller_bounded_stack() {
        let depth = crate::ast::MAX_PROGRAM_DEPTH + 1;
        let source = format!("{}1{}", "(".repeat(depth), ")".repeat(depth));
        assert_eq!(
            parse_checked_expression(&source, &OperatorRegistry::platform())
                .unwrap()
                .into_normalized(),
            Expr::Literal(Literal::Integer(1))
        );
    }

    #[test]
    fn parser_flat_subtraction_uses_explicit_worklist() {
        let source = std::iter::repeat_n("1", 5_000)
            .collect::<Vec<_>>()
            .join("-");
        let expression = parse_checked_expression(&source, &OperatorRegistry::platform())
            .unwrap()
            .into_normalized();
        assert_eq!(expression.admit().unwrap().unique_nodes, 9_999);
    }

    #[test]
    fn expr_call_let_binding_arc_shared_linear() {
        let expression = parse_checked_program(
            "x = power(1d:close, 2); y = ts_mean(x, 3); add(y, y)",
            &OperatorRegistry::platform(),
        )
        .unwrap()
        .into_normalized();
        let Expr::Let { binding, body, .. } = &expression else {
            panic!("expected outer Let");
        };
        let Expr::Let {
            binding: nested,
            body,
            ..
        } = body.as_ref()
        else {
            panic!("expected nested Let");
        };
        let Expr::Call { args, .. } = nested.as_ref() else {
            panic!("expected generic call binding");
        };
        assert!(Arc::ptr_eq(&args[0], binding));
        let Expr::Binary { left, right, .. } = body.as_ref() else {
            panic!("expected lowered add");
        };
        assert!(Arc::ptr_eq(left, nested));
        assert!(Arc::ptr_eq(right, nested));
        let stats = expression.admit().unwrap();
        assert_eq!(stats.unique_nodes, 8);
        assert_eq!(stats.edges, 10);
        assert_eq!(stats.max_depth, 4);
        assert_eq!(
            expression.canonical(),
            "let(%1,power(col(1d:close),lit(2)),let(%2,ts_mean(ref(%1),lit(3)),add(ref(%2),ref(%2))))"
        );

        let alpha_renamed = parse_checked_program(
            "alpha = power(1d:close, 2); beta = ts_mean(alpha, 3); add(beta, beta)",
            &OperatorRegistry::platform(),
        )
        .unwrap()
        .into_normalized();
        assert_eq!(alpha_renamed.canonical(), expression.canonical());
        assert_eq!(alpha_renamed.key(), expression.key());
    }

    #[test]
    fn canonical_v2_nested_let_slots_and_admission_ownership() {
        let outer_binding = Arc::new(Expr::Literal(Literal::Integer(1)));
        let inner = Arc::new(Expr::Let {
            name: "renamed_inner".to_string(),
            binding: Arc::clone(&outer_binding),
            body: Arc::clone(&outer_binding),
        });
        let expression = Expr::Let {
            name: "renamed_outer".to_string(),
            binding: outer_binding,
            body: inner,
        };
        assert_eq!(
            expression.canonical(),
            "let(%1,lit(1),let(%2,ref(%1),ref(%2)))"
        );
        assert_eq!(
            expression
                .canonical_for_version("expr-canonical-v1")
                .unwrap(),
            "let(%1,lit(1),let(%2,lit(1),lit(1)))"
        );
        assert_eq!(expression.admit().unwrap().unique_nodes, 3);

        let inner_binding = Arc::new(Expr::Literal(Literal::Integer(2)));
        let shadowed = Expr::Let {
            name: "x".to_string(),
            binding: Arc::new(Expr::Literal(Literal::Integer(1))),
            body: Arc::new(Expr::Let {
                name: "x".to_string(),
                binding: Arc::clone(&inner_binding),
                body: inner_binding,
            }),
        };
        assert_eq!(
            shadowed.canonical(),
            "let(%1,lit(1),let(%2,lit(2),ref(%2)))"
        );
        shadowed.admit().unwrap();

        let unowned = Arc::new(Expr::Literal(Literal::Integer(1)));
        let invalid = Expr::Binary {
            left: Arc::clone(&unowned),
            op: "add".to_string(),
            right: unowned,
        };
        assert!(matches!(
            invalid.admit(),
            Err(FactorError::ResourceLimit { .. })
        ));
    }

    #[test]
    fn expr_ast_unvalidated_deep_drop_small_stack() {
        std::thread::Builder::new()
            .stack_size(64 * 1024)
            .spawn(|| {
                let mut expression = Expr::Literal(Literal::Integer(1));
                for _ in 0..(crate::ast::MAX_PROGRAM_DEPTH + 1_000) {
                    expression = Expr::Unary {
                        op: "neg".to_string(),
                        expr: Arc::new(expression),
                    };
                }
                assert!(matches!(
                    expression.admit(),
                    Err(FactorError::ResourceLimit { .. })
                ));
                drop(expression);
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn expr_ast_public_traits_small_stack() {
        std::thread::Builder::new()
            .stack_size(128 * 1024)
            .spawn(|| {
                let mut expression = Expr::Literal(Literal::Integer(1));
                for _ in 1..MAX_PROGRAM_NODES {
                    expression = Expr::Unary {
                        op: "neg".to_string(),
                        expr: Arc::new(expression),
                    };
                }
                let clone = expression.clone();
                let Expr::Unary {
                    expr: original_child,
                    ..
                } = &expression
                else {
                    panic!("deep trait fixture must end in a Unary root");
                };
                let Expr::Unary {
                    expr: cloned_child, ..
                } = &clone
                else {
                    panic!("shallow clone must retain the Unary root shape");
                };
                assert!(Arc::ptr_eq(original_child, cloned_child));
                assert_eq!(expression, clone);
                assert!(format!("{expression:?}").starts_with("Expr(\"neg("));
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn expr_ast_concurrent_shared_last_owner_drop_small_stack() {
        let mut tail = Expr::Literal(Literal::Integer(1));
        for _ in 0..(crate::ast::MAX_PROGRAM_DEPTH + 1_000) {
            tail = Expr::Unary {
                op: "neg".to_string(),
                expr: Arc::new(tail),
            };
        }
        let shared = Arc::new(tail);
        let first = Expr::Unary {
            op: "abs".to_string(),
            expr: Arc::clone(&shared),
        };
        let second = Expr::Unary {
            op: "sign".to_string(),
            expr: shared,
        };
        let first = std::thread::Builder::new()
            .stack_size(64 * 1024)
            .spawn(move || drop(first))
            .unwrap();
        let second = std::thread::Builder::new()
            .stack_size(64 * 1024)
            .spawn(move || drop(second))
            .unwrap();
        first.join().unwrap();
        second.join().unwrap();
    }

    #[test]
    fn parser_resource_source_and_token_boundaries() {
        let registry = OperatorRegistry::platform();
        let exact_source = format!("{}1", " ".repeat(MAX_SOURCE_BYTES - 1));
        assert_eq!(
            parse_checked_expression(&exact_source, &registry)
                .unwrap()
                .into_normalized(),
            Expr::Literal(Literal::Integer(1))
        );
        let over_source = format!(" {exact_source}");
        assert!(matches!(
            parse_checked_expression(&over_source, &registry),
            Err(FactorError::ResourceLimit { .. })
        ));

        let pairs = (MAX_LEXICAL_TOKENS - 2) / 2;
        let exact_tokens = format!("{}1{}", "(".repeat(pairs), ")".repeat(pairs));
        assert_eq!(
            parse_checked_expression(&exact_tokens, &registry)
                .unwrap()
                .into_normalized(),
            Expr::Literal(Literal::Integer(1))
        );
        let over_tokens = format!("{exact_tokens}\n");
        assert!(matches!(
            parse_checked_expression(&over_tokens, &registry),
            Err(FactorError::ResourceLimit { .. })
        ));
    }

    #[test]
    fn parser_structural_resource_rejections_are_typed_before_arc_allocation() {
        let registry = OperatorRegistry::platform();

        let over_nodes = std::iter::repeat_n("1", (MAX_PROGRAM_NODES / 2) + 1)
            .collect::<Vec<_>>()
            .join("-");
        assert!(matches!(
            parse_checked_expression(&over_nodes, &registry),
            Err(FactorError::ResourceLimit { .. })
        ));

        let leaf = Arc::new(Expr::Literal(Literal::Integer(1)));
        let leaf_pointer = Arc::as_ptr(&leaf) as usize;
        let parser = |depth: usize| Parser {
            tokens: vec![Tok::Eof],
            position: 0,
            registry: &registry,
            allow_label_ops: false,
            scope: Vec::new(),
            nodes: 0,
            edges: 0,
            pending_call_edges: 0,
            depths: std::collections::HashMap::from([(leaf_pointer, depth)]),
            string_literals: std::collections::BTreeMap::new(),
        };

        let mut depth_parser = parser(MAX_PROGRAM_DEPTH);
        assert!(matches!(
            depth_parser.allocate(
                Expr::Unary {
                    op: "neg".to_string(),
                    expr: Arc::clone(&leaf),
                },
                1,
            ),
            Err(FactorError::ResourceLimit { .. })
        ));
        assert_eq!(depth_parser.depths.len(), 1);

        let mut exact_edge_parser = parser(1);
        let exact_edges = std::iter::repeat_with(|| Arc::clone(&leaf))
            .take(MAX_PROGRAM_EDGES)
            .collect();
        let exact = exact_edge_parser
            .allocate(
                Expr::Call {
                    name: "edge_probe".to_string(),
                    args: exact_edges,
                },
                MAX_PROGRAM_EDGES,
            )
            .expect("exact parser edge boundary is admitted");
        assert_eq!(exact_edge_parser.edges, MAX_PROGRAM_EDGES);
        drop(exact);

        let mut over_edge_parser = parser(1);
        let over_edges = std::iter::repeat_with(|| Arc::clone(&leaf))
            .take(MAX_PROGRAM_EDGES + 1)
            .collect();
        assert!(matches!(
            over_edge_parser.allocate(
                Expr::Call {
                    name: "edge_probe".to_string(),
                    args: over_edges,
                },
                MAX_PROGRAM_EDGES + 1,
            ),
            Err(FactorError::ResourceLimit { .. })
        ));
        assert_eq!(over_edge_parser.depths.len(), 1);
    }

    #[test]
    fn parser_binding_reference_depth_guard_preserves_exact_node_boundary() {
        let wrappers = MAX_PROGRAM_NODES - 3;
        let source = format!(
            "x = {}1{}; y = x; y",
            "abs(".repeat(wrappers),
            ")".repeat(wrappers)
        );
        let expression = parse_checked_program(&source, &OperatorRegistry::platform())
            .expect("the conservative parser depth guard cannot reject an exact-node-limit DAG")
            .into_normalized();
        let stats = expression.admit().unwrap();
        assert_eq!(stats.unique_nodes, MAX_PROGRAM_NODES);
        assert_eq!(stats.max_depth, MAX_PROGRAM_NODES - 1);
    }
}
