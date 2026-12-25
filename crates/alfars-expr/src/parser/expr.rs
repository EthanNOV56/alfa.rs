//! Explicit-stack Pratt/worklist expression parser for factor formulas and calls.

use std::sync::Arc;

use alfars_core::ids::FieldName;
use alfars_core::time::Frequency;

use crate::ast::{
    Expr, GroupKeyDecl, Literal, MAX_PROGRAM_DEPTH, MAX_PROGRAM_EDGES, MAX_PROGRAM_NODES,
    VecReduceOp, freq_str, parse_freq, parse_rule,
};
use crate::error::FactorError;
use crate::operator::OperatorRegistry;

use super::lexer::{
    Tok, is_elementwise_binary, is_elementwise_unary, is_label_fwd_op, is_multi_reg_op,
    parse_error, resource,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SurfaceForm {
    Atom,
    UnparenComparison,
    UnparenNot,
    OtherInfix,
}

struct ParsedValue {
    expr: Arc<Expr>,
    surface: SurfaceForm,
}

struct ValueStack(Vec<ParsedValue>);

impl ValueStack {
    fn new() -> Self {
        Self(Vec::new())
    }

    fn push(&mut self, expr: Arc<Expr>) {
        self.0.push(ParsedValue {
            expr,
            surface: SurfaceForm::Atom,
        });
    }

    fn push_with(&mut self, expr: Arc<Expr>, surface: SurfaceForm) {
        self.0.push(ParsedValue { expr, surface });
    }

    fn pop_parsed(&mut self) -> Result<ParsedValue, FactorError> {
        self.0
            .pop()
            .ok_or_else(|| parse_error("parser operand stack underflow"))
    }

    fn pop_expr(&mut self) -> Result<Arc<Expr>, FactorError> {
        Ok(self.pop_parsed()?.expr)
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

enum Task {
    ParseExpr(u8),
    ContinueExpr(u8),
    ParsePrefix,
    BuildBinary {
        left: Arc<Expr>,
        op: String,
        is_comparison: bool,
    },
    BuildUnary {
        op: String,
        fold_zero: bool,
    },
    CloseParen,
    Expect(Tok, &'static str),
    BuildConditional,
    FinishAlign,
    FinishGroupBy,
    FinishVectorReduce(VecReduceOp),
    FinishVectorIndex,
    ParseCallArg {
        name: String,
        args: Vec<Arc<Expr>>,
    },
    FinishCallArg {
        name: String,
        args: Vec<Arc<Expr>>,
    },
    ParseBracketListItem {
        name: String,
        args: Vec<Arc<Expr>>,
    },
    FinishBracketListItem {
        name: String,
        args: Vec<Arc<Expr>>,
    },
    FinishCsRegresiMinObs {
        args: Vec<Arc<Expr>>,
    },
    ParseMultiRegTrailingArg {
        name: String,
        y: Arc<Expr>,
        regressors: Vec<Arc<Expr>>,
        trailing: Vec<Arc<Expr>>,
    },
    FinishMultiRegTrailingArg {
        name: String,
        y: Arc<Expr>,
        regressors: Vec<Arc<Expr>>,
        trailing: Vec<Arc<Expr>>,
    },
}

pub(super) struct Parser<'a> {
    pub(super) tokens: Vec<Tok>,
    pub(super) position: usize,
    pub(super) registry: &'a OperatorRegistry,
    pub(super) allow_label_ops: bool,
    pub(super) scope: Vec<(String, Arc<Expr>)>,
    pub(super) nodes: usize,
    pub(super) edges: usize,
    pub(super) pending_call_edges: usize,
    pub(super) depths: std::collections::HashMap<usize, usize>,
    pub(super) string_literals: std::collections::BTreeMap<i64, Arc<str>>,
}

impl<'a> Parser<'a> {
    pub(super) fn peek(&self) -> &Tok {
        self.tokens.get(self.position).unwrap_or(&Tok::Eof)
    }

    pub(super) fn next(&mut self) -> Tok {
        let token = self.tokens.get(self.position).cloned().unwrap_or(Tok::Eof);
        if self.position + 1 < self.tokens.len() {
            self.position += 1;
        }
        token
    }

    fn expect_token(&mut self, token: Tok, description: &str) -> Result<(), FactorError> {
        if self.next() == token {
            Ok(())
        } else {
            Err(parse_error(&format!("expected {description}")))
        }
    }

    fn resolve_operator(&self, spelling: &str) -> Result<String, FactorError> {
        self.registry
            .resolve(spelling)
            .map(|contract| contract.id.0.clone())
            .ok_or_else(|| FactorError::UnknownOperator {
                name: spelling.to_string(),
            })
    }

    pub(super) fn allocate(
        &mut self,
        expression: Expr,
        child_edges: usize,
    ) -> Result<Arc<Expr>, FactorError> {
        // A binding reference is terminal in the common owner-aware admission
        // walk. This incremental construction guard deliberately retains the
        // binding allocation's full depth for such an occurrence. The guard
        // can therefore over-count, but never beyond the unique allocations
        // already charged by the equal MAX_PROGRAM_NODES bound: each extra
        // wrapper that extends this conservative path also consumes one node.
        // `Expr::admit` remains the exact owner-aware counter before return.
        let mut depth = 1usize;
        for index in 0..expression.child_count() {
            let child = expression
                .child_at(index)
                .ok_or_else(|| resource("parser child slot is absent"))?;
            let child_depth = self
                .depths
                .get(&(Arc::as_ptr(child) as usize))
                .copied()
                .ok_or_else(|| resource("parser child depth is absent"))?;
            depth = depth.max(
                child_depth
                    .checked_add(1)
                    .ok_or_else(|| resource("program depth counter overflow"))?,
            );
        }
        if depth > MAX_PROGRAM_DEPTH {
            return Err(resource(&format!(
                "program exceeds depth budget {MAX_PROGRAM_DEPTH}"
            )));
        }
        self.nodes = self
            .nodes
            .checked_add(1)
            .ok_or_else(|| resource("program node counter overflow"))?;
        if self.nodes > MAX_PROGRAM_NODES {
            return Err(resource(&format!(
                "program exceeds node budget {MAX_PROGRAM_NODES}"
            )));
        }
        let committed_edges = self
            .edges
            .checked_add(child_edges)
            .ok_or_else(|| resource("program edge counter overflow"))?;
        let projected_edges = committed_edges
            .checked_add(self.pending_call_edges)
            .ok_or_else(|| resource("program projected-edge counter overflow"))?;
        if projected_edges > MAX_PROGRAM_EDGES {
            return Err(resource(&format!(
                "program exceeds edge budget {MAX_PROGRAM_EDGES}"
            )));
        }
        self.depths
            .try_reserve(1)
            .map_err(|_| resource("unable to reserve parser depth table"))?;
        self.edges = committed_edges;
        let expression = Arc::new(expression);
        self.depths.insert(Arc::as_ptr(&expression) as usize, depth);
        Ok(expression)
    }

    fn binary_operator(&self) -> Option<(u8, String, bool)> {
        match self.peek() {
            Tok::Op(spelling) => match spelling.as_str() {
                "|" => Some((1, spelling.clone(), false)),
                "&" => Some((2, spelling.clone(), false)),
                ">" | ">=" | "<" | "<=" | "==" | "!=" => Some((3, spelling.clone(), false)),
                "+" | "-" => Some((4, spelling.clone(), false)),
                "*" | "/" => Some((5, spelling.clone(), false)),
                "^" => Some((7, spelling.clone(), true)),
                _ => None,
            },
            Tok::Ident(spelling) if spelling == "or" || spelling == "and" => Some((
                if spelling == "or" { 1 } else { 2 },
                spelling.clone(),
                false,
            )),
            Tok::Ident(spelling)
                if matches!(spelling.as_str(), "gt" | "ge" | "lt" | "le" | "eq" | "ne") =>
            {
                Some((3, spelling.clone(), false))
            }
            _ => None,
        }
    }

    pub(super) fn parse_expr(&mut self, minimum_precedence: u8) -> Result<Arc<Expr>, FactorError> {
        let mut tasks = vec![Task::ParseExpr(minimum_precedence)];
        let mut values = ValueStack::new();
        while let Some(task) = tasks.pop() {
            match task {
                Task::ParseExpr(precedence) => {
                    tasks.push(Task::ContinueExpr(precedence));
                    tasks.push(Task::ParsePrefix);
                }
                Task::ContinueExpr(precedence) => {
                    let left = values.pop_parsed()?;
                    let Some((operator_precedence, spelling, right_associative)) =
                        self.binary_operator()
                    else {
                        values.push_with(left.expr, left.surface);
                        continue;
                    };
                    if operator_precedence < precedence {
                        values.push_with(left.expr, left.surface);
                        continue;
                    }
                    let is_comparison = operator_precedence == 3;
                    if is_comparison {
                        match left.surface {
                            SurfaceForm::UnparenComparison => {
                                return Err(parse_error(
                                    "ambiguous chained comparison; add explicit parentheses such as '(a > b) & (b > c)' or '(a > b) > c'",
                                ));
                            }
                            SurfaceForm::UnparenNot => {
                                return Err(parse_error(
                                    "ambiguous unparenthesized logical negation in comparison; add explicit parentheses such as 'not(a > b)' or '(not a) > b'",
                                ));
                            }
                            SurfaceForm::Atom | SurfaceForm::OtherInfix => {}
                        }
                    }
                    self.next();
                    let op = self.resolve_operator(&spelling)?;
                    let right_precedence = if right_associative {
                        operator_precedence
                    } else {
                        operator_precedence + 1
                    };
                    tasks.push(Task::ContinueExpr(precedence));
                    tasks.push(Task::BuildBinary {
                        left: left.expr,
                        op,
                        is_comparison,
                    });
                    tasks.push(Task::ParseExpr(right_precedence));
                }
                Task::BuildBinary {
                    left,
                    op,
                    is_comparison,
                } => {
                    let right = values.pop_parsed()?;
                    if is_comparison {
                        match right.surface {
                            SurfaceForm::UnparenComparison => {
                                return Err(parse_error(
                                    "ambiguous chained comparison; add explicit parentheses such as '(a > b) & (b > c)' or 'a > (b > c)'",
                                ));
                            }
                            SurfaceForm::UnparenNot => {
                                return Err(parse_error(
                                    "ambiguous unparenthesized logical negation in comparison; add explicit parentheses such as 'a > (not b)' or 'a > not(b)'",
                                ));
                            }
                            SurfaceForm::Atom | SurfaceForm::OtherInfix => {}
                        }
                    }
                    let surface = if is_comparison {
                        SurfaceForm::UnparenComparison
                    } else {
                        SurfaceForm::OtherInfix
                    };
                    values.push_with(
                        self.allocate(
                            Expr::Binary {
                                left,
                                op,
                                right: right.expr,
                            },
                            2,
                        )?,
                        surface,
                    );
                }
                Task::BuildUnary { op, fold_zero } => {
                    let expression = values.pop_expr()?;
                    let surface = if op == "not" {
                        SurfaceForm::UnparenNot
                    } else {
                        SurfaceForm::OtherInfix
                    };
                    if fold_zero
                        && let Expr::Literal(Literal::Float(value)) = expression.as_ref()
                        && *value == 0.0
                    {
                        if value.is_sign_negative() {
                            values.push_with(
                                self.allocate(Expr::Literal(Literal::Float(0.0)), 0)?,
                                surface,
                            );
                        } else {
                            values.push_with(expression, surface);
                        }
                    } else if fold_zero
                        && matches!(expression.as_ref(), Expr::Literal(Literal::Integer(0)))
                    {
                        values.push_with(expression, surface);
                    } else {
                        values.push_with(
                            self.allocate(
                                Expr::Unary {
                                    op,
                                    expr: expression,
                                },
                                1,
                            )?,
                            surface,
                        );
                    }
                }
                Task::CloseParen => {
                    self.expect_token(Tok::RParen, "')'")?;
                    let inner = values.pop_expr()?;
                    values.push(inner);
                }
                Task::Expect(token, description) => self.expect_token(token, description)?,
                Task::BuildConditional => {
                    let else_expr = values.pop_expr()?;
                    let then_expr = values.pop_expr()?;
                    let condition = values.pop_expr()?;
                    values.push(self.allocate(
                        Expr::Conditional {
                            condition,
                            then_expr,
                            else_expr,
                        },
                        3,
                    )?);
                }
                Task::FinishAlign => {
                    let expression = values.pop_expr()?;
                    self.expect_token(Tok::Comma, "',' in align")?;
                    let rule = match self.next() {
                        Tok::Ident(rule) => parse_rule(&rule)
                            .ok_or_else(|| parse_error(&format!("unknown align rule '{rule}'")))?,
                        _ => return Err(parse_error("align() expects a rule name")),
                    };
                    self.expect_token(Tok::Comma, "',' in align")?;
                    let target = self.parse_frequency()?;
                    self.expect_token(Tok::RParen, "')' after align")?;
                    values.push(self.allocate(
                        Expr::Align {
                            expr: expression,
                            rule,
                            target,
                        },
                        1,
                    )?);
                }
                Task::FinishGroupBy => {
                    let expression = values.pop_expr()?;
                    let mut keys = Vec::new();
                    loop {
                        self.expect_token(Tok::Comma, "',' in group_by")?;
                        match self.next() {
                            Tok::FreqWord(word) => {
                                let frequency = parse_freq(&word).ok_or_else(|| {
                                    parse_error(&format!("unknown frequency '{word}' in group_by"))
                                })?;
                                keys.push(GroupKeyDecl::Frequency(frequency));
                            }
                            Tok::Field(field) => {
                                let (prefix, name) = field.split_once(':').ok_or_else(|| {
                                    parse_error(&format!(
                                        "malformed frequency-prefixed field '{field}' in group_by"
                                    ))
                                })?;
                                let frequency = parse_freq(prefix).ok_or_else(|| {
                                    parse_error(&format!(
                                        "unknown frequency prefix '{prefix}' in group_by"
                                    ))
                                })?;
                                keys.push(GroupKeyDecl::Field(FieldName(format!(
                                    "{}:{name}",
                                    freq_str(frequency)
                                ))));
                            }
                            Tok::Ident(field) => keys.push(GroupKeyDecl::Field(FieldName(field))),
                            _ => {
                                return Err(parse_error(
                                    "group_by() key must be a field or frequency",
                                ));
                            }
                        }
                        if self.peek() == &Tok::RParen {
                            break;
                        }
                    }
                    self.expect_token(Tok::RParen, "')' after group_by")?;
                    values.push(self.allocate(
                        Expr::GroupBy {
                            expr: expression,
                            keys,
                        },
                        1,
                    )?);
                }
                Task::FinishVectorReduce(op) => {
                    let expression = values.pop_expr()?;
                    self.expect_token(Tok::RParen, "')' after vec reduce")?;
                    values.push(self.allocate(
                        Expr::VectorReduce {
                            expr: expression,
                            op,
                        },
                        1,
                    )?);
                }
                Task::FinishVectorIndex => {
                    let expression = values.pop_expr()?;
                    self.expect_token(Tok::Comma, "',' in vec_index")?;
                    let mut open_parens = 0usize;
                    while self.peek() == &Tok::LParen {
                        self.next();
                        open_parens += 1;
                    }
                    let index = match self.next() {
                        Tok::Num(number) if !number.contains('.') => number
                            .parse::<usize>()
                            .map_err(|_| parse_error(&format!("invalid vec_index '{number}'")))?,
                        _ => {
                            return Err(parse_error(
                                "vec_index() index must be a non-negative integer literal",
                            ));
                        }
                    };
                    for _ in 0..open_parens {
                        if self.next() != Tok::RParen {
                            return Err(parse_error("expected ')' after vec_index index"));
                        }
                    }
                    self.expect_token(Tok::RParen, "')' after vec_index")?;
                    values.push(self.allocate(
                        Expr::VectorIndex {
                            expr: expression,
                            index,
                        },
                        1,
                    )?);
                }
                Task::ParseCallArg { name, args } => {
                    if (((matches!(name.as_str(), "cs_regresi" | "cs_neutralize")
                        || is_multi_reg_op(&name))
                        && args.len() == 1)
                        || (name == "cs_orth" && args.len() == 2))
                        && self.peek() == &Tok::LBracket
                    {
                        self.next();
                        if self.peek() == &Tok::RBracket {
                            return Err(parse_error(&format!(
                                "{name} covariate list [...] must not be empty"
                            )));
                        }
                        tasks.push(Task::ParseBracketListItem { name, args });
                    } else {
                        tasks.push(Task::FinishCallArg { name, args });
                        tasks.push(Task::ParseExpr(0));
                    }
                }
                Task::ParseBracketListItem { name, args } => {
                    tasks.push(Task::FinishBracketListItem { name, args });
                    tasks.push(Task::ParseExpr(0));
                }
                Task::FinishBracketListItem { name, mut args } => {
                    let argument = values.pop_expr()?;
                    let next_pending = self
                        .pending_call_edges
                        .checked_add(1)
                        .ok_or_else(|| resource("call argument counter overflow"))?;
                    let projected_edges = self
                        .edges
                        .checked_add(next_pending)
                        .ok_or_else(|| resource("call projected-edge counter overflow"))?;
                    if projected_edges > MAX_PROGRAM_EDGES {
                        return Err(resource(&format!(
                            "call exceeds edge budget {MAX_PROGRAM_EDGES}"
                        )));
                    }
                    if self.nodes >= MAX_PROGRAM_NODES {
                        return Err(resource(&format!(
                            "program exceeds node budget {MAX_PROGRAM_NODES}"
                        )));
                    }
                    let argument_depth = self
                        .depths
                        .get(&(Arc::as_ptr(&argument) as usize))
                        .copied()
                        .ok_or_else(|| resource("call argument depth is absent"))?;
                    if argument_depth
                        .checked_add(1)
                        .ok_or_else(|| resource("call depth counter overflow"))?
                        > MAX_PROGRAM_DEPTH
                    {
                        return Err(resource(&format!(
                            "call exceeds depth budget {MAX_PROGRAM_DEPTH}"
                        )));
                    }
                    args.try_reserve(1)
                        .map_err(|_| resource("unable to reserve call argument buffer"))?;
                    args.push(argument);
                    self.pending_call_edges = next_pending;
                    if self.peek() == &Tok::Comma {
                        self.next();
                        tasks.push(Task::ParseBracketListItem { name, args });
                    } else {
                        self.expect_token(Tok::RBracket, "']' after covariate list")?;
                        if is_multi_reg_op(&name) {
                            if self.peek() != &Tok::Comma {
                                return Err(parse_error(&format!(
                                    "{name}(y, [...], ...) requires trailing arguments after covariate list"
                                )));
                            }
                            self.next();
                            let y = args.remove(0);
                            tasks.push(Task::ParseMultiRegTrailingArg {
                                name,
                                y,
                                regressors: args,
                                trailing: Vec::new(),
                            });
                        } else if self.peek() == &Tok::Comma {
                            if name != "cs_regresi" {
                                return Err(parse_error(&format!(
                                    "{name}(...) does not accept a min_obs argument after [...]"
                                )));
                            }
                            self.next();
                            tasks.push(Task::FinishCsRegresiMinObs { args });
                            tasks.push(Task::ParseExpr(0));
                        } else {
                            self.expect_token(Tok::RParen, "')' after call")?;
                            values.push(self.finish_call(name, args)?);
                        }
                    }
                }
                Task::ParseMultiRegTrailingArg {
                    name,
                    y,
                    regressors,
                    trailing,
                } => {
                    tasks.push(Task::FinishMultiRegTrailingArg {
                        name,
                        y,
                        regressors,
                        trailing,
                    });
                    tasks.push(Task::ParseExpr(0));
                }
                Task::FinishMultiRegTrailingArg {
                    name,
                    y,
                    regressors,
                    mut trailing,
                } => {
                    let argument = values.pop_expr()?;
                    let next_pending = self
                        .pending_call_edges
                        .checked_add(1)
                        .ok_or_else(|| resource("call argument counter overflow"))?;
                    let projected_edges = self
                        .edges
                        .checked_add(next_pending)
                        .ok_or_else(|| resource("call projected-edge counter overflow"))?;
                    if projected_edges > MAX_PROGRAM_EDGES {
                        return Err(resource(&format!(
                            "call exceeds edge budget {MAX_PROGRAM_EDGES}"
                        )));
                    }
                    if self.nodes >= MAX_PROGRAM_NODES {
                        return Err(resource(&format!(
                            "program exceeds node budget {MAX_PROGRAM_NODES}"
                        )));
                    }
                    let argument_depth = self
                        .depths
                        .get(&(Arc::as_ptr(&argument) as usize))
                        .copied()
                        .ok_or_else(|| resource("call argument depth is absent"))?;
                    if argument_depth
                        .checked_add(1)
                        .ok_or_else(|| resource("call depth counter overflow"))?
                        > MAX_PROGRAM_DEPTH
                    {
                        return Err(resource(&format!(
                            "call exceeds depth budget {MAX_PROGRAM_DEPTH}"
                        )));
                    }
                    trailing
                        .try_reserve(1)
                        .map_err(|_| resource("unable to reserve call argument buffer"))?;
                    trailing.push(argument);
                    self.pending_call_edges = next_pending;
                    if self.peek() == &Tok::Comma {
                        self.next();
                        tasks.push(Task::ParseMultiRegTrailingArg {
                            name,
                            y,
                            regressors,
                            trailing,
                        });
                    } else {
                        self.expect_token(Tok::RParen, "')' after call")?;
                        values
                            .push(self.finish_bracketed_multi_reg(name, y, regressors, trailing)?);
                    }
                }
                Task::FinishCsRegresiMinObs { mut args } => {
                    let min_obs = values.pop_expr()?;
                    let next_pending = self
                        .pending_call_edges
                        .checked_add(1)
                        .ok_or_else(|| resource("call argument counter overflow"))?;
                    let projected_edges = self
                        .edges
                        .checked_add(next_pending)
                        .ok_or_else(|| resource("call projected-edge counter overflow"))?;
                    if projected_edges > MAX_PROGRAM_EDGES {
                        return Err(resource(&format!(
                            "call exceeds edge budget {MAX_PROGRAM_EDGES}"
                        )));
                    }
                    if self.nodes >= MAX_PROGRAM_NODES {
                        return Err(resource(&format!(
                            "program exceeds node budget {MAX_PROGRAM_NODES}"
                        )));
                    }
                    let argument_depth = self
                        .depths
                        .get(&(Arc::as_ptr(&min_obs) as usize))
                        .copied()
                        .ok_or_else(|| resource("call argument depth is absent"))?;
                    if argument_depth
                        .checked_add(1)
                        .ok_or_else(|| resource("call depth counter overflow"))?
                        > MAX_PROGRAM_DEPTH
                    {
                        return Err(resource(&format!(
                            "call exceeds depth budget {MAX_PROGRAM_DEPTH}"
                        )));
                    }
                    args.try_reserve(1)
                        .map_err(|_| resource("unable to reserve call argument buffer"))?;
                    args.insert(1, min_obs);
                    self.pending_call_edges = next_pending;
                    self.expect_token(Tok::RParen, "')' after cs_regresi")?;
                    let op = self.resolve_operator("cs_regresi_min")?;
                    values.push(self.finish_call(op, args)?);
                }
                Task::FinishCallArg { name, mut args } => {
                    let argument = values.pop_expr()?;
                    let next_pending = self
                        .pending_call_edges
                        .checked_add(1)
                        .ok_or_else(|| resource("call argument counter overflow"))?;
                    let projected_edges = self
                        .edges
                        .checked_add(next_pending)
                        .ok_or_else(|| resource("call projected-edge counter overflow"))?;
                    if projected_edges > MAX_PROGRAM_EDGES {
                        return Err(resource(&format!(
                            "call exceeds edge budget {MAX_PROGRAM_EDGES}"
                        )));
                    }
                    if self.nodes >= MAX_PROGRAM_NODES {
                        return Err(resource(&format!(
                            "program exceeds node budget {MAX_PROGRAM_NODES}"
                        )));
                    }
                    let argument_depth = self
                        .depths
                        .get(&(Arc::as_ptr(&argument) as usize))
                        .copied()
                        .ok_or_else(|| resource("call argument depth is absent"))?;
                    if argument_depth
                        .checked_add(1)
                        .ok_or_else(|| resource("call depth counter overflow"))?
                        > MAX_PROGRAM_DEPTH
                    {
                        return Err(resource(&format!(
                            "call exceeds depth budget {MAX_PROGRAM_DEPTH}"
                        )));
                    }
                    args.try_reserve(1)
                        .map_err(|_| resource("unable to reserve call argument buffer"))?;
                    args.push(argument);
                    self.pending_call_edges = next_pending;
                    if self.peek() == &Tok::Comma {
                        self.next();
                        tasks.push(Task::ParseCallArg { name, args });
                    } else {
                        self.expect_token(Tok::RParen, "')' after call")?;
                        values.push(self.finish_call(name, args)?);
                    }
                }
                Task::ParsePrefix => self.parse_prefix(&mut tasks, &mut values)?,
            }
        }
        let value = values
            .pop_expr()
            .map_err(|_| parse_error("parser operand stack is unbalanced"))?;
        if !values.is_empty() {
            return Err(parse_error("parser operand stack is unbalanced"));
        }
        Ok(value)
    }

    fn parse_prefix(
        &mut self,
        tasks: &mut Vec<Task>,
        values: &mut ValueStack,
    ) -> Result<(), FactorError> {
        match self.next() {
            Tok::Num(number) => {
                let expression =
                    if number.contains('.') || number.contains('e') || number.contains('E') {
                        let value: f64 = number.parse().map_err(|_| {
                            parse_error(&format!("invalid float literal '{number}'"))
                        })?;
                        if !value.is_finite() {
                            return Err(FactorError::Numerical {
                                detail: format!("non-finite literal '{number}'"),
                            });
                        }
                        Expr::Literal(Literal::Float(value))
                    } else {
                        Expr::Literal(Literal::Integer(number.parse().map_err(|_| {
                            parse_error(&format!("invalid integer literal '{number}'"))
                        })?))
                    };
                values.push(self.allocate(expression, 0)?);
            }
            Tok::Str(text) => {
                let hash = alfars_core::ids::stable_category_hash_i64(&text);
                self.string_literals
                    .entry(hash)
                    .or_insert_with(|| Arc::from(text));
                values.push(self.allocate(Expr::Literal(Literal::Integer(hash)), 0)?);
            }
            Tok::FreqWord(word) => {
                return Err(parse_error(&format!(
                    "frequency literal '{word}' is only valid in align() targets and group_by() keys"
                )));
            }
            Tok::Field(field) => {
                let (prefix, name) = field.split_once(':').ok_or_else(|| {
                    parse_error(&format!("malformed frequency-prefixed field '{field}'"))
                })?;
                let freq = parse_freq(prefix)
                    .ok_or_else(|| parse_error(&format!("unknown frequency prefix '{prefix}'")))?;
                values.push(self.allocate(Expr::Column(format!("{}:{name}", freq_str(freq))), 0)?);
            }
            Tok::Ident(name) => {
                if self.peek() != &Tok::LParen
                    && let Some((_, binding)) =
                        self.scope.iter().rev().find(|(bound, _)| bound == &name)
                {
                    values.push(Arc::clone(binding));
                    return Ok(());
                }
                match name.as_str() {
                    "not" if self.peek() != &Tok::LParen => {
                        let op = self.resolve_operator(&name)?;
                        tasks.push(Task::BuildUnary {
                            op,
                            fold_zero: false,
                        });
                        tasks.push(Task::ParseExpr(6));
                    }
                    "if" => {
                        self.expect_token(Tok::LParen, "'(' after if")?;
                        tasks.push(Task::BuildConditional);
                        tasks.push(Task::Expect(Tok::RParen, "')' after if"));
                        tasks.push(Task::ParseExpr(0));
                        tasks.push(Task::Expect(Tok::Comma, "',' in if"));
                        tasks.push(Task::ParseExpr(0));
                        tasks.push(Task::Expect(Tok::Comma, "',' in if"));
                        tasks.push(Task::ParseExpr(0));
                    }
                    "vec" => {
                        self.expect_token(Tok::LParen, "'(' after vec")?;
                        let field = match self.next() {
                            Tok::Ident(field) => field,
                            _ => return Err(parse_error("vec() expects a field identifier")),
                        };
                        self.expect_token(Tok::RParen, "')' after vec")?;
                        values.push(self.allocate(Expr::VectorInput(field), 0)?);
                    }
                    "align" => {
                        self.expect_token(Tok::LParen, "'(' after align")?;
                        tasks.push(Task::FinishAlign);
                        tasks.push(Task::ParseExpr(0));
                    }
                    "group_by" => {
                        self.expect_token(Tok::LParen, "'(' after group_by")?;
                        tasks.push(Task::FinishGroupBy);
                        tasks.push(Task::ParseExpr(0));
                    }
                    "true" if self.peek() != &Tok::LParen => {
                        values.push(self.allocate(Expr::Literal(Literal::Boolean(true)), 0)?);
                    }
                    "false" if self.peek() != &Tok::LParen => {
                        values.push(self.allocate(Expr::Literal(Literal::Boolean(false)), 0)?);
                    }
                    "null" | "nan" | "NaN" if self.peek() != &Tok::LParen => {
                        values.push(self.allocate(Expr::Literal(Literal::Null), 0)?);
                    }
                    "in_universe" if self.peek() == &Tok::LParen => {
                        self.next();
                        let univ_name = match self.next() {
                            Tok::Str(u) | Tok::Ident(u) => u,
                            _ => {
                                return Err(parse_error(
                                    "in_universe(...) expects a universe name string literal",
                                ));
                            }
                        };
                        if univ_name.trim().is_empty() {
                            return Err(parse_error(
                                "in_universe(...) expects a non-empty universe name",
                            ));
                        }
                        if self.next() != Tok::RParen {
                            return Err(parse_error("expected ')' after in_universe(...)"));
                        }
                        values.push(self.allocate(
                            Expr::Column(format!("1d:__univ__{}", univ_name.trim())),
                            0,
                        )?);
                    }
                    _ if self.peek() == &Tok::Dot => {
                        self.next();
                        let member = match self.next() {
                            Tok::Ident(m) => m,
                            _ => return Err(parse_error("expected identifier after '.'")),
                        };
                        if member == "in_universe" && self.peek() == &Tok::LParen {
                            self.next();
                            let univ_name = match self.next() {
                                Tok::Str(u) | Tok::Ident(u) => u,
                                _ => {
                                    return Err(parse_error(
                                        "in_universe(...) expects a universe name string literal",
                                    ));
                                }
                            };
                            if univ_name.trim().is_empty() {
                                return Err(parse_error(
                                    "in_universe(...) expects a non-empty universe name",
                                ));
                            }
                            if self.next() != Tok::RParen {
                                return Err(parse_error("expected ')' after in_universe(...)"));
                            }
                            values.push(self.allocate(
                                Expr::Column(format!("1d:__fa_univ__{name}__{}", univ_name.trim())),
                                0,
                            )?);
                        } else {
                            values.push(
                                self.allocate(
                                    Expr::Column(format!("1d:__fa__{name}__{member}")),
                                    0,
                                )?,
                            );
                        }
                    }
                    _ if self.peek() != &Tok::LParen => {
                        values.push(self.allocate(Expr::Column(format!("1d:{name}")), 0)?);
                    }
                    _ => self.start_registered_call(name, tasks, values)?,
                }
            }
            Tok::Op(spelling) if spelling == "-" || spelling == "~" => {
                let (lookup, fold_zero) = if spelling == "-" {
                    ("neg", true)
                } else {
                    (spelling.as_str(), false)
                };
                let op = self.resolve_operator(lookup)?;
                tasks.push(Task::BuildUnary { op, fold_zero });
                tasks.push(Task::ParseExpr(6));
            }
            Tok::LParen => {
                tasks.push(Task::CloseParen);
                tasks.push(Task::ParseExpr(0));
            }
            other => return Err(parse_error(&format!("unexpected token {other:?}"))),
        }
        Ok(())
    }

    fn start_registered_call(
        &mut self,
        spelling: String,
        tasks: &mut Vec<Task>,
        values: &mut ValueStack,
    ) -> Result<(), FactorError> {
        let name = if self.allow_label_ops && is_label_fwd_op(&spelling) {
            spelling
        } else {
            self.resolve_operator(&spelling)?
        };
        self.expect_token(Tok::LParen, "'(' after operator name")?;
        let reduce = match name.as_str() {
            "vec_std" => Some(VecReduceOp::Std),
            "vec_mean" => Some(VecReduceOp::Mean),
            "vec_sum" => Some(VecReduceOp::Sum),
            "vec_min" => Some(VecReduceOp::Min),
            "vec_max" => Some(VecReduceOp::Max),
            "vec_count" => Some(VecReduceOp::Count),
            _ => None,
        };
        if let Some(op) = reduce {
            tasks.push(Task::FinishVectorReduce(op));
            tasks.push(Task::ParseExpr(0));
        } else if name == "vec_index" {
            tasks.push(Task::FinishVectorIndex);
            tasks.push(Task::ParseExpr(0));
        } else if self.peek() == &Tok::RParen {
            self.next();
            values.push(self.finish_call(name, Vec::new())?);
        } else {
            tasks.push(Task::ParseCallArg {
                name,
                args: Vec::new(),
            });
        }
        Ok(())
    }

    fn finish_call(
        &mut self,
        name: String,
        mut args: Vec<Arc<Expr>>,
    ) -> Result<Arc<Expr>, FactorError> {
        self.pending_call_edges = self
            .pending_call_edges
            .checked_sub(args.len())
            .ok_or_else(|| resource("call pending-edge counter underflow"))?;
        if (name == "and" || name == "or") && args.len() > 2 {
            let mut iter = args.into_iter();
            let Some(mut acc) = iter.next() else {
                return Err(parse_error("logical call missing initial argument"));
            };
            for right in iter {
                acc = self.allocate(
                    Expr::Binary {
                        left: acc,
                        op: name.clone(),
                        right,
                    },
                    2,
                )?;
            }
            return Ok(acc);
        }
        if is_elementwise_binary(&name) && args.len() == 2 {
            let mut iter = args.into_iter();
            let (Some(left), Some(right)) = (iter.next(), iter.next()) else {
                return Err(parse_error("binary call missing arguments"));
            };
            return self.allocate(
                Expr::Binary {
                    left,
                    op: name,
                    right,
                },
                2,
            );
        }
        if is_elementwise_unary(&name) && args.len() == 1 {
            let Some(expression) = args.pop() else {
                return Err(parse_error("unary call missing argument"));
            };
            if name == "neg"
                && let Expr::Literal(Literal::Float(value)) = expression.as_ref()
                && *value == 0.0
            {
                return if value.is_sign_negative() {
                    self.allocate(Expr::Literal(Literal::Float(0.0)), 0)
                } else {
                    Ok(expression)
                };
            }
            if name == "neg" && matches!(expression.as_ref(), Expr::Literal(Literal::Integer(0))) {
                return Ok(expression);
            }
            return self.allocate(
                Expr::Unary {
                    op: name,
                    expr: expression,
                },
                1,
            );
        }
        if is_multi_reg_op(&name) {
            return self.finish_unbracketed_multi_reg(name, args);
        }
        let edges = args.len();
        self.allocate(Expr::Call { name, args }, edges)
    }

    fn finish_bracketed_multi_reg(
        &mut self,
        name: String,
        y: Arc<Expr>,
        regressors: Vec<Arc<Expr>>,
        trailing: Vec<Arc<Expr>>,
    ) -> Result<Arc<Expr>, FactorError> {
        let raw_count = 1 + regressors.len() + trailing.len();
        self.pending_call_edges = self
            .pending_call_edges
            .checked_sub(raw_count)
            .ok_or_else(|| resource("call pending-edge counter underflow"))?;
        let k = regressors.len();
        let default_int = |parser: &mut Self, v: i64| -> Result<Arc<Expr>, FactorError> {
            parser.allocate(Expr::Literal(Literal::Integer(v)), 0)
        };
        let intercept_flag = |expr: &Expr| -> usize {
            if crate::checked::evaluate_parameter_literal(expr).and_then(|l| l.as_exact_i64())
                == Some(0)
            {
                0
            } else {
                1
            }
        };
        let mut normalized = Vec::with_capacity(k + 7);
        normalized.push(y);
        match name.as_str() {
            "ts_multi_ols_beta" => {
                let [w_arg, coef_arg, rest @ ..] = trailing.as_slice() else {
                    return Err(FactorError::ContractViolation {
                        detail: format!(
                            "ts_multi_ols_beta(y, [...], ...) expects 2 to 4 trailing args (w, coef_idx[, min_samples[, add_intercept]]), got {}",
                            trailing.len()
                        ),
                    });
                };
                if rest.len() > 2 {
                    return Err(FactorError::ContractViolation {
                        detail: format!(
                            "ts_multi_ols_beta(y, [...], ...) expects 2 to 4 trailing args (w, coef_idx[, min_samples[, add_intercept]]), got {}",
                            trailing.len()
                        ),
                    });
                }
                let w = Arc::clone(w_arg);
                let coef_idx = Arc::clone(coef_arg);
                let add_intercept = if let Some(ai) = rest.get(1) {
                    Arc::clone(ai)
                } else {
                    default_int(self, 1)?
                };
                let min_samples = if let Some(ms) = rest.first() {
                    Arc::clone(ms)
                } else {
                    let p = k + intercept_flag(&add_intercept);
                    default_int(self, (p + 1) as i64)?
                };
                normalized.extend([w, coef_idx, min_samples, add_intercept]);
            }
            "ts_multi_ols_resid" | "ts_multi_ols_rsquare" => {
                let [w_arg, rest @ ..] = trailing.as_slice() else {
                    return Err(FactorError::ContractViolation {
                        detail: format!(
                            "{name}(y, [...], ...) expects 1 to 3 trailing args (w[, min_samples[, add_intercept]]), got {}",
                            trailing.len()
                        ),
                    });
                };
                if rest.len() > 2 {
                    return Err(FactorError::ContractViolation {
                        detail: format!(
                            "{name}(y, [...], ...) expects 1 to 3 trailing args (w[, min_samples[, add_intercept]]), got {}",
                            trailing.len()
                        ),
                    });
                }
                let w = Arc::clone(w_arg);
                let add_intercept = if let Some(ai) = rest.get(1) {
                    Arc::clone(ai)
                } else {
                    default_int(self, 1)?
                };
                let min_samples = if let Some(ms) = rest.first() {
                    Arc::clone(ms)
                } else {
                    let p = k + intercept_flag(&add_intercept);
                    default_int(self, (p + 1) as i64)?
                };
                normalized.extend([w, min_samples, add_intercept]);
            }
            "ts_multi_wls_beta" => {
                let [weights_arg, w_arg, coef_arg, rest @ ..] = trailing.as_slice() else {
                    return Err(FactorError::ContractViolation {
                        detail: format!(
                            "ts_multi_wls_beta(y, [...], ...) expects 3 to 5 trailing args (weights, w, coef_idx[, min_samples[, add_intercept]]), got {}",
                            trailing.len()
                        ),
                    });
                };
                if rest.len() > 2 {
                    return Err(FactorError::ContractViolation {
                        detail: format!(
                            "ts_multi_wls_beta(y, [...], ...) expects 3 to 5 trailing args (weights, w, coef_idx[, min_samples[, add_intercept]]), got {}",
                            trailing.len()
                        ),
                    });
                }
                let weights = Arc::clone(weights_arg);
                let w = Arc::clone(w_arg);
                let coef_idx = Arc::clone(coef_arg);
                let add_intercept = if let Some(ai) = rest.get(1) {
                    Arc::clone(ai)
                } else {
                    default_int(self, 1)?
                };
                let min_samples = if let Some(ms) = rest.first() {
                    Arc::clone(ms)
                } else {
                    let p = k + intercept_flag(&add_intercept);
                    default_int(self, (p + 1) as i64)?
                };
                normalized.extend([weights, w, coef_idx, min_samples, add_intercept]);
            }
            "ts_multi_wls_resid" | "ts_multi_wls_rsquare" => {
                let [weights_arg, w_arg, rest @ ..] = trailing.as_slice() else {
                    return Err(FactorError::ContractViolation {
                        detail: format!(
                            "{name}(y, [...], ...) expects 2 to 4 trailing args (weights, w[, min_samples[, add_intercept]]), got {}",
                            trailing.len()
                        ),
                    });
                };
                if rest.len() > 2 {
                    return Err(FactorError::ContractViolation {
                        detail: format!(
                            "{name}(y, [...], ...) expects 2 to 4 trailing args (weights, w[, min_samples[, add_intercept]]), got {}",
                            trailing.len()
                        ),
                    });
                }
                let weights = Arc::clone(weights_arg);
                let w = Arc::clone(w_arg);
                let add_intercept = if let Some(ai) = rest.get(1) {
                    Arc::clone(ai)
                } else {
                    default_int(self, 1)?
                };
                let min_samples = if let Some(ms) = rest.first() {
                    Arc::clone(ms)
                } else {
                    let p = k + intercept_flag(&add_intercept);
                    default_int(self, (p + 1) as i64)?
                };
                normalized.extend([weights, w, min_samples, add_intercept]);
            }
            "cs_regbetas" => {
                let [coef_arg, rest @ ..] = trailing.as_slice() else {
                    return Err(FactorError::ContractViolation {
                        detail: format!(
                            "cs_regbetas(y, [...], ...) expects 1 to 3 trailing args (coef_idx[, min_obs[, add_intercept]]), got {}",
                            trailing.len()
                        ),
                    });
                };
                if rest.len() > 2 {
                    return Err(FactorError::ContractViolation {
                        detail: format!(
                            "cs_regbetas(y, [...], ...) expects 1 to 3 trailing args (coef_idx[, min_obs[, add_intercept]]), got {}",
                            trailing.len()
                        ),
                    });
                }
                let coef_idx = Arc::clone(coef_arg);
                let min_obs = if let Some(mo) = rest.first() {
                    Arc::clone(mo)
                } else {
                    default_int(self, 30)?
                };
                let add_intercept = if let Some(ai) = rest.get(1) {
                    Arc::clone(ai)
                } else {
                    default_int(self, 1)?
                };
                normalized.extend([coef_idx, min_obs, add_intercept]);
            }
            _ => {
                return Err(FactorError::ContractViolation {
                    detail: format!("unknown multi-regression operator '{name}'"),
                });
            }
        }
        normalized.extend(regressors);
        let edges = normalized.len();
        self.allocate(
            Expr::Call {
                name,
                args: normalized,
            },
            edges,
        )
    }

    fn finish_unbracketed_multi_reg(
        &mut self,
        name: String,
        mut args: Vec<Arc<Expr>>,
    ) -> Result<Arc<Expr>, FactorError> {
        let is_int_lit = |expr: &Expr| -> bool {
            crate::checked::evaluate_parameter_literal(expr)
                .and_then(|l| l.as_exact_i64())
                .is_some()
        };
        let default_int = |parser: &mut Self, v: i64| -> Result<Arc<Expr>, FactorError> {
            parser.allocate(Expr::Literal(Literal::Integer(v)), 0)
        };
        let n = args.len();
        let mut normalized = Vec::with_capacity(n + 4);
        match name.as_str() {
            "ts_multi_ols_beta" => {
                let Some(y) = args.first().cloned() else {
                    return Err(FactorError::ContractViolation {
                        detail: format!(
                            "ts_multi_ols_beta expects at least 3 arguments (y, x1, ..., w[, coef_idx]), got {n}"
                        ),
                    });
                };
                if n < 3 {
                    return Err(FactorError::ContractViolation {
                        detail: format!(
                            "ts_multi_ols_beta expects at least 3 arguments (y, x1, ..., w[, coef_idx]), got {n}"
                        ),
                    });
                }
                let (w, coef_idx, regressors_end) = match (args.get(n - 2), args.get(n - 1)) {
                    (Some(a), Some(b)) if n >= 4 && is_int_lit(a) && is_int_lit(b) => {
                        (Arc::clone(a), Arc::clone(b), n - 2)
                    }
                    (_, Some(b)) => (Arc::clone(b), default_int(self, 1)?, n - 1),
                    _ => {
                        return Err(FactorError::ContractViolation {
                            detail: format!(
                                "ts_multi_ols_beta expects at least 3 arguments (y, x1, ..., w[, coef_idx]), got {n}"
                            ),
                        });
                    }
                };
                let k = regressors_end - 1;
                let min_samples = default_int(self, (k + 2) as i64)?;
                let add_intercept = default_int(self, 1)?;
                normalized.push(y);
                normalized.extend([w, coef_idx, min_samples, add_intercept]);
                normalized.extend(args.drain(1..regressors_end));
            }
            "ts_multi_ols_resid" | "ts_multi_ols_rsquare" => {
                let (Some(y), Some(w)) = (args.first().cloned(), args.last().cloned()) else {
                    return Err(FactorError::ContractViolation {
                        detail: format!(
                            "{name} expects at least 3 arguments (y, x1, ..., w), got {n}"
                        ),
                    });
                };
                if n < 3 {
                    return Err(FactorError::ContractViolation {
                        detail: format!(
                            "{name} expects at least 3 arguments (y, x1, ..., w), got {n}"
                        ),
                    });
                }
                let k = n - 2;
                let min_samples = default_int(self, (k + 2) as i64)?;
                let add_intercept = default_int(self, 1)?;
                normalized.push(y);
                normalized.extend([w, min_samples, add_intercept]);
                normalized.extend(args.drain(1..(n - 1)));
            }
            "ts_multi_wls_beta" => {
                let Some(y) = args.first().cloned() else {
                    return Err(FactorError::ContractViolation {
                        detail: format!(
                            "ts_multi_wls_beta expects at least 4 arguments (y, x1, ..., weights, w[, coef_idx]), got {n}"
                        ),
                    });
                };
                if n < 4 {
                    return Err(FactorError::ContractViolation {
                        detail: format!(
                            "ts_multi_wls_beta expects at least 4 arguments (y, x1, ..., weights, w[, coef_idx]), got {n}"
                        ),
                    });
                }
                let (weights, w, coef_idx, regressors_end) = match (
                    args.get(n - 3),
                    args.get(n - 2),
                    args.get(n - 1),
                ) {
                    (Some(wt), Some(a), Some(b)) if n >= 5 && is_int_lit(a) && is_int_lit(b) => {
                        (Arc::clone(wt), Arc::clone(a), Arc::clone(b), n - 3)
                    }
                    (_, Some(wt), Some(b)) => {
                        (Arc::clone(wt), Arc::clone(b), default_int(self, 1)?, n - 2)
                    }
                    _ => {
                        return Err(FactorError::ContractViolation {
                            detail: format!(
                                "ts_multi_wls_beta expects at least 4 arguments (y, x1, ..., weights, w[, coef_idx]), got {n}"
                            ),
                        });
                    }
                };
                let k = regressors_end - 1;
                let min_samples = default_int(self, (k + 2) as i64)?;
                let add_intercept = default_int(self, 1)?;
                normalized.push(y);
                normalized.extend([weights, w, coef_idx, min_samples, add_intercept]);
                normalized.extend(args.drain(1..regressors_end));
            }
            "ts_multi_wls_resid" | "ts_multi_wls_rsquare" => {
                if n < 4 {
                    return Err(FactorError::ContractViolation {
                        detail: format!(
                            "{name} expects at least 4 arguments (y, x1, ..., weights, w), got {n}"
                        ),
                    });
                }
                let (Some(y), Some(weights), Some(w)) = (
                    args.first().cloned(),
                    args.get(n - 2).cloned(),
                    args.get(n - 1).cloned(),
                ) else {
                    return Err(FactorError::ContractViolation {
                        detail: format!(
                            "{name} expects at least 4 arguments (y, x1, ..., weights, w), got {n}"
                        ),
                    });
                };
                let k = n - 3;
                let min_samples = default_int(self, (k + 2) as i64)?;
                let add_intercept = default_int(self, 1)?;
                normalized.push(y);
                normalized.extend([weights, w, min_samples, add_intercept]);
                normalized.extend(args.drain(1..(n - 2)));
            }
            "cs_regbetas" => {
                if n < 3 {
                    return Err(FactorError::ContractViolation {
                        detail: format!(
                            "cs_regbetas expects at least 3 arguments (y, x1, ..., coef_idx), got {n}"
                        ),
                    });
                }
                let max_trailing = (n - 2).min(3);
                let mut trailing_ints = 0usize;
                while trailing_ints < max_trailing
                    && args
                        .get(n - 1 - trailing_ints)
                        .is_some_and(|e| is_int_lit(e))
                {
                    trailing_ints += 1;
                }
                if trailing_ints == 0 {
                    return Err(FactorError::ContractViolation {
                        detail: "cs_regbetas requires integer coef_idx parameter".to_string(),
                    });
                }
                let regressors_end = n - trailing_ints;
                let (Some(y), Some(coef_idx)) =
                    (args.first().cloned(), args.get(regressors_end).cloned())
                else {
                    return Err(FactorError::ContractViolation {
                        detail: "cs_regbetas requires integer coef_idx parameter".to_string(),
                    });
                };
                let min_obs = if trailing_ints >= 2
                    && let Some(mo) = args.get(regressors_end + 1)
                {
                    Arc::clone(mo)
                } else {
                    default_int(self, 30)?
                };
                let add_intercept = if trailing_ints >= 3
                    && let Some(ai) = args.get(regressors_end + 2)
                {
                    Arc::clone(ai)
                } else {
                    default_int(self, 1)?
                };
                normalized.push(y);
                normalized.extend([coef_idx, min_obs, add_intercept]);
                normalized.extend(args.drain(1..regressors_end));
            }
            _ => {
                return Err(FactorError::ContractViolation {
                    detail: format!("unknown multi-regression operator '{name}'"),
                });
            }
        }
        let edges = normalized.len();
        self.allocate(
            Expr::Call {
                name,
                args: normalized,
            },
            edges,
        )
    }

    fn parse_frequency(&mut self) -> Result<Frequency, FactorError> {
        match self.next() {
            Tok::FreqWord(word) => {
                parse_freq(&word).ok_or_else(|| parse_error(&format!("unknown frequency '{word}'")))
            }
            _ => Err(parse_error("expected a frequency literal")),
        }
    }
}

pub(super) fn pop_value(values: &mut Vec<Arc<Expr>>) -> Result<Arc<Expr>, FactorError> {
    values
        .pop()
        .ok_or_else(|| parse_error("parser operand stack underflow"))
}
