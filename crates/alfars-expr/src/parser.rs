//! Explicit-stack factor-language parser (expr-surface §3.1; A-07/A-35).

use std::sync::Arc;

use alfars_core::ids::FieldName;
use alfars_core::time::Frequency;

use super::ast::{
    Expr, GroupKeyDecl, Literal, MAX_PROGRAM_DEPTH, MAX_PROGRAM_EDGES, MAX_PROGRAM_NODES,
    VecReduceOp, freq_str, is_reserved_binding_name, parse_freq, parse_rule, split_field,
};
use super::error::FactorError;
use super::operator::OperatorRegistry;

pub const MAX_SOURCE_BYTES: usize = 1_048_576;
pub const MAX_LEXICAL_TOKENS: usize = 80_000;

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(String),
    Str(String),
    FreqWord(String),
    Field(String),
    Ident(String),
    Op(String),
    Dot,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Semi,
    Newline,
    Assign,
    Eof,
}

fn push_token(tokens: &mut Vec<Tok>, token: Tok) -> Result<(), FactorError> {
    let next = tokens
        .len()
        .checked_add(1)
        .ok_or_else(|| resource("expression token counter overflow"))?;
    if next > MAX_LEXICAL_TOKENS {
        return Err(resource(&format!(
            "expression token count exceeds {MAX_LEXICAL_TOKENS}"
        )));
    }
    tokens
        .try_reserve(1)
        .map_err(|_| resource("unable to reserve expression token buffer"))?;
    tokens.push(token);
    Ok(())
}

fn lex(input: &str) -> Result<Vec<Tok>, FactorError> {
    if input.len() > MAX_SOURCE_BYTES {
        return Err(resource(&format!(
            "expression source exceeds {MAX_SOURCE_BYTES} UTF-8 bytes"
        )));
    }
    let mut chars = Vec::new();
    chars
        .try_reserve(input.len())
        .map_err(|_| resource("unable to reserve expression source buffer"))?;
    chars.extend(input.chars());
    let mut tokens = Vec::new();
    let mut index = 0;
    let mut parenthesis_depth = 0usize;
    while let Some(&character) = chars.get(index) {
        match character {
            ' ' | '\t' | '\r' => index += 1,
            '\n' => {
                let suppress = if parenthesis_depth > 0
                    || matches!(tokens.last(), Some(Tok::Op(_) | Tok::Assign))
                {
                    true
                } else if !matches!(tokens.last(), None | Some(Tok::Newline | Tok::Semi)) {
                    let mut next = index + 1;
                    while chars
                        .get(next)
                        .is_some_and(|c| matches!(c, ' ' | '\t' | '\r'))
                    {
                        next += 1;
                    }
                    chars.get(next).is_some_and(|&ch| {
                        matches!(ch, '+' | '*' | '/' | '^' | '&' | '|')
                            || (ch == '-' && matches!(chars.get(next + 1), Some(' ' | '\t')))
                    })
                } else {
                    false
                };
                if !suppress {
                    push_token(&mut tokens, Tok::Newline)?;
                }
                index += 1;
            }
            '(' => {
                push_token(&mut tokens, Tok::LParen)?;
                parenthesis_depth = parenthesis_depth.saturating_add(1);
                index += 1;
            }
            ')' => {
                push_token(&mut tokens, Tok::RParen)?;
                parenthesis_depth = parenthesis_depth.saturating_sub(1);
                index += 1;
            }
            '[' => {
                push_token(&mut tokens, Tok::LBracket)?;
                parenthesis_depth = parenthesis_depth.saturating_add(1);
                index += 1;
            }
            ']' => {
                push_token(&mut tokens, Tok::RBracket)?;
                parenthesis_depth = parenthesis_depth.saturating_sub(1);
                index += 1;
            }
            ',' => {
                push_token(&mut tokens, Tok::Comma)?;
                index += 1;
            }
            ';' => {
                push_token(&mut tokens, Tok::Semi)?;
                index += 1;
            }
            '#' => {
                while chars.get(index).is_some_and(|&c| c != '\n') {
                    index += 1;
                }
            }
            '=' | '>' | '<' | '!' => {
                let paired = chars.get(index + 1) == Some(&'=');
                let spelling = if paired {
                    let spelling = format!("{character}=");
                    index += 2;
                    spelling
                } else {
                    index += 1;
                    character.to_string()
                };
                if spelling == "=" {
                    push_token(&mut tokens, Tok::Assign)?;
                } else {
                    push_token(&mut tokens, Tok::Op(spelling))?;
                }
            }
            '+' | '-' | '*' | '/' | '^' | '&' | '|' | '~' => {
                push_token(&mut tokens, Tok::Op(character.to_string()))?;
                index += 1;
            }
            '.' => {
                push_token(&mut tokens, Tok::Dot)?;
                index += 1;
            }
            '"' | '\'' => {
                let quote = character;
                index += 1;
                let mut out = String::new();
                let mut closed = false;
                while let Some(&ch) = chars.get(index) {
                    if ch == '\\'
                        && let Some(&esc_ch) = chars.get(index + 1)
                    {
                        index += 1;
                        let escaped = match esc_ch {
                            'n' => '\n',
                            't' => '\t',
                            'r' => '\r',
                            '\\' => '\\',
                            '"' => '"',
                            '\'' => '\'',
                            other => other,
                        };
                        out.push(escaped);
                        index += 1;
                        continue;
                    }
                    if ch == quote {
                        index += 1;
                        closed = true;
                        break;
                    }
                    out.push(ch);
                    index += 1;
                }
                if !closed {
                    return Err(parse_error("unterminated string literal"));
                }
                push_token(&mut tokens, Tok::Str(out))?;
            }
            '0'..='9' => {
                let start = index;
                while chars.get(index).is_some_and(char::is_ascii_digit) {
                    index += 1;
                }
                if chars.get(index) == Some(&'.') {
                    index += 1;
                    while chars.get(index).is_some_and(char::is_ascii_digit) {
                        index += 1;
                    }
                }
                if chars.get(index).is_some_and(|c| matches!(c, 'e' | 'E')) {
                    let mut exponent_end = index + 1;
                    if chars
                        .get(exponent_end)
                        .is_some_and(|c| matches!(c, '+' | '-'))
                    {
                        exponent_end += 1;
                    }
                    let exponent_start = exponent_end;
                    while chars.get(exponent_end).is_some_and(char::is_ascii_digit) {
                        exponent_end += 1;
                    }
                    if exponent_end > exponent_start {
                        index = exponent_end;
                    }
                }
                let digits: String = chars.get(start..index).unwrap_or_default().iter().collect();
                if chars.get(index).is_some_and(char::is_ascii_alphabetic) {
                    let word_start = index;
                    while chars.get(index).is_some_and(char::is_ascii_alphabetic) {
                        index += 1;
                    }
                    let word: String = chars
                        .get(word_start..index)
                        .unwrap_or_default()
                        .iter()
                        .collect();
                    let frequency = format!("{digits}{word}");
                    if chars.get(index) == Some(&':') {
                        index += 1;
                        if !chars
                            .get(index)
                            .is_some_and(|c| c.is_ascii_alphabetic() || *c == '_')
                        {
                            return Err(parse_error(
                                "expected field identifier after frequency prefix",
                            ));
                        }
                        let field_start = index;
                        while chars
                            .get(index)
                            .is_some_and(|c| c.is_ascii_alphanumeric() || *c == '_')
                        {
                            index += 1;
                        }
                        let field: String = chars
                            .get(field_start..index)
                            .unwrap_or_default()
                            .iter()
                            .collect();
                        push_token(&mut tokens, Tok::Field(format!("{frequency}:{field}")))?;
                    } else {
                        push_token(&mut tokens, Tok::FreqWord(frequency))?;
                    }
                } else {
                    push_token(&mut tokens, Tok::Num(digits))?;
                }
            }
            'A'..='Z' | 'a'..='z' | '_' => {
                let start = index;
                while chars
                    .get(index)
                    .is_some_and(|c| c.is_ascii_alphanumeric() || *c == '_')
                {
                    index += 1;
                }
                push_token(
                    &mut tokens,
                    Tok::Ident(chars.get(start..index).unwrap_or_default().iter().collect()),
                )?;
            }
            other => return Err(parse_error(&format!("unexpected character '{other}'"))),
        }
    }
    push_token(&mut tokens, Tok::Eof)?;
    Ok(tokens)
}

/// Collapse only redundant grouping pairs. Call delimiters remain intact.
fn collapse_redundant_parentheses(tokens: Vec<Tok>) -> Vec<Tok> {
    let mut matching = vec![None; tokens.len()];
    let mut stack = Vec::new();
    for (index, token) in tokens.iter().enumerate() {
        match token {
            Tok::LParen => stack.push(index),
            Tok::RParen => {
                if let Some(open) = stack.pop() {
                    if let Some(slot) = matching.get_mut(open) {
                        *slot = Some(index);
                    }
                    if let Some(slot) = matching.get_mut(index) {
                        *slot = Some(open);
                    }
                }
            }
            _ => {}
        }
    }
    let mut remove = vec![false; tokens.len()];
    for index in 0..tokens.len().saturating_sub(1) {
        if tokens.get(index) != Some(&Tok::LParen) || tokens.get(index + 1) != Some(&Tok::LParen) {
            continue;
        }
        if index > 0 && matches!(tokens.get(index - 1), Some(Tok::Ident(_))) {
            continue;
        }
        if let (Some(&Some(outer)), Some(&Some(inner))) =
            (matching.get(index), matching.get(index + 1))
            && inner.checked_add(1) == Some(outer)
        {
            if let Some(slot) = remove.get_mut(index) {
                *slot = true;
            }
            if let Some(slot) = remove.get_mut(outer) {
                *slot = true;
            }
        }
    }
    tokens
        .into_iter()
        .zip(remove)
        .filter_map(|(token, drop_tok)| (!drop_tok).then_some(token))
        .collect()
}

enum Task {
    ParseExpr(u8),
    ContinueExpr(u8),
    ParsePrefix,
    BuildBinary {
        left: Arc<Expr>,
        op: String,
    },
    BuildUnary {
        op: String,
        fold_zero: bool,
    },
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

struct Parser<'a> {
    tokens: Vec<Tok>,
    position: usize,
    registry: &'a OperatorRegistry,
    allow_label_ops: bool,
    scope: Vec<(String, Arc<Expr>)>,
    nodes: usize,
    edges: usize,
    pending_call_edges: usize,
    depths: std::collections::HashMap<usize, usize>,
    string_literals: std::collections::BTreeMap<i64, Arc<str>>,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> &Tok {
        self.tokens.get(self.position).unwrap_or(&Tok::Eof)
    }

    fn next(&mut self) -> Tok {
        let token = self.tokens.get(self.position).cloned().unwrap_or(Tok::Eof);
        if self.position + 1 < self.tokens.len() {
            self.position += 1;
        }
        token
    }

    fn expect(&mut self, token: Tok, description: &str) -> Result<(), FactorError> {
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

    fn allocate(&mut self, expression: Expr, child_edges: usize) -> Result<Arc<Expr>, FactorError> {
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

    fn parse_expr(&mut self, minimum_precedence: u8) -> Result<Arc<Expr>, FactorError> {
        let mut tasks = vec![Task::ParseExpr(minimum_precedence)];
        let mut values = Vec::new();
        while let Some(task) = tasks.pop() {
            match task {
                Task::ParseExpr(precedence) => {
                    tasks.push(Task::ContinueExpr(precedence));
                    tasks.push(Task::ParsePrefix);
                }
                Task::ContinueExpr(precedence) => {
                    let left = pop_value(&mut values)?;
                    let Some((operator_precedence, spelling, right_associative)) =
                        self.binary_operator()
                    else {
                        values.push(left);
                        continue;
                    };
                    if operator_precedence < precedence {
                        values.push(left);
                        continue;
                    }
                    self.next();
                    let op = self.resolve_operator(&spelling)?;
                    let right_precedence = if right_associative {
                        operator_precedence
                    } else {
                        operator_precedence + 1
                    };
                    tasks.push(Task::ContinueExpr(precedence));
                    tasks.push(Task::BuildBinary { left, op });
                    tasks.push(Task::ParseExpr(right_precedence));
                }
                Task::BuildBinary { left, op } => {
                    let right = pop_value(&mut values)?;
                    values.push(self.allocate(Expr::Binary { left, op, right }, 2)?);
                }
                Task::BuildUnary { op, fold_zero } => {
                    let expression = pop_value(&mut values)?;
                    if fold_zero
                        && let Expr::Literal(Literal::Float(value)) = expression.as_ref()
                        && *value == 0.0
                    {
                        if value.is_sign_negative() {
                            values.push(self.allocate(Expr::Literal(Literal::Float(0.0)), 0)?);
                        } else {
                            values.push(expression);
                        }
                    } else if fold_zero
                        && matches!(expression.as_ref(), Expr::Literal(Literal::Integer(0)))
                    {
                        values.push(expression);
                    } else {
                        values.push(self.allocate(
                            Expr::Unary {
                                op,
                                expr: expression,
                            },
                            1,
                        )?);
                    }
                }
                Task::Expect(token, description) => self.expect(token, description)?,
                Task::BuildConditional => {
                    let else_expr = pop_value(&mut values)?;
                    let then_expr = pop_value(&mut values)?;
                    let condition = pop_value(&mut values)?;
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
                    let expression = pop_value(&mut values)?;
                    self.expect(Tok::Comma, "',' in align")?;
                    let rule = match self.next() {
                        Tok::Ident(rule) => parse_rule(&rule)
                            .ok_or_else(|| parse_error(&format!("unknown align rule '{rule}'")))?,
                        _ => return Err(parse_error("align() expects a rule name")),
                    };
                    self.expect(Tok::Comma, "',' in align")?;
                    let target = self.parse_frequency()?;
                    self.expect(Tok::RParen, "')' after align")?;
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
                    let expression = pop_value(&mut values)?;
                    let mut keys = Vec::new();
                    loop {
                        self.expect(Tok::Comma, "',' in group_by")?;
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
                    self.expect(Tok::RParen, "')' after group_by")?;
                    values.push(self.allocate(
                        Expr::GroupBy {
                            expr: expression,
                            keys,
                        },
                        1,
                    )?);
                }
                Task::FinishVectorReduce(op) => {
                    let expression = pop_value(&mut values)?;
                    self.expect(Tok::RParen, "')' after vec reduce")?;
                    values.push(self.allocate(
                        Expr::VectorReduce {
                            expr: expression,
                            op,
                        },
                        1,
                    )?);
                }
                Task::FinishVectorIndex => {
                    let expression = pop_value(&mut values)?;
                    self.expect(Tok::Comma, "',' in vec_index")?;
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
                    self.expect(Tok::RParen, "')' after vec_index")?;
                    values.push(self.allocate(
                        Expr::VectorIndex {
                            expr: expression,
                            index,
                        },
                        1,
                    )?);
                }
                Task::ParseCallArg { name, args } => {
                    if (matches!(name.as_str(), "cs_regresi" | "cs_neutralize")
                        || is_multi_reg_op(&name))
                        && args.len() == 1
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
                    let argument = pop_value(&mut values)?;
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
                        self.expect(Tok::RBracket, "']' after covariate list")?;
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
                            self.expect(Tok::RParen, "')' after call")?;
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
                    let argument = pop_value(&mut values)?;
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
                        self.expect(Tok::RParen, "')' after call")?;
                        values
                            .push(self.finish_bracketed_multi_reg(name, y, regressors, trailing)?);
                    }
                }
                Task::FinishCsRegresiMinObs { mut args } => {
                    let min_obs = pop_value(&mut values)?;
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
                    self.expect(Tok::RParen, "')' after cs_regresi")?;
                    let op = self.resolve_operator("cs_regresi_min")?;
                    values.push(self.finish_call(op, args)?);
                }
                Task::FinishCallArg { name, mut args } => {
                    let argument = pop_value(&mut values)?;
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
                        self.expect(Tok::RParen, "')' after call")?;
                        values.push(self.finish_call(name, args)?);
                    }
                }
                Task::ParsePrefix => self.parse_prefix(&mut tasks, &mut values)?,
            }
        }
        let Some(value) = values.pop() else {
            return Err(parse_error("parser operand stack is unbalanced"));
        };
        if !values.is_empty() {
            return Err(parse_error("parser operand stack is unbalanced"));
        }
        Ok(value)
    }

    fn parse_prefix(
        &mut self,
        tasks: &mut Vec<Task>,
        values: &mut Vec<Arc<Expr>>,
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
                        self.expect(Tok::LParen, "'(' after if")?;
                        tasks.push(Task::BuildConditional);
                        tasks.push(Task::Expect(Tok::RParen, "')' after if"));
                        tasks.push(Task::ParseExpr(0));
                        tasks.push(Task::Expect(Tok::Comma, "',' in if"));
                        tasks.push(Task::ParseExpr(0));
                        tasks.push(Task::Expect(Tok::Comma, "',' in if"));
                        tasks.push(Task::ParseExpr(0));
                    }
                    "vec" => {
                        self.expect(Tok::LParen, "'(' after vec")?;
                        let field = match self.next() {
                            Tok::Ident(field) => field,
                            _ => return Err(parse_error("vec() expects a field identifier")),
                        };
                        self.expect(Tok::RParen, "')' after vec")?;
                        values.push(self.allocate(Expr::VectorInput(field), 0)?);
                    }
                    "align" => {
                        self.expect(Tok::LParen, "'(' after align")?;
                        tasks.push(Task::FinishAlign);
                        tasks.push(Task::ParseExpr(0));
                    }
                    "group_by" => {
                        self.expect(Tok::LParen, "'(' after group_by")?;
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
                tasks.push(Task::Expect(Tok::RParen, "')'"));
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
        values: &mut Vec<Arc<Expr>>,
    ) -> Result<(), FactorError> {
        let name = if self.allow_label_ops && is_label_fwd_op(&spelling) {
            spelling
        } else {
            self.resolve_operator(&spelling)?
        };
        self.expect(Tok::LParen, "'(' after operator name")?;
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
            if super::checked::evaluate_parameter_literal(expr).and_then(|l| l.as_exact_i64())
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
            super::checked::evaluate_parameter_literal(expr)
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
) -> Result<super::checked::CheckedExpr, FactorError> {
    let (raw, string_literals) = parse_program_raw(program, registry)?;
    Ok(registry
        .check_expr(raw)?
        .with_string_literals(string_literals))
}

pub fn parse_checked_expression(
    expression: &str,
    registry: &OperatorRegistry,
) -> Result<super::checked::CheckedExpr, FactorError> {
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
    pub inner: super::checked::CheckedExpr,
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
    pub rewritten: super::checked::CheckedExpr,
    pub fwd_nodes: Vec<LabelFwdNode>,
    pub required_purge_sessions: usize,
}

fn is_label_fwd_op(name: &str) -> bool {
    matches!(name, "fwd_ret" | "fwd_ret_c2c")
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
                    let horizon = match super::checked::evaluate_parameter_literal(&args[1]) {
                        Some(super::checked::ParameterLiteral::Integer(v)) => {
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

fn pop_value(values: &mut Vec<Arc<Expr>>) -> Result<Arc<Expr>, FactorError> {
    values
        .pop()
        .ok_or_else(|| parse_error("parser operand stack underflow"))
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

fn is_multi_reg_op(name: &str) -> bool {
    matches!(
        name,
        "ts_multi_ols_beta"
            | "ts_multi_ols_resid"
            | "ts_multi_ols_rsquare"
            | "ts_multi_wls_beta"
            | "ts_multi_wls_resid"
            | "ts_multi_wls_rsquare"
            | "cs_regbetas"
    )
}

fn is_elementwise_binary(name: &str) -> bool {
    matches!(
        name,
        "add"
            | "sub"
            | "mul"
            | "div"
            | "pow"
            | "min"
            | "max"
            | "gt"
            | "ge"
            | "lt"
            | "le"
            | "eq"
            | "ne"
            | "and"
            | "or"
    )
}

fn is_elementwise_unary(name: &str) -> bool {
    matches!(
        name,
        "neg" | "abs" | "sign" | "log" | "log10" | "exp" | "sqrt" | "not"
    )
}

fn parse_error(source: &str) -> FactorError {
    FactorError::Parse {
        source: source.to_string(),
    }
}

fn resource(detail: &str) -> FactorError {
    FactorError::ResourceLimit {
        detail: detail.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let depth = super::super::ast::MAX_PROGRAM_DEPTH + 1;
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
                for _ in 0..(super::super::ast::MAX_PROGRAM_DEPTH + 1_000) {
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
        for _ in 0..(super::super::ast::MAX_PROGRAM_DEPTH + 1_000) {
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
