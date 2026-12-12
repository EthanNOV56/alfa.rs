//! Stage-1 tabular DSL lexer, recursive-descent parser, AST types, and AST analysis (L1).

use std::collections::{BTreeMap, HashSet};

use crate::DataError;

use super::spec_types::ForeignAsset;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenKind {
    Str,
    Num,
    Op,
    LParen,
    RParen,
    Comma,
    Dot,
    Ident,
    Eof,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    pub text: String,
}

pub fn tokenize_dsl(src: &str) -> Result<Vec<Token>, DataError> {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut pos = 0usize;
    let mut tokens = Vec::new();

    while pos < n {
        let b = bytes[pos];
        if b.is_ascii_whitespace() {
            pos += 1;
            continue;
        }
        if b == b'\'' || b == b'"' {
            let quote = b;
            pos += 1;
            let mut inner = String::new();
            let mut closed = false;
            while pos < n {
                let cur = bytes[pos];
                if cur == b'\\' && pos + 1 < n {
                    let next = bytes[pos + 1];
                    if next == quote {
                        inner.push(quote as char);
                        pos += 2;
                        continue;
                    }
                    if next == b'\\' {
                        inner.push('\\');
                        pos += 2;
                        continue;
                    }
                    inner.push('\\');
                    let Some(ch) = src[pos + 1..].chars().next() else {
                        break;
                    };
                    inner.push(ch);
                    pos += 1 + ch.len_utf8();
                    continue;
                }
                if cur == quote {
                    pos += 1;
                    closed = true;
                    break;
                }
                let Some(ch) = src[pos..].chars().next() else {
                    break;
                };
                inner.push(ch);
                pos += ch.len_utf8();
            }
            if !closed {
                return Err(DataError::Contract {
                    detail: format!("unterminated string literal in DSL {src:?}"),
                });
            }
            tokens.push(Token {
                kind: TokenKind::Str,
                text: inner,
            });
            continue;
        }
        if b.is_ascii_digit() || (b == b'.' && pos + 1 < n && bytes[pos + 1].is_ascii_digit()) {
            let start = pos;
            while pos < n && bytes[pos].is_ascii_digit() {
                pos += 1;
            }
            if pos < n && bytes[pos] == b'.' {
                pos += 1;
                while pos < n && bytes[pos].is_ascii_digit() {
                    pos += 1;
                }
            }
            if pos < n && (bytes[pos] == b'e' || bytes[pos] == b'E') {
                let e_pos = pos;
                let mut p = pos + 1;
                if p < n && (bytes[p] == b'+' || bytes[p] == b'-') {
                    p += 1;
                }
                let digits_start = p;
                while p < n && bytes[p].is_ascii_digit() {
                    p += 1;
                }
                pos = if p > digits_start { p } else { e_pos };
            }
            tokens.push(Token {
                kind: TokenKind::Num,
                text: src[start..pos].to_string(),
            });
            continue;
        }
        if pos + 1 < n {
            let two = &src[pos..pos + 2];
            if matches!(two, "==" | "!=" | ">=" | "<=") {
                tokens.push(Token {
                    kind: TokenKind::Op,
                    text: two.to_string(),
                });
                pos += 2;
                continue;
            }
        }
        match b {
            b'+' | b'-' | b'*' | b'/' | b'^' | b'>' | b'<' | b'&' | b'|' | b'~' => {
                tokens.push(Token {
                    kind: TokenKind::Op,
                    text: (b as char).to_string(),
                });
                pos += 1;
                continue;
            }
            b'(' => {
                tokens.push(Token {
                    kind: TokenKind::LParen,
                    text: "(".into(),
                });
                pos += 1;
                continue;
            }
            b')' => {
                tokens.push(Token {
                    kind: TokenKind::RParen,
                    text: ")".into(),
                });
                pos += 1;
                continue;
            }
            b',' => {
                tokens.push(Token {
                    kind: TokenKind::Comma,
                    text: ",".into(),
                });
                pos += 1;
                continue;
            }
            b'.' => {
                tokens.push(Token {
                    kind: TokenKind::Dot,
                    text: ".".into(),
                });
                pos += 1;
                continue;
            }
            _ => {}
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = pos;
            pos += 1;
            while pos < n && (bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_') {
                pos += 1;
            }
            tokens.push(Token {
                kind: TokenKind::Ident,
                text: src[start..pos].to_string(),
            });
            continue;
        }
        let ch = src[pos..].chars().next().unwrap_or(b as char);
        return Err(DataError::Contract {
            detail: format!("unexpected character {ch:?} at pos {pos} in DSL {src:?}"),
        });
    }

    tokens.push(Token {
        kind: TokenKind::Eof,
        text: String::new(),
    });
    Ok(tokens)
}

#[derive(Debug, Clone, PartialEq)]
pub enum LitVal {
    Num(f64),
    Str(String),
    Nan,
    Bool(bool),
}

#[derive(Debug, Clone, PartialEq)]
pub enum DslAst {
    Lit(LitVal),
    Col(String),
    Call { name: String, args: Vec<DslAst> },
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn new(tokens: Vec<Token>) -> Self {
        Self { tokens, pos: 0 }
    }

    fn peek(&self) -> &Token {
        &self.tokens[self.pos]
    }

    fn next(&mut self) -> Token {
        let tok = self.tokens[self.pos].clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn expect(&mut self, kind: TokenKind) -> Result<String, DataError> {
        let tok = self.next();
        if tok.kind != kind {
            return Err(DataError::Contract {
                detail: format!("expected {kind:?}, got {:?}({:?})", tok.kind, tok.text),
            });
        }
        Ok(tok.text)
    }

    fn parse(mut self) -> Result<DslAst, DataError> {
        let node = self.parse_or()?;
        if self.peek().kind != TokenKind::Eof {
            return Err(DataError::Contract {
                detail: format!("unexpected trailing token {:?}", self.peek()),
            });
        }
        Ok(node)
    }

    fn parse_or(&mut self) -> Result<DslAst, DataError> {
        let mut node = self.parse_and()?;
        while (self.peek().kind == TokenKind::Op && self.peek().text == "|")
            || (self.peek().kind == TokenKind::Ident && self.peek().text == "or")
        {
            self.next();
            let rhs = self.parse_and()?;
            node = DslAst::Call {
                name: "or".into(),
                args: vec![node, rhs],
            };
        }
        Ok(node)
    }

    fn parse_and(&mut self) -> Result<DslAst, DataError> {
        let mut node = self.parse_cmp()?;
        while (self.peek().kind == TokenKind::Op && self.peek().text == "&")
            || (self.peek().kind == TokenKind::Ident && self.peek().text == "and")
        {
            self.next();
            let rhs = self.parse_cmp()?;
            node = DslAst::Call {
                name: "and".into(),
                args: vec![node, rhs],
            };
        }
        Ok(node)
    }

    fn parse_cmp(&mut self) -> Result<DslAst, DataError> {
        let mut node = self.parse_add()?;
        while self.peek().kind == TokenKind::Op {
            let op_name = match self.peek().text.as_str() {
                ">" => "gt",
                ">=" => "ge",
                "<" => "lt",
                "<=" => "le",
                "==" => "eq",
                "!=" => "ne",
                _ => break,
            };
            self.next();
            let rhs = self.parse_add()?;
            node = DslAst::Call {
                name: op_name.into(),
                args: vec![node, rhs],
            };
        }
        Ok(node)
    }

    fn parse_add(&mut self) -> Result<DslAst, DataError> {
        let mut node = self.parse_mul()?;
        while self.peek().kind == TokenKind::Op
            && (self.peek().text == "+" || self.peek().text == "-")
        {
            let op = if self.next().text == "+" {
                "add"
            } else {
                "sub"
            };
            let rhs = self.parse_mul()?;
            node = DslAst::Call {
                name: op.into(),
                args: vec![node, rhs],
            };
        }
        Ok(node)
    }

    fn parse_mul(&mut self) -> Result<DslAst, DataError> {
        let mut node = self.parse_unary()?;
        while self.peek().kind == TokenKind::Op
            && (self.peek().text == "*" || self.peek().text == "/")
        {
            let op = if self.next().text == "*" {
                "mul"
            } else {
                "div"
            };
            let rhs = self.parse_unary()?;
            node = DslAst::Call {
                name: op.into(),
                args: vec![node, rhs],
            };
        }
        Ok(node)
    }

    fn parse_unary(&mut self) -> Result<DslAst, DataError> {
        let tok = self.peek();
        if tok.kind == TokenKind::Op && tok.text == "-" {
            self.next();
            return Ok(DslAst::Call {
                name: "neg".into(),
                args: vec![self.parse_unary()?],
            });
        }
        if (tok.kind == TokenKind::Op && tok.text == "~")
            || (tok.kind == TokenKind::Ident && tok.text == "not")
        {
            self.next();
            return Ok(DslAst::Call {
                name: "not".into(),
                args: vec![self.parse_unary()?],
            });
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> Result<DslAst, DataError> {
        let tok = self.next();
        match tok.kind {
            TokenKind::Num => {
                let v = tok.text.parse::<f64>().map_err(|e| DataError::Contract {
                    detail: format!("invalid number literal {:?}: {e}", tok.text),
                })?;
                Ok(DslAst::Lit(LitVal::Num(v)))
            }
            TokenKind::Str => Ok(DslAst::Lit(LitVal::Str(tok.text))),
            TokenKind::LParen => {
                let inner = self.parse_or()?;
                self.expect(TokenKind::RParen)?;
                Ok(inner)
            }
            TokenKind::Ident => {
                let v = tok.text;
                if (v == "nan" || v == "NaN") && self.peek().kind != TokenKind::LParen {
                    return Ok(DslAst::Lit(LitVal::Nan));
                }
                if v == "true" && self.peek().kind != TokenKind::LParen {
                    return Ok(DslAst::Lit(LitVal::Bool(true)));
                }
                if v == "false" && self.peek().kind != TokenKind::LParen {
                    return Ok(DslAst::Lit(LitVal::Bool(false)));
                }
                if self.peek().kind == TokenKind::Dot {
                    self.next();
                    let member = self.expect(TokenKind::Ident)?;
                    if member == "in_universe" && self.peek().kind == TokenKind::LParen {
                        self.next();
                        let arg_tok = self.next();
                        if arg_tok.kind != TokenKind::Str && arg_tok.kind != TokenKind::Ident {
                            return Err(DataError::Contract {
                                detail: "in_universe expects a universe name".into(),
                            });
                        }
                        self.expect(TokenKind::RParen)?;
                        return Ok(DslAst::Col(format!("__fa_univ__{v}__{}", arg_tok.text)));
                    }
                    return Ok(DslAst::Col(format!("__fa__{v}__{member}")));
                }
                if self.peek().kind == TokenKind::LParen {
                    self.next();
                    let mut args = Vec::new();
                    if self.peek().kind != TokenKind::RParen {
                        loop {
                            args.push(self.parse_or()?);
                            if self.peek().kind == TokenKind::Comma {
                                self.next();
                            } else {
                                break;
                            }
                        }
                    }
                    self.expect(TokenKind::RParen)?;
                    return Ok(DslAst::Call { name: v, args });
                }
                Ok(DslAst::Col(v))
            }
            other => Err(DataError::Contract {
                detail: format!("unexpected token ({other:?}, {:?})", tok.text),
            }),
        }
    }
}

pub fn parse_dsl(src: &str) -> Result<DslAst, DataError> {
    let tokens = tokenize_dsl(src)?;
    Parser::new(tokens).parse()
}

pub fn ast_referenced_cols(node: &DslAst) -> HashSet<String> {
    let mut out = HashSet::new();
    fn walk(n: &DslAst, out: &mut HashSet<String>) {
        match n {
            DslAst::Col(name) => {
                out.insert(name.clone());
            }
            DslAst::Call { args, .. } => {
                for a in args {
                    walk(a, out);
                }
            }
            DslAst::Lit(_) => {}
        }
    }
    walk(node, &mut out);
    out
}

pub fn ast_called_ops(node: &DslAst) -> HashSet<String> {
    let mut out = HashSet::new();
    fn walk(n: &DslAst, out: &mut HashSet<String>) {
        if let DslAst::Call { name, args } = n {
            out.insert(name.clone());
            for a in args {
                walk(a, out);
            }
        }
    }
    walk(node, &mut out);
    out
}

pub fn ast_max_ts_delay(node: &DslAst) -> usize {
    match node {
        DslAst::Call { name, args } => {
            let sub = args.iter().map(ast_max_ts_delay).max().unwrap_or(0);
            if name == "ts_delay" {
                let w = match args.get(1) {
                    Some(DslAst::Lit(LitVal::Num(v))) if *v >= 0.0 => *v as usize,
                    _ => 1,
                };
                sub + w
            } else {
                sub
            }
        }
        _ => 0,
    }
}

const ROLLING_PREFIX_OPS: &[&str] = &["ema", "ewma", "decay_linear", "returns", "pct_change"];

pub fn ast_estimate_lookback_td(node: &DslAst) -> usize {
    match node {
        DslAst::Call { name, args } => {
            let child_max = args.iter().map(ast_estimate_lookback_td).max().unwrap_or(0);
            if name.starts_with("ts_") || ROLLING_PREFIX_OPS.contains(&name.as_str()) {
                let mut w = args
                    .iter()
                    .skip(1)
                    .filter_map(|a| match a {
                        DslAst::Lit(LitVal::Num(v)) if *v > 0.0 => Some(*v as usize),
                        _ => None,
                    })
                    .max()
                    .unwrap_or(1);
                if matches!(name.as_str(), "ema" | "ewma" | "ts_ema") {
                    w = (w * 3).max(w + 60);
                }
                child_max + w
            } else if name == "ffill" {
                child_max.max(60)
            } else {
                child_max
            }
        }
        _ => 0,
    }
}

fn scan_fallback_lookback_td(expr_str: &str) -> usize {
    let bytes = expr_str.as_bytes();
    let n = bytes.len();
    let mut best = 0usize;
    let mut i = 0usize;
    while i < n {
        if bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' {
            let start = i;
            i += 1;
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &expr_str[start..i];
            let is_ts_op = (ident.starts_with("ts_") && ident.len() > 3)
                || ident == "ema"
                || ident == "decay_linear";
            if !is_ts_op {
                continue;
            }
            let mut j = i;
            while j < n && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j >= n || bytes[j] != b'(' {
                continue;
            }
            j += 1;
            while j < n && bytes[j] != b'(' && bytes[j] != b')' {
                if bytes[j] == b',' {
                    let mut k = j + 1;
                    while k < n && bytes[k].is_ascii_whitespace() {
                        k += 1;
                    }
                    let d_start = k;
                    while k < n && bytes[k].is_ascii_digit() {
                        k += 1;
                    }
                    if k > d_start {
                        if let Ok(val) = expr_str[d_start..k].parse::<usize>() {
                            best = best.max(val);
                        }
                        break;
                    }
                }
                j += 1;
            }
        } else {
            i += 1;
        }
    }
    best
}

pub fn estimate_expr_lookback_td(expr_str: &str) -> usize {
    match parse_dsl(expr_str) {
        Ok(ast) => ast_estimate_lookback_td(&ast),
        Err(_) => scan_fallback_lookback_td(expr_str),
    }
}

pub fn foreign_asset_output_columns(
    foreign_assets: &BTreeMap<String, ForeignAsset>,
) -> HashSet<String> {
    let mut out = HashSet::new();
    for (ns, fa) in foreign_assets {
        if let Some(pf) = &fa.project_fields {
            for (alias, _) in pf {
                out.insert(alias.clone());
                out.insert(format!("__fa__{ns}__{alias}"));
            }
        }
        if let Some(pu) = &fa.project_universes {
            for u_name in pu {
                out.insert(format!("__fa_univ__{ns}__{u_name}"));
            }
        }
    }
    out
}

/// Ordered `(column_name, dsl_expr)` derived column list.
pub(crate) type DerivedExprList = Vec<(String, String)>;

/// Split `spec.derived` into `(pre_foreign, post_foreign)` preserving chained insertion order (AF-037).
pub fn partition_derived_expressions(
    derived: &[(String, String)],
    foreign_assets: &BTreeMap<String, ForeignAsset>,
    existing_pre_cols: Option<&HashSet<String>>,
) -> (DerivedExprList, DerivedExprList) {
    if derived.is_empty() {
        return (Vec::new(), Vec::new());
    }
    if foreign_assets.is_empty() {
        return (derived.to_vec(), Vec::new());
    }
    let fa_cols = foreign_asset_output_columns(foreign_assets);
    let mut deferred_names: HashSet<String> = match existing_pre_cols {
        Some(existing) => fa_cols
            .into_iter()
            .filter(|c| {
                c.starts_with("__fa__") || c.starts_with("__fa_univ__") || !existing.contains(c)
            })
            .collect(),
        None => fa_cols,
    };

    let mut pre = Vec::new();
    let mut post = Vec::new();
    for (col_name, expr_str) in derived {
        let refs = parse_dsl(expr_str)
            .map(|ast| ast_referenced_cols(&ast))
            .unwrap_or_default();
        if refs.iter().any(|r| deferred_names.contains(r)) {
            post.push((col_name.clone(), expr_str.clone()));
            deferred_names.insert(col_name.clone());
        } else {
            pre.push((col_name.clone(), expr_str.clone()));
            deferred_names.remove(col_name);
        }
    }
    (pre, post)
}
