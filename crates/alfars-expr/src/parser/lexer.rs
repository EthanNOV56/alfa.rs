//! Lexical scanner, token limits, parenthesis collapsing, and operator spelling predicates.

use crate::error::FactorError;

pub const MAX_SOURCE_BYTES: usize = 1_048_576;
pub const MAX_LEXICAL_TOKENS: usize = 80_000;

#[derive(Debug, Clone, PartialEq)]
pub(super) enum Tok {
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

pub(super) fn lex(input: &str) -> Result<Vec<Tok>, FactorError> {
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
pub(super) fn collapse_redundant_parentheses(tokens: Vec<Tok>) -> Vec<Tok> {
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

pub(super) fn is_multi_reg_op(name: &str) -> bool {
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

pub(super) fn is_elementwise_binary(name: &str) -> bool {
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

pub(super) fn is_elementwise_unary(name: &str) -> bool {
    matches!(
        name,
        "neg" | "abs" | "sign" | "log" | "log10" | "exp" | "sqrt" | "not"
    )
}

pub(super) fn parse_error(source: &str) -> FactorError {
    FactorError::Parse {
        source: source.to_string(),
    }
}

pub(super) fn resource(detail: &str) -> FactorError {
    FactorError::ResourceLimit {
        detail: detail.to_string(),
    }
}

pub(super) fn is_label_fwd_op(name: &str) -> bool {
    matches!(name, "fwd_ret" | "fwd_ret_c2c")
}
