//! Parameter literal evaluation, cross-parameter contract validation, and frequency normalization.

use std::collections::HashMap;
use std::sync::Arc;

use alfars_core::time::Frequency;

use crate::ast::{Expr, Literal, parse_freq};
use crate::error::FactorError;
use crate::operator::ConstructionDomain;

/// Disambiguate bivariate `ts_rsquare(y, x, w[, min_samples])` from univariate
/// `ts_rsquare(x, w[, min_samples])`: 4 args is always bivariate, while 3 args is
/// bivariate iff arg 2 (`args[1]`) is a data operand rather than a window literal.
pub(crate) fn is_ts_rsquare_bivariate(args: &[Arc<Expr>]) -> bool {
    args.len() == 4
        || (args.len() == 3
            && args
                .get(1)
                .is_none_or(|arg| evaluate_parameter_literal(arg.as_ref()).is_none()))
}

pub(super) fn validate_cross_parameters(
    operator: &str,
    args: &[Arc<Expr>],
) -> Result<(), FactorError> {
    let usize_at = |idx: usize| -> Option<usize> {
        args.get(idx)
            .and_then(|a| evaluate_parameter_literal(a.as_ref()))
            .and_then(ParameterLiteral::as_nonnegative_usize)
    };
    match operator {
        "ts_topk_mean" => {
            if let (Some(w), Some(k)) = (usize_at(1), usize_at(2))
                && (k == 0 || k > w)
            {
                return Err(contract(format!(
                    "operator 'ts_topk_mean' requires 1 <= k <= w, got k={k}, w={w}"
                )));
            }
        }
        "cs_qbucket" => {
            if let Some(k) = usize_at(1)
                && k < 2
            {
                return Err(contract(format!(
                    "operator 'cs_qbucket' requires integer k >= 2, got {k}"
                )));
            }
        }
        "cs_rank_band" => {
            if let (Some(lo), Some(hi)) = (usize_at(1), usize_at(2))
                && (lo == 0 || lo > hi)
            {
                return Err(contract(format!(
                    "operator 'cs_rank_band' requires 1 <= lo <= hi, got lo={lo}, hi={hi}"
                )));
            }
        }
        "ts_poly_coef" => {
            if let (Some(degree), Some(coef_idx)) = (usize_at(2), usize_at(3)) {
                if degree > 12 {
                    return Err(contract(format!(
                        "operator 'ts_poly_coef' degree must be <= 12, got {degree}"
                    )));
                }
                if coef_idx > degree {
                    return Err(contract(format!(
                        "operator 'ts_poly_coef' coef_idx {coef_idx} exceeds degree {degree}"
                    )));
                }
            }
        }
        "ts_poly_resid" | "ts_poly_rsquare" | "ts_poly_ols" => {
            if let Some(degree) = usize_at(2)
                && degree > 12
            {
                return Err(contract(format!(
                    "operator '{operator}' degree must be <= 12, got {degree}"
                )));
            }
        }
        "ts_multi_ols_beta" => {
            if let (Some(coef_idx), Some(add_intercept)) = (usize_at(2), usize_at(4)) {
                let k = args.len().saturating_sub(5);
                let p = k + usize::from(add_intercept != 0);
                if coef_idx >= p {
                    return Err(contract(format!(
                        "operator 'ts_multi_ols_beta' coef_idx {coef_idx} out of bounds for p={p} parameters"
                    )));
                }
            }
        }
        "ts_multi_wls_beta" => {
            if let (Some(coef_idx), Some(add_intercept)) = (usize_at(3), usize_at(5)) {
                let k = args.len().saturating_sub(6);
                let p = k + usize::from(add_intercept != 0);
                if coef_idx >= p {
                    return Err(contract(format!(
                        "operator 'ts_multi_wls_beta' coef_idx {coef_idx} out of bounds for p={p} parameters"
                    )));
                }
            }
        }
        "cs_regbetas" => {
            if let (Some(coef_idx), Some(add_intercept)) = (usize_at(1), usize_at(3)) {
                let k = args.len().saturating_sub(4);
                let p = k + usize::from(add_intercept != 0);
                if coef_idx >= p {
                    return Err(contract(format!(
                        "operator 'cs_regbetas' coef_idx {coef_idx} out of bounds for p={p} parameters"
                    )));
                }
            }
        }
        "cashflow_irr" => {
            if args.len() < 3 || args.len().is_multiple_of(2) {
                return Err(contract(format!(
                    "operator 'cashflow_irr' requires odd arity >= 3 (dirty_price followed by (cf_k, t_k) pairs), got {}",
                    args.len()
                )));
            }
        }
        "ts_arma_resi" => {
            let p = usize_at(2).unwrap_or(1);
            let q = usize_at(3).unwrap_or(0);
            if p + q == 0 {
                return Err(contract(
                    "operator 'ts_arma_resi' requires p + q >= 1, got p=0, q=0",
                ));
            }
            if p > 12 || q > 12 {
                return Err(contract(format!(
                    "operator 'ts_arma_resi' requires p <= 12 and q <= 12, got p={p}, q={q}"
                )));
            }
        }
        "crowd_contrast" => {
            if let Some(n_buckets) = usize_at(2)
                && n_buckets < 2
            {
                return Err(contract(format!(
                    "operator 'crowd_contrast' requires integer n_buckets >= 2, got {n_buckets}"
                )));
            }
        }
        _ => {}
    }
    Ok(())
}

pub(super) fn validate_parameter(
    operator: &str,
    name: &str,
    domain: ConstructionDomain,
    expression: &Expr,
) -> Result<(), FactorError> {
    let literal = evaluate_parameter_literal(expression)
        .ok_or_else(|| contract("numeric parameter must be an Integer or Float literal"))?;
    match domain {
        ConstructionDomain::Any => {
            if matches!(
                operator,
                "eq_str" | "in_str" | "startswith" | "endswith" | "contains_str"
            ) && literal.as_exact_i64().is_none()
            {
                return Err(contract(format!(
                    "operator '{operator}' parameter '{name}' must be an exact integer or string literal"
                )));
            }
            if operator == "resample_calendar" && name == "freq" {
                let valid = literal
                    .as_exact_i64()
                    .and_then(crate::ast::decode_calendar_freq)
                    .is_some();
                if !valid {
                    return Err(contract(
                        "operator 'resample_calendar' parameter 'freq' must be one of \"1W\", \"1M\", or \"1Q\"",
                    ));
                }
            }
            if operator == "resample_calendar" && name == "agg" {
                let valid = literal
                    .as_exact_i64()
                    .and_then(crate::ast::decode_calendar_agg)
                    .is_some();
                if !valid {
                    return Err(contract(
                        "operator 'resample_calendar' parameter 'agg' must be one of \"last\", \"first\", \"sum\", \"mean\", \"std\", \"max\", \"min\", or \"prod\"",
                    ));
                }
            }
            Ok(())
        }
        ConstructionDomain::NormalizedFiniteF64 => {
            let value = literal.as_f64();
            if name == "halflife" {
                if value.is_finite() && value > 0.0 {
                    Ok(())
                } else {
                    Err(contract(format!(
                        "operator '{operator}' parameter 'halflife' must be finite and > 0, got {value}"
                    )))
                }
            } else if value.is_finite() {
                Ok(())
            } else {
                Err(FactorError::Numerical {
                    detail: format!("operator '{operator}' parameter '{name}' is non-finite"),
                })
            }
        }
        ConstructionDomain::PositiveWindowLiteral => match literal {
            ParameterLiteral::Integer(value) => {
                usize::try_from(value).map_err(|_| {
                    contract(format!(
                        "operator '{operator}' window must be an integer >= 1, got {value}"
                    ))
                })?;
                if value < 1 {
                    return Err(contract(format!(
                        "operator '{operator}' window must be an integer >= 1, got {value}"
                    )));
                }
                Ok(())
            }
            other if other.as_positive_window().is_some() => Ok(()),
            _ => Err(contract(format!(
                "operator '{operator}' window must be a finite integer literal >= 1"
            ))),
        },
        ConstructionDomain::NonnegativeFiniteParameter => {
            if matches!(
                name,
                "ddof"
                    | "clamp"
                    | "bias"
                    | "largest"
                    | "add_intercept"
                    | "log_cap"
                    | "exclude_self"
                    | "symmetric_eps"
            ) {
                match literal.as_exact_i64() {
                    Some(0 | 1) => Ok(()),
                    _ => Err(contract(format!(
                        "operator '{operator}' parameter '{name}' must be 0 or 1"
                    ))),
                }
            } else if operator == "str_slice"
                || matches!(name, "coef_idx" | "degree" | "lag_periods")
                || (operator == "ts_arma_resi" && matches!(name, "p" | "q"))
            {
                if literal.as_nonnegative_usize().is_some() {
                    Ok(())
                } else {
                    Err(contract(format!(
                        "operator '{operator}' parameter '{name}' must be a nonnegative exact integer"
                    )))
                }
            } else {
                let value = literal.as_exact_f64().ok_or_else(|| {
                    contract(format!(
                        "operator '{operator}' parameter '{name}' must be a nonnegative finite number"
                    ))
                })?;
                if value.is_finite() && value >= 0.0 {
                    Ok(())
                } else {
                    Err(contract(format!(
                        "operator '{operator}' parameter must be >= 0, got {value}"
                    )))
                }
            }
        }
        ConstructionDomain::ClosedUnitInterval => {
            let value = literal.as_f64();
            if value.is_finite() && (0.0..=1.0).contains(&value) {
                Ok(())
            } else {
                Err(contract(format!(
                    "operator '{operator}' quantile must be in [0,1], got {value}"
                )))
            }
        }
        ConstructionDomain::PositiveUnitInterval => {
            let value = literal.as_f64();
            if matches!(operator, "ts_hill" | "ts_gpd_gamma" | "ts_es") {
                if value.is_finite() && value > 0.0 && value < 1.0 {
                    Ok(())
                } else {
                    Err(contract(format!(
                        "operator '{operator}' parameter '{name}' must be strictly in (0,1), got {value}"
                    )))
                }
            } else if value.is_finite() && value > 0.0 && value <= 1.0 {
                Ok(())
            } else {
                Err(contract(format!(
                    "operator '{operator}' parameter '{name}' must be in (0,1], got {value}"
                )))
            }
        }
        ConstructionDomain::NonEmptyIdentifier => Err(contract(format!(
            "operator '{operator}' parameter '{name}' requires an identifier"
        ))),
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum ParameterLiteral {
    Integer(i64),
    Float(f64),
}

impl ParameterLiteral {
    pub(crate) fn as_f64(self) -> f64 {
        match self {
            Self::Integer(value) => value as f64,
            Self::Float(value) => value,
        }
    }

    pub(crate) fn as_exact_f64(self) -> Option<f64> {
        match self {
            Self::Integer(value) if value.unsigned_abs() <= (1_u64 << 53) => Some(value as f64),
            Self::Integer(_) => None,
            Self::Float(value) => Some(value),
        }
    }

    pub(crate) fn as_exact_i64(self) -> Option<i64> {
        match self {
            Self::Integer(value) => Some(value),
            Self::Float(value)
                if value.is_finite()
                    && value.fract() == 0.0
                    && value.abs() <= (1u64 << 53) as f64 =>
            {
                Some(value as i64)
            }
            Self::Float(_) => None,
        }
    }

    pub(crate) fn as_nonnegative_usize(self) -> Option<usize> {
        match self {
            Self::Integer(value) => usize::try_from(value).ok(),
            Self::Float(value)
                if value.is_finite()
                    && value >= 0.0
                    && value.fract() == 0.0
                    && value <= (1u64 << 53) as f64
                    && value <= usize::MAX as f64 =>
            {
                Some(value as usize)
            }
            Self::Float(_) => None,
        }
    }

    pub(crate) fn as_positive_window(self) -> Option<usize> {
        self.as_nonnegative_usize().filter(|value| *value >= 1)
    }
}

pub(crate) fn evaluate_parameter_literal(expression: &Expr) -> Option<ParameterLiteral> {
    enum Task<'a> {
        Visit(&'a Expr),
        FinishUnary(&'a Expr, &'a str),
        FinishBinary(&'a Expr, &'a str),
    }

    let mut tasks = vec![Task::Visit(expression)];
    let mut values = Vec::new();
    let mut cache: HashMap<*const Expr, ParameterLiteral> = HashMap::new();
    while let Some(task) = tasks.pop() {
        match task {
            Task::Visit(node) => {
                let ptr = std::ptr::from_ref(node);
                if let Some(&cached) = cache.get(&ptr) {
                    values.push(cached);
                    continue;
                }
                match node {
                    Expr::Literal(Literal::Integer(value)) => {
                        let literal = ParameterLiteral::Integer(*value);
                        cache.insert(ptr, literal);
                        values.push(literal);
                    }
                    Expr::Literal(Literal::Float(value)) => {
                        let literal = ParameterLiteral::Float(*value);
                        cache.insert(ptr, literal);
                        values.push(literal);
                    }
                    Expr::Unary { op, expr } if op == "neg" => {
                        tasks.push(Task::FinishUnary(node, op));
                        tasks.push(Task::Visit(expr));
                    }
                    Expr::Binary { left, op, right }
                        if matches!(op.as_str(), "add" | "sub" | "mul" | "div" | "pow") =>
                    {
                        tasks.push(Task::FinishBinary(node, op));
                        tasks.push(Task::Visit(right));
                        tasks.push(Task::Visit(left));
                    }
                    _ => return None,
                }
            }
            Task::FinishUnary(node, "neg") => {
                let value = values.pop()?;
                let result = match value {
                    ParameterLiteral::Integer(value) => {
                        ParameterLiteral::Integer(value.checked_neg()?)
                    }
                    ParameterLiteral::Float(value) => ParameterLiteral::Float(-value),
                };
                cache.insert(std::ptr::from_ref(node), result);
                values.push(result);
            }
            Task::FinishBinary(node, op) => {
                let right = values.pop()?;
                let left = values.pop()?;
                let combined = match (op, left, right) {
                    ("add", ParameterLiteral::Integer(left), ParameterLiteral::Integer(right)) => {
                        ParameterLiteral::Integer(left.checked_add(right)?)
                    }
                    ("sub", ParameterLiteral::Integer(left), ParameterLiteral::Integer(right)) => {
                        ParameterLiteral::Integer(left.checked_sub(right)?)
                    }
                    ("mul", ParameterLiteral::Integer(left), ParameterLiteral::Integer(right)) => {
                        ParameterLiteral::Integer(left.checked_mul(right)?)
                    }
                    ("add", left, right) => ParameterLiteral::Float(left.as_f64() + right.as_f64()),
                    ("sub", left, right) => ParameterLiteral::Float(left.as_f64() - right.as_f64()),
                    ("mul", left, right) => ParameterLiteral::Float(left.as_f64() * right.as_f64()),
                    ("div", left, right) => ParameterLiteral::Float(left.as_f64() / right.as_f64()),
                    ("pow", left, right) => ParameterLiteral::Float(crate::ast::power_f64(
                        left.as_f64(),
                        right.as_f64(),
                    )),
                    _ => return None,
                };
                cache.insert(std::ptr::from_ref(node), combined);
                values.push(combined);
            }
            _ => return None,
        }
    }
    (values.len() == 1)
        .then(|| values.first().copied())
        .flatten()
}

pub(super) fn validate_field(
    value: &str,
    allow_frequency: bool,
) -> Result<(Frequency, String, String), FactorError> {
    let (frequency, basename, canonical) = if let Some((prefix, name)) = value.split_once(':') {
        if !allow_frequency || name.contains(':') {
            return Err(parse(format!("invalid field name '{value}'")));
        }
        let frequency = parse_freq(prefix)
            .ok_or_else(|| parse(format!("unknown frequency prefix '{prefix}'")))?;
        (
            frequency,
            name,
            format!("{}:{name}", crate::ast::freq_str(frequency)),
        )
    } else if allow_frequency {
        (Frequency::D1, value, format!("1d:{value}"))
    } else {
        (Frequency::D1, value, value.to_string())
    };
    validate_identifier(basename).map_err(parse)?;
    Ok((frequency, basename.to_string(), canonical))
}

pub(super) fn validate_identifier(value: &str) -> Result<(), String> {
    let mut characters = value.chars();
    let Some(first) = characters.next() else {
        return Err("identifier must be nonempty".to_string());
    };
    if !(first.is_ascii_alphabetic() || first == '_')
        || characters.any(|character| !(character.is_ascii_alphanumeric() || character == '_'))
    {
        return Err(format!("invalid identifier '{value}'"));
    }
    Ok(())
}

pub(super) fn finer(left: Frequency, right: Frequency) -> Frequency {
    if frequency_rank(left) <= frequency_rank(right) {
        left
    } else {
        right
    }
}

fn frequency_rank(frequency: Frequency) -> u8 {
    match frequency {
        Frequency::M1 => 0,
        Frequency::M5 => 1,
        Frequency::M15 => 2,
        Frequency::M30 => 3,
        Frequency::H1 => 4,
        Frequency::H8 => 5,
        Frequency::D1 => 6,
        Frequency::W1 => 7,
        Frequency::MN1 => 8,
        Frequency::Q1 => 9,
    }
}

/// CR-201 §3.8 checked-frequency merge for a unary/binary/call/conditional
/// node. Literal-only (neutral) operands never decide the grid; a node with
/// non-neutral Q1 and non-neutral D1 operands fails closed. Non-Q1/non-D1
/// pairs keep the existing finer-family rule.
pub(super) fn merge_frequency(
    left: (Frequency, bool),
    right: (Frequency, bool),
) -> Result<(Frequency, bool), FactorError> {
    match (left, right) {
        ((_, true), (_, true)) => Ok((Frequency::D1, true)),
        ((_, true), (frequency, false)) | ((frequency, false), (_, true)) => Ok((frequency, false)),
        ((left, false), (right, false)) if left == right => Ok((left, false)),
        ((left, false), (right, false)) if left == Frequency::Q1 || right == Frequency::Q1 => {
            let (from, to) = if left == Frequency::Q1 {
                (left, right)
            } else {
                (right, left)
            };
            Err(FactorError::FrequencyGuardrail { from, to })
        }
        ((left, false), (right, false)) => Ok((finer(left, right), false)),
    }
}

pub(super) fn node_ptr(node: &Expr) -> usize {
    std::ptr::from_ref(node) as usize
}

pub(super) fn contract(detail: impl Into<String>) -> FactorError {
    FactorError::ContractViolation {
        detail: detail.into(),
    }
}

pub(super) fn parse(source: impl Into<String>) -> FactorError {
    FactorError::Parse {
        source: source.into(),
    }
}

pub(super) fn resource(detail: impl Into<String>) -> FactorError {
    FactorError::ResourceLimit {
        detail: detail.into(),
    }
}
