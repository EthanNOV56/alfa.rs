//! Stage-1 tabular DSL columnar evaluator covering all 45 operators from `alfars/dataspec.py` (L1).
//!
//! Re-exports lexer, parser, AST, and AST analysis utilities from [`super::dsl_parse`].

use arrow::array::{Array, StringArray, StringBuilder};

use crate::DataError;

pub use super::dsl_parse::{
    DslAst, LitVal, Token, TokenKind, ast_called_ops, ast_estimate_lookback_td, ast_max_ts_delay,
    ast_referenced_cols, estimate_expr_lookback_td, foreign_asset_output_columns, parse_dsl,
    partition_derived_expressions, tokenize_dsl,
};
use super::table::{
    ColumnData, ColumnKind, DataTable, decode_numeric_date_f64, naive_date_to_epoch_days,
    parse_date_literal_str,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DslValueKind {
    Float,
    Bool,
    Str,
    Date,
}

#[derive(Debug, Clone)]
pub struct DslEvalResult {
    pub data: ColumnData,
    pub kind: DslValueKind,
}

/// Evaluation context for Stage-1 DSL expressions.
#[derive(Default)]
pub struct DslEvalContext<'a> {
    pub key_col: Option<&'a str>,
    pub date_col: Option<&'a str>,
    /// Sorted unique trading-calendar epoch days (`Date32`).
    pub calendar_dates: &'a [i32],
    /// Lower-bound date used when pruning primary Hive partitions (for `bar_index_since_listing`).
    pub pruned_min_date: Option<i32>,
    /// True when `table` is already sorted contiguously by `(key_col, date_col)`.
    pub sorted_by_key_date: bool,
    /// Optional cached parsed `(days, valid)` of `date_col` to avoid re-parsing.
    pub preparsed_dates: Option<&'a (Vec<i32>, Vec<u8>)>,
}

pub(in crate::panel) enum EvalVal {
    ScalarF64(Option<f64>),
    ScalarBool(bool),
    ScalarStr(String),
    ScalarDate(Option<i32>),
    ColF64(Vec<f64>, Option<Vec<u8>>),
    ColBool(Vec<u8>),
    ColStr(StringArray),
    ColDate(Vec<i32>, Vec<u8>),
}

impl EvalVal {
    pub(in crate::panel) fn kind(&self) -> DslValueKind {
        match self {
            Self::ScalarF64(_) | Self::ColF64(_, _) => DslValueKind::Float,
            Self::ScalarBool(_) | Self::ColBool(_) => DslValueKind::Bool,
            Self::ScalarStr(_) | Self::ColStr(_) => DslValueKind::Str,
            Self::ScalarDate(_) | Self::ColDate(_, _) => DslValueKind::Date,
        }
    }

    pub(in crate::panel) fn as_bool_vec(&self, n: usize) -> Vec<u8> {
        match self {
            Self::ScalarBool(b) => vec![u8::from(*b); n],
            Self::ColBool(v) => v.clone(),
            Self::ScalarF64(opt) => {
                let b = opt.is_some_and(|x| x.is_finite() && x != 0.0);
                vec![u8::from(b); n]
            }
            Self::ColF64(v, valid) => (0..n)
                .map(|i| {
                    u8::from(
                        !valid.as_ref().is_some_and(|m| m[i] == 0)
                            && v[i].is_finite()
                            && v[i] != 0.0,
                    )
                })
                .collect(),
            Self::ScalarDate(opt) => vec![u8::from(opt.is_some()); n],
            Self::ColDate(v, valid) => (0..n)
                .map(|i| u8::from(valid[i] != 0 && v[i] != 0))
                .collect(),
            Self::ScalarStr(s) => vec![u8::from(!s.is_empty()); n],
            Self::ColStr(arr) => (0..n)
                .map(|i| u8::from(!arr.is_null(i) && !arr.value(i).is_empty()))
                .collect(),
        }
    }

    pub(in crate::panel) fn as_f64_vec(&self, n: usize) -> (Vec<f64>, Vec<u8>) {
        match self {
            Self::ScalarF64(Some(x)) => (vec![*x; n], vec![1u8; n]),
            Self::ScalarF64(None) => (vec![f64::NAN; n], vec![0u8; n]),
            Self::ColF64(v, Some(m)) => (v.clone(), m.clone()),
            Self::ColF64(v, None) => (v.clone(), vec![1u8; n]),
            Self::ScalarBool(b) => (vec![if *b { 1.0 } else { 0.0 }; n], vec![1u8; n]),
            Self::ColBool(v) => (
                v.iter().map(|&b| if b != 0 { 1.0 } else { 0.0 }).collect(),
                vec![1u8; n],
            ),
            Self::ScalarDate(Some(d)) => (vec![f64::from(*d); n], vec![1u8; n]),
            Self::ScalarDate(None) => (vec![f64::NAN; n], vec![0u8; n]),
            Self::ColDate(v, m) => (
                (0..n)
                    .map(|i| if m[i] != 0 { f64::from(v[i]) } else { f64::NAN })
                    .collect(),
                m.clone(),
            ),
            Self::ScalarStr(s) => match s.trim().parse::<f64>() {
                Ok(x) => (vec![x; n], vec![1u8; n]),
                Err(_) => (vec![f64::NAN; n], vec![0u8; n]),
            },
            Self::ColStr(arr) => ColumnData::Str(arr.clone()).to_f64_with_valid(),
        }
    }

    pub(in crate::panel) fn as_str_array(&self, n: usize) -> StringArray {
        match self {
            Self::ColStr(arr) => arr.clone(),
            Self::ScalarStr(s) => {
                let mut b = StringBuilder::with_capacity(n, n * s.len());
                for _ in 0..n {
                    b.append_value(s);
                }
                b.finish()
            }
            Self::ColF64(v, m) => ColumnData::F64 {
                values: v.clone(),
                valid: m.clone(),
            }
            .to_str_array(),
            Self::ScalarF64(opt) => {
                let mut b = StringBuilder::with_capacity(n, n * 8);
                match opt {
                    Some(x) => {
                        let s = x.to_string();
                        for _ in 0..n {
                            b.append_value(&s);
                        }
                    }
                    None => {
                        for _ in 0..n {
                            b.append_null();
                        }
                    }
                }
                b.finish()
            }
            Self::ColBool(v) => ColumnData::bool_non_null(v.clone()).to_str_array(),
            Self::ScalarBool(bv) => {
                let s = if *bv { "true" } else { "false" };
                let mut b = StringBuilder::with_capacity(n, n * s.len());
                for _ in 0..n {
                    b.append_value(s);
                }
                b.finish()
            }
            Self::ColDate(v, m) => ColumnData::date32_nullable(v.clone(), m.clone()).to_str_array(),
            Self::ScalarDate(opt) => ColumnData::Date32 {
                values: vec![opt.unwrap_or(0); n],
                valid: if opt.is_some() {
                    None
                } else {
                    Some(vec![0u8; n])
                },
            }
            .to_str_array(),
        }
    }

    fn into_column_data(self, n: usize) -> DslEvalResult {
        let kind = self.kind();
        let data = match self {
            Self::ColF64(values, valid) => ColumnData::F64 { values, valid },
            Self::ScalarF64(Some(v)) => ColumnData::f64_non_null(vec![v; n]),
            Self::ScalarF64(None) => ColumnData::full_null(ColumnKind::F64, n),
            Self::ColBool(values) => ColumnData::bool_non_null(values),
            Self::ScalarBool(b) => ColumnData::bool_non_null(vec![u8::from(b); n]),
            Self::ColStr(arr) => ColumnData::Str(arr),
            Self::ScalarStr(s) => {
                let mut b = StringBuilder::with_capacity(n, n * s.len());
                for _ in 0..n {
                    b.append_value(&s);
                }
                ColumnData::Str(b.finish())
            }
            Self::ColDate(v, m) => ColumnData::date32_nullable(v, m),
            Self::ScalarDate(Some(d)) => ColumnData::Date32 {
                values: vec![d; n],
                valid: None,
            },
            Self::ScalarDate(None) => ColumnData::full_null(ColumnKind::Date32, n),
        };
        DslEvalResult { data, kind }
    }
}

/// Intraday bar session context for `IntradayRollupJoin` (`AF-085`).
/// Rows in `table` MUST be sorted contiguously by `(symbol, trading_day, sort_sec, orig_row)`.
pub(in crate::panel) struct IntradayBarContext<'a> {
    pub session_ranges: &'a [(usize, usize)],
    pub symbols: &'a [String],
    pub trading_days: &'a [i32],
    pub session_ids: &'a [i32],
    pub bar_secs: &'a [Option<i32>],
}

pub(in crate::panel) struct Evaluator<'a> {
    pub(in crate::panel) expr_str: &'a str,
    pub(in crate::panel) table: &'a DataTable,
    pub(in crate::panel) ctx: &'a DslEvalContext<'a>,
    pub(in crate::panel) intraday: Option<&'a IntradayBarContext<'a>>,
}

impl<'a> Evaluator<'a> {
    pub(in crate::panel) fn n(&self) -> usize {
        self.table.num_rows()
    }

    fn resolve_col_name(&self, raw: &str) -> Result<String, DataError> {
        let mut cname = raw;
        if cname == "symbol"
            && !self.table.has_column(cname)
            && let Some(kc) = self.ctx.key_col
        {
            cname = kc;
        }
        if cname == "trade_date"
            && !self.table.has_column(cname)
            && let Some(dc) = self.ctx.date_col
        {
            cname = dc;
        }
        if !self.table.has_column(cname) {
            let mut avail = self.table.column_names();
            avail.sort();
            return Err(DataError::Contract {
                detail: format!(
                    "DSL expression {:?} references unknown column {:?} (available: {:?})",
                    self.expr_str, cname, avail
                ),
            });
        }
        Ok(cname.to_string())
    }

    fn is_date_col(&self, cname: &str) -> bool {
        let Some(col) = self.table.column(cname) else {
            return false;
        };
        if col.kind() == ColumnKind::Date32 {
            return true;
        }
        self.ctx.date_col == Some(cname) || cname.ends_with("_date") || cname == "trade_date"
    }

    fn lit_as_date(&self, lit: &LitVal) -> Result<Option<i32>, DataError> {
        match lit {
            LitVal::Nan => Ok(None),
            LitVal::Str(s) => match parse_date_literal_str(s) {
                Some(d) => Ok(Some(naive_date_to_epoch_days(d))),
                None => Err(DataError::Contract {
                    detail: format!(
                        "invalid date literal {s:?} in DSL expression {:?}",
                        self.expr_str
                    ),
                }),
            },
            LitVal::Num(v) => match decode_numeric_date_f64(*v) {
                Some(d) => Ok(Some(d)),
                None => Err(DataError::Contract {
                    detail: format!(
                        "invalid numeric date literal {v:?} in DSL expression {:?} \
                         (expected YYYYMMDD integer, Date32 epoch days, or 'YYYYMMDD'/'YYYY-MM-DD' string)",
                        self.expr_str
                    ),
                }),
            },
            LitVal::Bool(b) => Err(DataError::Contract {
                detail: format!(
                    "cannot coerce bool literal {b:?} to date in DSL expression {:?}",
                    self.expr_str
                ),
            }),
        }
    }

    pub(super) fn col_or_lit_as_date(&self, node: &DslAst) -> Result<EvalVal, DataError> {
        match node {
            DslAst::Lit(lit) => Ok(EvalVal::ScalarDate(self.lit_as_date(lit)?)),
            DslAst::Col(raw) => {
                let cname = self.resolve_col_name(raw)?;
                if self.ctx.date_col == Some(cname.as_str())
                    && let Some((days, valid)) = self.ctx.preparsed_dates
                {
                    return Ok(EvalVal::ColDate(days.clone(), valid.clone()));
                }
                let (days, valid) = self
                    .table
                    .column(&cname)
                    .ok_or_else(|| DataError::Contract {
                        detail: format!(
                            "unknown column {cname:?} in DSL expression {:?}",
                            self.expr_str
                        ),
                    })?
                    .to_date32();
                Ok(EvalVal::ColDate(days, valid))
            }
            _ => Err(DataError::Contract {
                detail: "date operator expects column names or date literals".into(),
            }),
        }
    }

    pub(super) fn node_as_date(
        &self,
        node: &DslAst,
        evaluated: EvalVal,
    ) -> Result<EvalVal, DataError> {
        if evaluated.kind() == DslValueKind::Date {
            return Ok(evaluated);
        }
        match node {
            DslAst::Col(_) | DslAst::Lit(_) => self.col_or_lit_as_date(node),
            _ => Err(DataError::Contract {
                detail: format!(
                    "cannot compare date column to non-date expression in DSL expression {:?}",
                    self.expr_str
                ),
            }),
        }
    }

    pub(in crate::panel) fn eval(&self, node: &DslAst) -> Result<EvalVal, DataError> {
        match node {
            DslAst::Lit(lit) => Ok(match lit {
                LitVal::Str(s) => EvalVal::ScalarStr(s.clone()),
                LitVal::Nan => EvalVal::ScalarF64(None),
                LitVal::Bool(b) => EvalVal::ScalarBool(*b),
                LitVal::Num(v) => EvalVal::ScalarF64(Some(*v)),
            }),
            DslAst::Col(raw) => {
                let cname = self.resolve_col_name(raw)?;
                let col = self
                    .table
                    .column(&cname)
                    .ok_or_else(|| DataError::Contract {
                        detail: format!(
                            "unknown column {cname:?} in DSL expression {:?}",
                            self.expr_str
                        ),
                    })?;
                match col {
                    ColumnData::Bool { values, valid } => {
                        let out: Vec<u8> = (0..values.len())
                            .map(|i| {
                                u8::from(
                                    !valid.as_ref().is_some_and(|m| m[i] == 0) && values[i] != 0,
                                )
                            })
                            .collect();
                        Ok(EvalVal::ColBool(out))
                    }
                    ColumnData::Date32 { values, valid } => {
                        let m = valid.clone().unwrap_or_else(|| vec![1u8; values.len()]);
                        Ok(EvalVal::ColDate(values.clone(), m))
                    }
                    ColumnData::Str(arr) => {
                        if self.is_date_col(&cname) {
                            if self.ctx.date_col == Some(cname.as_str())
                                && let Some((days, valid)) = self.ctx.preparsed_dates
                            {
                                return Ok(EvalVal::ColDate(days.clone(), valid.clone()));
                            }
                            let (days, valid) = col.to_date32();
                            Ok(EvalVal::ColDate(days, valid))
                        } else {
                            Ok(EvalVal::ColStr(arr.clone()))
                        }
                    }
                    ColumnData::I64 { .. } => {
                        if self.is_date_col(&cname) {
                            if self.ctx.date_col == Some(cname.as_str())
                                && let Some((days, valid)) = self.ctx.preparsed_dates
                            {
                                return Ok(EvalVal::ColDate(days.clone(), valid.clone()));
                            }
                            let (days, valid) = col.to_date32();
                            Ok(EvalVal::ColDate(days, valid))
                        } else {
                            let (v, m) = col.to_f64_with_valid();
                            let has_null = m.contains(&0);
                            Ok(EvalVal::ColF64(v, if has_null { Some(m) } else { None }))
                        }
                    }
                    ColumnData::F64 { values, valid } => {
                        Ok(EvalVal::ColF64(values.clone(), valid.clone()))
                    }
                }
            }
            DslAst::Call { name, args } => self.eval_call(name.as_str(), args),
        }
    }

    fn eval_call(&self, op: &str, args: &[DslAst]) -> Result<EvalVal, DataError> {
        let n = self.n();
        match op {
            "bar_index_since_listing" => self.eval_bar_index_since_listing(),
            "calendar_days_between" => self.eval_calendar_days_between(args),
            "trading_days_between" | "cal_trading_days_between" | "trading_days_since" => {
                self.eval_trading_days(op, args)
            }
            "str_slice" => self.eval_str_slice(args),
            "eq_str" | "in_str" | "startswith" | "starts_with" | "endswith" | "ends_with"
            | "contains_str" | "contains" => self.eval_str_pred(op, args),
            "is_nan" | "isnan" => {
                require_arity(op, args, 1)?;
                let v = self.eval(&args[0])?;
                let out: Vec<u8> = match v {
                    EvalVal::ScalarF64(opt) => {
                        vec![u8::from(opt.is_none_or(|x| !x.is_finite())); n]
                    }
                    EvalVal::ColF64(vals, valid) => (0..n)
                        .map(|i| {
                            u8::from(
                                valid.as_ref().is_some_and(|m| m[i] == 0) || !vals[i].is_finite(),
                            )
                        })
                        .collect(),
                    EvalVal::ScalarDate(opt) => vec![u8::from(opt.is_none()); n],
                    EvalVal::ColDate(_, valid) => (0..n).map(|i| u8::from(valid[i] == 0)).collect(),
                    EvalVal::ColStr(arr) => (0..n).map(|i| u8::from(arr.is_null(i))).collect(),
                    EvalVal::ScalarStr(_) | EvalVal::ScalarBool(_) | EvalVal::ColBool(_) => {
                        vec![0u8; n]
                    }
                };
                Ok(EvalVal::ColBool(out))
            }
            "is_finite" | "isfinite" => {
                require_arity(op, args, 1)?;
                let v = self.eval(&args[0])?;
                let out: Vec<u8> = match v {
                    EvalVal::ScalarF64(opt) => {
                        vec![u8::from(opt.is_some_and(f64::is_finite)); n]
                    }
                    EvalVal::ColF64(vals, valid) => (0..n)
                        .map(|i| {
                            u8::from(
                                !valid.as_ref().is_some_and(|m| m[i] == 0) && vals[i].is_finite(),
                            )
                        })
                        .collect(),
                    EvalVal::ScalarDate(opt) => vec![u8::from(opt.is_some()); n],
                    EvalVal::ColDate(_, valid) => (0..n).map(|i| u8::from(valid[i] != 0)).collect(),
                    EvalVal::ColStr(arr) => (0..n).map(|i| u8::from(!arr.is_null(i))).collect(),
                    EvalVal::ScalarStr(_) | EvalVal::ScalarBool(_) | EvalVal::ColBool(_) => {
                        vec![1u8; n]
                    }
                };
                Ok(EvalVal::ColBool(out))
            }
            "not" => {
                require_arity(op, args, 1)?;
                let b = self.eval(&args[0])?.as_bool_vec(n);
                Ok(EvalVal::ColBool(
                    b.into_iter().map(|x| u8::from(x == 0)).collect(),
                ))
            }
            "and" => {
                if args.is_empty() {
                    return Err(DataError::Contract {
                        detail: "and() requires at least 1 argument".into(),
                    });
                }
                let mut acc = self.eval(&args[0])?.as_bool_vec(n);
                for a in &args[1..] {
                    let rhs = self.eval(a)?.as_bool_vec(n);
                    for i in 0..n {
                        acc[i] &= rhs[i];
                    }
                }
                Ok(EvalVal::ColBool(acc))
            }
            "or" => {
                if args.is_empty() {
                    return Err(DataError::Contract {
                        detail: "or() requires at least 1 argument".into(),
                    });
                }
                let mut acc = self.eval(&args[0])?.as_bool_vec(n);
                for a in &args[1..] {
                    let rhs = self.eval(a)?.as_bool_vec(n);
                    for i in 0..n {
                        acc[i] |= rhs[i];
                    }
                }
                Ok(EvalVal::ColBool(acc))
            }
            "gt" | "ge" | "lt" | "le" | "eq" | "ne" => self.eval_cmp(op, args),
            "where" | "if_else" | "if" => {
                require_arity(op, args, 3)?;
                let cond = self.eval(&args[0])?.as_bool_vec(n);
                let a = self.eval(&args[1])?;
                let b = self.eval(&args[2])?;
                if a.kind() == DslValueKind::Str || b.kind() == DslValueKind::Str {
                    let sa = a.as_str_array(n);
                    let sb = b.as_str_array(n);
                    let mut builder = StringBuilder::with_capacity(n, n * 8);
                    for (i, &c) in cond.iter().enumerate() {
                        if c != 0 {
                            if sa.is_null(i) {
                                builder.append_null();
                            } else {
                                builder.append_value(sa.value(i));
                            }
                        } else if sb.is_null(i) {
                            builder.append_null();
                        } else {
                            builder.append_value(sb.value(i));
                        }
                    }
                    Ok(EvalVal::ColStr(builder.finish()))
                } else {
                    let (av, am) = a.as_f64_vec(n);
                    let (bv, bm) = b.as_f64_vec(n);
                    let mut out_v = Vec::with_capacity(n);
                    let mut out_m = Vec::with_capacity(n);
                    let mut any_null = false;
                    for i in 0..n {
                        let (val, ok) = if cond[i] != 0 {
                            (av[i], am[i])
                        } else {
                            (bv[i], bm[i])
                        };
                        if ok == 0 {
                            out_v.push(f64::NAN);
                            out_m.push(0);
                            any_null = true;
                        } else {
                            out_v.push(val);
                            out_m.push(1);
                        }
                    }
                    Ok(EvalVal::ColF64(
                        out_v,
                        if any_null { Some(out_m) } else { None },
                    ))
                }
            }
            "fill_nan" => {
                require_arity(op, args, 2)?;
                let (xv, xm) = self.eval(&args[0])?.as_f64_vec(n);
                let (fv, fm) = self.eval(&args[1])?.as_f64_vec(n);
                let mut out_v = Vec::with_capacity(n);
                let mut out_m = Vec::with_capacity(n);
                let mut any_null = false;
                for i in 0..n {
                    if xm[i] != 0 && xv[i].is_finite() {
                        out_v.push(xv[i]);
                        out_m.push(1);
                    } else if fm[i] != 0 {
                        out_v.push(fv[i]);
                        out_m.push(1);
                    } else {
                        out_v.push(f64::NAN);
                        out_m.push(0);
                        any_null = true;
                    }
                }
                Ok(EvalVal::ColF64(
                    out_v,
                    if any_null { Some(out_m) } else { None },
                ))
            }
            "coalesce" => {
                if args.is_empty() {
                    return Err(DataError::Contract {
                        detail: "coalesce() requires at least 1 argument".into(),
                    });
                }
                let mut out_v = vec![f64::NAN; n];
                let mut out_m = vec![0u8; n];
                for a in args {
                    let (v, m) = self.eval(a)?.as_f64_vec(n);
                    for i in 0..n {
                        if out_m[i] == 0 && m[i] != 0 && v[i].is_finite() {
                            out_v[i] = v[i];
                            out_m[i] = 1;
                        }
                    }
                }
                let any_null = out_m.contains(&0);
                Ok(EvalVal::ColF64(
                    out_v,
                    if any_null { Some(out_m) } else { None },
                ))
            }
            "add" | "sub" | "mul" | "div" | "pow" | "power" | "min" | "max" => {
                self.eval_binary_math(op, args)
            }
            "neg" | "abs" | "log" | "log10" | "exp" | "sqrt" => self.eval_unary_math(op, args),
            "interp_curve" => self.eval_interp_curve(args),
            "bs_implied_vol" => self.eval_bs_implied_vol(args),
            "bond_ytm" => self.eval_bond_ytm(args),
            "cashflow_irr" => self.eval_cashflow_irr(args),
            "tf_binomial_cb" => self.eval_tf_binomial_cb(args),
            "bs_call" | "bs_put" | "bs_delta" | "bs_gamma" | "bs_vega" | "bs_theta" => {
                self.eval_bs_analytical(op, args)
            }
            "black76_iv" => self.eval_black76_iv(args),
            "bachelier_iv" => self.eval_bachelier_iv(args),
            "merton_dd" => self.eval_merton_dd(args),
            "t_cdf" => self.eval_t_cdf(args),
            "norm_inv" => self.eval_norm_inv(args),
            "ts_delay" => self.eval_ts_delay(args),
            "ffill" => self.eval_ffill(args),
            "lag_g" => self.eval_intraday_lag_g(args),
            "group_cumsum" => self.eval_intraday_group_cum(args, false),
            "group_cummax" => self.eval_intraday_group_cum(args, true),
            "group_cumfrac_mask" => self.eval_intraday_cumfrac_mask(args, false),
            "vol_topq_mask" => self.eval_intraday_cumfrac_mask(args, true),
            "intraday_same_slot_agg" => self.eval_intraday_same_slot_agg(args),
            "lob_ofi" => self.eval_intraday_lob_ofi(args),
            "time_between" => self.eval_intraday_time_between(args),
            _ => Err(DataError::Contract {
                detail: format!(
                    "unsupported operator {op:?} in Stage-1 DataSpec DSL {:?}",
                    self.expr_str
                ),
            }),
        }
    }
}

#[inline]
pub(in crate::panel) fn extract_const_num(node: &DslAst) -> Option<f64> {
    match node {
        DslAst::Lit(LitVal::Num(v)) => Some(*v),
        DslAst::Call { name, args } if name == "neg" && args.len() == 1 => {
            extract_const_num(&args[0]).map(|v| -v)
        }
        _ => None,
    }
}

#[inline]
pub(super) fn require_arity(op: &str, args: &[DslAst], expected: usize) -> Result<(), DataError> {
    if args.len() != expected {
        return Err(DataError::Contract {
            detail: format!(
                "{op}() expects exactly {expected} argument(s), got {}",
                args.len()
            ),
        });
    }
    Ok(())
}

#[inline]
pub(super) fn eval_date_to_vecs(val: EvalVal, n: usize) -> (Vec<i32>, Vec<u8>) {
    match val {
        EvalVal::ColDate(v, m) => (v, m),
        EvalVal::ScalarDate(Some(d)) => (vec![d; n], vec![1u8; n]),
        EvalVal::ScalarDate(None) => (vec![0i32; n], vec![0u8; n]),
        _ => (vec![0i32; n], vec![0u8; n]),
    }
}

#[inline]
pub(super) fn piecewise_linear_clamped(x: f64, pts: &[(f64, f64)]) -> f64 {
    if x <= pts[0].0 {
        return pts[0].1;
    }
    let last = pts.len() - 1;
    if x >= pts[last].0 {
        return pts[last].1;
    }
    for j in 0..last {
        let (k0, y0) = pts[j];
        let (k1, y1) = pts[j + 1];
        if x <= k1 {
            return if k1 == k0 {
                y0
            } else {
                y0 + (x - k0) / (k1 - k0) * (y1 - y0)
            };
        }
    }
    pts[last].1
}

/// Evaluate a Stage-1 DataSpec DSL expression against `table`.
pub fn eval_dsl(
    expr_str: &str,
    table: &DataTable,
    ctx: &DslEvalContext<'_>,
) -> Result<DslEvalResult, DataError> {
    let ast = parse_dsl(expr_str)?;
    let evaluator = Evaluator {
        expr_str,
        table,
        ctx,
        intraday: None,
    };
    let val = evaluator.eval(&ast)?;
    Ok(val.into_column_data(table.num_rows()))
}

/// Evaluate a parsed Stage-1 DSL AST against an intraday bar table with `IntradayBarContext`.
pub(in crate::panel) fn eval_dsl_ast_with_intraday(
    expr_str: &str,
    ast: &DslAst,
    table: &DataTable,
    ctx: &DslEvalContext<'_>,
    intraday: &IntradayBarContext<'_>,
) -> Result<DslEvalResult, DataError> {
    let evaluator = Evaluator {
        expr_str,
        table,
        ctx,
        intraday: Some(intraday),
    };
    let val = evaluator.eval(ast)?;
    Ok(val.into_column_data(table.num_rows()))
}

/// Evaluate a Stage-1 DSL expression as a row-filter boolean mask (`true` = keep).
pub fn eval_dsl_bool_mask(
    expr_str: &str,
    table: &DataTable,
    ctx: &DslEvalContext<'_>,
) -> Result<Vec<bool>, DataError> {
    let ast = parse_dsl(expr_str)?;
    let evaluator = Evaluator {
        expr_str,
        table,
        ctx,
        intraday: None,
    };
    let val = evaluator.eval(&ast)?;
    let mask_u8 = val.as_bool_vec(table.num_rows());
    Ok(mask_u8.into_iter().map(|b| b != 0).collect())
}
