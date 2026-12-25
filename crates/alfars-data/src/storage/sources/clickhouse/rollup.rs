//! Declarative ClickHouse `GROUP BY` intraday rollup SQL compiler & year-chunked pushdown
//! executor (`readonly=1`, credential-free SHA-256 local cache, clean Rust fallback for
//! stateful ops) (L1).
//!
//! Zero hardcoded table names, column names, or session windows: every SQL identifier and
//! expression is compiled strictly from [`IntradayRollupJoinSpec`] + [`ClickHouseTableSpec`]
//! after identifier/clause validation.

use std::collections::HashMap;

use ahash::AHashMap;
use arrow::array::Array;
use chrono::{Datelike, NaiveDate};
use serde_json::json;

use crate::panel::align::common::{
    ParsedRollupAgg, RollupAggKind, parse_rollup_agg, resolve_sym_col, valid_f64,
};
use crate::panel::dataspec::spec_types::{IntradayRollupJoinSpec, parse_hms_strict};
use crate::panel::dataspec::table::{ColumnData, ColumnKind, DataTable};
use crate::panel::dataspec::{DslAst, LitVal, parse_dsl};
use crate::{DataError, Sha256Hasher};

use super::http::{
    MAX_CLICKHOUSE_RESPONSE_BYTES, ensure_readonly_url, execute_http_post, extract_host_secret,
    probe_date_column_format, read_parquet_bytes_to_table, resolve_cache_dir_with_env,
    resolve_qualified_table, verify_table_cutoff_strict, write_cache_bytes_atomic,
};
use super::spec::{
    ClickHouseDateFormat, ClickHouseTableSpec, validate_ch_ident, validate_ch_where_clause,
};

/// ClickHouse representation of the intraday time-of-day column used when compiling
/// `time_between(lo, hi)` and `bar_cutoff_time` predicates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClickHouseTimeFormat {
    /// ClickHouse `DateTime` / `DateTime64`: seconds via `toHour(c)*3600 + toMinute(c)*60 + toSecond(c)`.
    DateTime,
    /// ClickHouse integer `HHMMSS` (`Int32`/`Int64`/`UInt32`/`UInt64`).
    HhmmssInt,
    /// ClickHouse `'HH:MM:SS'` or `'YYYY-MM-DD HH:MM:SS'` string (`String`/`FixedString`).
    HmsStr,
}

impl ClickHouseTimeFormat {
    /// Infer [`ClickHouseTimeFormat`] from a ClickHouse `DESCRIBE TABLE` column type.
    pub fn infer_from_ch_type(raw_type: &str) -> Result<Self, DataError> {
        let mut t = raw_type.trim();
        loop {
            if let Some(inner) = t
                .strip_prefix("Nullable(")
                .and_then(|s| s.strip_suffix(')'))
            {
                t = inner.trim();
                continue;
            }
            if let Some(inner) = t
                .strip_prefix("LowCardinality(")
                .and_then(|s| s.strip_suffix(')'))
            {
                t = inner.trim();
                continue;
            }
            break;
        }
        if t == "DateTime" || t.starts_with("DateTime(") || t.starts_with("DateTime64(") {
            return Ok(Self::DateTime);
        }
        if matches!(
            t,
            "Int32" | "Int64" | "UInt32" | "UInt64" | "Int16" | "UInt16"
        ) {
            return Ok(Self::HhmmssInt);
        }
        if t == "String" || t.starts_with("FixedString(") {
            return Ok(Self::HmsStr);
        }
        Err(DataError::Contract {
            detail: format!("cannot infer ClickHouse time format from column type {raw_type:?}"),
        })
    }

    fn format_time_between_sql(self, time_col: &str, lo_sec: i32, hi_sec: i32) -> String {
        match self {
            Self::DateTime => format!(
                "((toHour({time_col}) * 3600 + toMinute({time_col}) * 60 + toSecond({time_col})) BETWEEN {lo_sec} AND {hi_sec})"
            ),
            Self::HhmmssInt => {
                let lo_hhmmss = sec_to_hhmmss(lo_sec);
                let hi_hhmmss = sec_to_hhmmss(hi_sec);
                format!("({time_col} BETWEEN {lo_hhmmss} AND {hi_hhmmss})")
            }
            Self::HmsStr => {
                let lo_s = sec_to_hms_str(lo_sec);
                let hi_s = sec_to_hms_str(hi_sec);
                format!(
                    "(if(length({time_col}) >= 19, substring({time_col}, 12, 8), {time_col}) BETWEEN '{lo_s}' AND '{hi_s}')"
                )
            }
        }
    }

    fn format_time_le_sql(self, time_col: &str, cutoff_sec: i32) -> String {
        match self {
            Self::DateTime => format!(
                "((toHour({time_col}) * 3600 + toMinute({time_col}) * 60 + toSecond({time_col})) <= {cutoff_sec})"
            ),
            Self::HhmmssInt => format!("({time_col} <= {})", sec_to_hhmmss(cutoff_sec)),
            Self::HmsStr => {
                let cut_s = sec_to_hms_str(cutoff_sec);
                format!(
                    "(if(length({time_col}) >= 19, substring({time_col}, 12, 8), {time_col}) <= '{cut_s}')"
                )
            }
        }
    }
}

fn sec_to_hhmmss(sec: i32) -> i32 {
    let h = sec / 3600;
    let m = (sec % 3600) / 60;
    let s = sec % 60;
    h * 10_000 + m * 100 + s
}

fn sec_to_hms_str(sec: i32) -> String {
    let h = sec / 3600;
    let m = (sec % 3600) / 60;
    let s = sec % 60;
    format!("{h:02}:{m:02}:{s:02}")
}

fn parse_time_bound_ast(node: &DslAst) -> Option<i32> {
    match node {
        DslAst::Lit(LitVal::Str(s)) => parse_hms_strict(s),
        DslAst::Lit(LitVal::Num(v)) if v.is_finite() && v.fract() == 0.0 => {
            let iv = *v as i64;
            if !(0..=235_959).contains(&iv) {
                return None;
            }
            let h = (iv / 10_000) as i32;
            let m = ((iv / 100) % 100) as i32;
            let s = (iv % 100) as i32;
            ((0..=23).contains(&h) && (0..=59).contains(&m) && (0..=59).contains(&s))
                .then_some(h * 3600 + m * 60 + s)
        }
        _ => None,
    }
}

/// Split an inclusive `[start, end]` date range into non-overlapping calendar-year chunks.
pub fn split_date_range_by_year(
    start: NaiveDate,
    end: NaiveDate,
) -> Vec<(i32, NaiveDate, NaiveDate)> {
    if start > end {
        return Vec::new();
    }
    let mut chunks = Vec::new();
    for y in start.year()..=end.year() {
        let jan1 = NaiveDate::from_ymd_opt(y, 1, 1).unwrap_or(start);
        let dec31 = NaiveDate::from_ymd_opt(y, 12, 31).unwrap_or(end);
        let lo = start.max(jan1);
        let hi = end.min(dec31);
        if lo <= hi {
            chunks.push((y, lo, hi));
        }
    }
    chunks
}

struct SqlExprCompiler<'a> {
    derived_sql: &'a HashMap<String, String>,
    time_col: Option<&'a str>,
    time_fmt: ClickHouseTimeFormat,
    key_col: &'a str,
    date_col: &'a str,
}

impl<'a> SqlExprCompiler<'a> {
    /// Compile a pure row-wise Stage-1 DSL AST to safe ClickHouse SQL.
    /// Returns `Ok(None)` when the expression uses stateful/window/unsupported ops
    /// (triggering clean Rust fallback in `joins_intraday.rs`).
    fn compile(&self, node: &DslAst) -> Result<Option<String>, DataError> {
        match node {
            DslAst::Lit(LitVal::Num(v)) => {
                if !v.is_finite() {
                    return Ok(None);
                }
                Ok(Some(format!("({v:?})")))
            }
            DslAst::Lit(LitVal::Bool(b)) => Ok(Some(if *b { "1".into() } else { "0".into() })),
            DslAst::Lit(LitVal::Nan) => Ok(Some("CAST(NULL AS Nullable(Float64))".into())),
            DslAst::Lit(LitVal::Str(s)) => {
                if s.contains('\0') || s.contains('\\') {
                    return Ok(None);
                }
                let escaped = s.replace('\'', "''");
                Ok(Some(format!("'{escaped}'")))
            }
            DslAst::Col(raw) => {
                if let Some(inlined) = self.derived_sql.get(raw) {
                    return Ok(Some(format!("({inlined})")));
                }
                let col = if raw == "symbol" {
                    self.key_col
                } else if raw == "trade_date" {
                    self.date_col
                } else {
                    raw.as_str()
                };
                validate_ch_ident(col, "rollup_expr_col")?;
                Ok(Some(col.to_string()))
            }
            DslAst::Call { name, args } => self.compile_call(name.as_str(), args),
        }
    }

    fn compile_call(&self, name: &str, args: &[DslAst]) -> Result<Option<String>, DataError> {
        // Stateful / window / custom finance operators cleanly fall back to Rust.
        if matches!(
            name,
            "lag_g"
                | "group_cumsum"
                | "group_cummax"
                | "group_cumfrac_mask"
                | "vol_topq_mask"
                | "intraday_same_slot_agg"
                | "lob_ofi"
                | "ts_delay"
                | "ffill"
                | "bar_index_since_listing"
                | "interp_curve"
                | "bs_implied_vol"
                | "bond_ytm"
                | "cashflow_irr"
                | "tf_binomial_cb"
                | "bs_call"
                | "bs_put"
                | "bs_delta"
                | "bs_gamma"
                | "bs_vega"
                | "bs_theta"
                | "black76_iv"
                | "bachelier_iv"
                | "merton_dd"
                | "t_cdf"
                | "norm_inv"
        ) {
            return Ok(None);
        }

        if name == "time_between" {
            let (tc, lo_node, hi_node) = match args {
                [lo, hi] => {
                    let Some(tc) = self.time_col else {
                        return Ok(None);
                    };
                    (tc, lo, hi)
                }
                [DslAst::Col(col_name), lo, hi] => {
                    validate_ch_ident(col_name, "time_between_col")?;
                    (col_name.as_str(), lo, hi)
                }
                _ => return Ok(None),
            };
            let (Some(lo_s), Some(hi_s)) =
                (parse_time_bound_ast(lo_node), parse_time_bound_ast(hi_node))
            else {
                return Ok(None);
            };
            if lo_s > hi_s {
                return Err(DataError::Contract {
                    detail: format!("time_between() requires lo <= hi (got {lo_s} > {hi_s})"),
                });
            }
            return Ok(Some(self.time_fmt.format_time_between_sql(tc, lo_s, hi_s)));
        }

        let mut compiled = Vec::with_capacity(args.len());
        for a in args {
            let Some(s) = self.compile(a)? else {
                return Ok(None);
            };
            compiled.push(s);
        }

        let out = match (name, compiled.as_slice()) {
            ("add", [a, b]) => format!("({a} + {b})"),
            ("sub", [a, b]) => format!("({a} - {b})"),
            ("mul", [a, b]) => format!("({a} * {b})"),
            ("div", [a, b]) => format!("if({b} = 0, NULL, {a} / {b})"),
            ("pow" | "power", [a, b]) => format!("pow({a}, {b})"),
            ("min", [a, b]) => format!("least({a}, {b})"),
            ("max", [a, b]) => format!("greatest({a}, {b})"),
            ("neg", [a]) => format!("(-({a}))"),
            ("abs", [a]) => format!("abs({a})"),
            ("log", [a]) => format!("if({a} > 0, log({a}), NULL)"),
            ("log10", [a]) => format!("if({a} > 0, log10({a}), NULL)"),
            ("exp", [a]) => format!("exp({a})"),
            ("sqrt", [a]) => format!("if({a} >= 0, sqrt({a}), NULL)"),
            ("gt", [a, b]) => format!("({a} > {b})"),
            ("ge", [a, b]) => format!("({a} >= {b})"),
            ("lt", [a, b]) => format!("({a} < {b})"),
            ("le", [a, b]) => format!("({a} <= {b})"),
            ("eq", [a, b]) => format!("({a} = {b})"),
            ("ne", [a, b]) => format!("({a} != {b})"),
            ("not", [a]) => format!("(NOT ({a}))"),
            ("and", parts) if !parts.is_empty() => format!("({})", parts.join(" AND ")),
            ("or", parts) if !parts.is_empty() => format!("({})", parts.join(" OR ")),
            ("where" | "if_else" | "if", [c, a, b]) => format!("if({c}, {a}, {b})"),
            ("fill_nan", [a, b]) => {
                format!("if(isFinite(toFloat64OrZero({a})), {a}, {b})")
            }
            ("coalesce", parts) if !parts.is_empty() => {
                format!("coalesce({})", parts.join(", "))
            }
            ("is_finite" | "isfinite", [a]) => format!("isFinite(toFloat64({a}))"),
            ("is_nan" | "isnan", [a]) => format!("(NOT isFinite(toFloat64({a})))"),
            _ => return Ok(None),
        };
        Ok(Some(out))
    }
}

/// Compile a safe declarative ClickHouse `GROUP BY (<key_col>, <date_col>)` SQL query for a
/// single `[start_date, end_date]` slice from [`IntradayRollupJoinSpec`] + [`ClickHouseTableSpec`].
///
/// Returns `Ok(None)` when the spec is not eligible for server-side pushdown (e.g. stateful
/// `lag_g` / `lob_ofi` / `vol_topq_mask` ops, night-session rollover clock, or unsupported
/// expressions), signaling the caller to fall back cleanly to the local Rust rollup engine.
#[allow(
    clippy::too_many_arguments,
    reason = "explicit declarative ClickHouse rollup compiler parameters"
)]
pub fn try_compile_clickhouse_rollup_sql(
    spec: &IntradayRollupJoinSpec,
    ch_spec: &ClickHouseTableSpec,
    database: Option<&str>,
    date_format: ClickHouseDateFormat,
    time_col: Option<&str>,
    time_format: ClickHouseTimeFormat,
    start_date: Option<NaiveDate>,
    end_date: Option<NaiveDate>,
) -> Result<Option<String>, DataError> {
    spec.validate()?;
    ch_spec.validate()?;

    let effective_clock = spec
        .session_clock
        .as_ref()
        .or(spec.source.session_clock.as_ref());
    if effective_clock.is_some_and(|c| c.night_rollover_sec().is_some()) {
        return Ok(None);
    }

    let key_col = spec.right_key.trim();
    let date_col = spec.source.date_col.trim();
    if key_col.is_empty() || date_col.is_empty() {
        return Ok(None);
    }
    validate_ch_ident(key_col, "rollup_key_col")?;
    validate_ch_ident(date_col, "rollup_date_col")?;
    if let Some(tc) = time_col {
        validate_ch_ident(tc, "rollup_time_col")?;
    }

    // Inline pure row-wise `bar_derived` sequentially; bail out to Rust fallback on stateful ops.
    let mut derived_sql: HashMap<String, String> = HashMap::new();
    for (col_name, expr_str) in &spec.bar_derived {
        validate_ch_ident(col_name, "bar_derived")?;
        let ast = parse_dsl(expr_str)?;
        let compiler = SqlExprCompiler {
            derived_sql: &derived_sql,
            time_col,
            time_fmt: time_format,
            key_col,
            date_col,
        };
        let Some(sql_expr) = compiler.compile(&ast)? else {
            return Ok(None);
        };
        derived_sql.insert(col_name.clone(), sql_expr);
    }

    let compiler = SqlExprCompiler {
        derived_sql: &derived_sql,
        time_col,
        time_fmt: time_format,
        key_col,
        date_col,
    };

    let mut select_items: Vec<String> = vec![
        format!("{key_col} AS {key_col}"),
        format!("{date_col} AS {date_col}"),
    ];

    fn finite_unary_cond(expr_sql: &str, cond: Option<&str>) -> String {
        match cond {
            Some(c) => format!("(isFinite(toFloat64({expr_sql})) AND ({c}))"),
            None => format!("isFinite(toFloat64({expr_sql}))"),
        }
    }

    fn finite_pair_cond(y_sql: &str, x_sql: &str, cond: Option<&str>) -> String {
        match cond {
            Some(c) => {
                format!("(isFinite(toFloat64({y_sql})) AND isFinite(toFloat64({x_sql})) AND ({c}))")
            }
            None => format!("(isFinite(toFloat64({y_sql})) AND isFinite(toFloat64({x_sql})))"),
        }
    }

    fn guarded_agg(fc: &str, min_cnt: usize, expr_sql: &str) -> String {
        format!("if(countIf({fc}) >= {min_cnt}, {expr_sql}, CAST(NULL AS Nullable(Float64)))")
    }

    for (out_col, expr_str) in &spec.aggs {
        validate_ch_ident(out_col, "rollup_agg_alias")?;
        let parsed = parse_rollup_agg(expr_str)?;
        let cond_sql = match &parsed.cond {
            Some(c_ast) => match compiler.compile(c_ast)? {
                Some(s) => Some(s),
                None => return Ok(None),
            },
            None => None,
        };

        let agg_sql = match (&parsed.kind, cond_sql.as_deref()) {
            (RollupAggKind::Sum(a), cond) => {
                let Some(e) = compiler.compile(a)? else {
                    return Ok(None);
                };
                let fc = finite_unary_cond(&e, cond);
                guarded_agg(&fc, 1, &format!("toFloat64(sumIf({e}, {fc}))"))
            }
            (RollupAggKind::Mean(a), cond) => {
                let Some(e) = compiler.compile(a)? else {
                    return Ok(None);
                };
                let fc = finite_unary_cond(&e, cond);
                guarded_agg(&fc, 1, &format!("toFloat64(avgIf({e}, {fc}))"))
            }
            (RollupAggKind::Std(a), cond) => {
                let Some(e) = compiler.compile(a)? else {
                    return Ok(None);
                };
                let fc = finite_unary_cond(&e, cond);
                guarded_agg(&fc, 2, &format!("toFloat64(stddevSampIf({e}, {fc}))"))
            }
            (RollupAggKind::Skew(a), cond) => {
                let Some(e) = compiler.compile(a)? else {
                    return Ok(None);
                };
                let fc = finite_unary_cond(&e, cond);
                guarded_agg(&fc, 3, &format!("toFloat64(skewPopIf({e}, {fc}))"))
            }
            (RollupAggKind::Kurt(a), cond) => {
                let Some(e) = compiler.compile(a)? else {
                    return Ok(None);
                };
                let fc = finite_unary_cond(&e, cond);
                guarded_agg(&fc, 4, &format!("(toFloat64(kurtPopIf({e}, {fc})) - 3.0)"))
            }
            (RollupAggKind::Min(a), cond) => {
                let Some(e) = compiler.compile(a)? else {
                    return Ok(None);
                };
                let fc = finite_unary_cond(&e, cond);
                guarded_agg(&fc, 1, &format!("toFloat64(minIf({e}, {fc}))"))
            }
            (RollupAggKind::Max(a), cond) => {
                let Some(e) = compiler.compile(a)? else {
                    return Ok(None);
                };
                let fc = finite_unary_cond(&e, cond);
                guarded_agg(&fc, 1, &format!("toFloat64(maxIf({e}, {fc}))"))
            }
            (RollupAggKind::First(a), cond) => {
                let Some(tc) = time_col else {
                    return Ok(None);
                };
                let Some(e) = compiler.compile(a)? else {
                    return Ok(None);
                };
                let fc = finite_unary_cond(&e, cond);
                guarded_agg(&fc, 1, &format!("toFloat64(argMinIf({e}, {tc}, {fc}))"))
            }
            (RollupAggKind::Last(a), cond) => {
                let Some(tc) = time_col else {
                    return Ok(None);
                };
                let Some(e) = compiler.compile(a)? else {
                    return Ok(None);
                };
                let fc = finite_unary_cond(&e, cond);
                guarded_agg(&fc, 1, &format!("toFloat64(argMaxIf({e}, {tc}, {fc}))"))
            }
            (RollupAggKind::Count(None), None) => "toFloat64(count())".to_string(),
            (RollupAggKind::Count(Some(a)), None) => {
                let Some(e) = compiler.compile(a)? else {
                    return Ok(None);
                };
                format!("toFloat64(countIf(isFinite(toFloat64({e}))))")
            }
            (RollupAggKind::Count(None), Some(c)) => format!("toFloat64(countIf({c}))"),
            (RollupAggKind::Count(Some(a)), Some(c)) => {
                let Some(e) = compiler.compile(a)? else {
                    return Ok(None);
                };
                format!("toFloat64(countIf(isFinite(toFloat64({e})) AND ({c})))")
            }
            (RollupAggKind::Corr(y, x), cond) => {
                let (Some(ye), Some(xe)) = (compiler.compile(y)?, compiler.compile(x)?) else {
                    return Ok(None);
                };
                let fc = finite_pair_cond(&ye, &xe, cond);
                guarded_agg(&fc, 2, &format!("toFloat64(corrIf({ye}, {xe}, {fc}))"))
            }
            (RollupAggKind::Cov(y, x), None) => {
                let (Some(ye), Some(xe)) = (compiler.compile(y)?, compiler.compile(x)?) else {
                    return Ok(None);
                };
                let fc = finite_pair_cond(&ye, &xe, None);
                guarded_agg(&fc, 2, &format!("toFloat64(covarSampIf({ye}, {xe}, {fc}))"))
            }
            (RollupAggKind::Cov(_, _), Some(_)) => return Ok(None),
            (RollupAggKind::Quantile(a, q), None) => {
                let Some(e) = compiler.compile(a)? else {
                    return Ok(None);
                };
                let fc = finite_unary_cond(&e, None);
                guarded_agg(
                    &fc,
                    1,
                    &format!("toFloat64(quantileExactIf({q:?})({e}, {fc}))"),
                )
            }
            (RollupAggKind::Quantile(_, _), Some(_)) => return Ok(None),
        };
        select_items.push(format!("{agg_sql} AS {out_col}"));
    }

    let qualified_table = resolve_qualified_table(ch_spec, database)?;
    let mut predicates: Vec<String> = Vec::new();
    if let Some(ref w) = ch_spec.where_clause {
        validate_ch_where_clause(w)?;
        predicates.push(format!("({})", w.trim()));
    }
    if let Some(ref f_expr) = spec.filter
        && !f_expr.trim().is_empty()
    {
        let f_ast = parse_dsl(f_expr)?;
        let Some(f_sql) = compiler.compile(&f_ast)? else {
            return Ok(None);
        };
        predicates.push(format!("({f_sql})"));
    }
    if let Some(ref cut_hms) = spec.bar_cutoff_time {
        let Some(tc) = time_col else {
            return Ok(None);
        };
        let cut_sec = parse_hms_strict(cut_hms).ok_or_else(|| DataError::Contract {
            detail: format!("invalid IntradayRollupJoin.bar_cutoff_time {cut_hms:?}"),
        })?;
        predicates.push(time_format.format_time_le_sql(tc, cut_sec));
    }
    if let Some(s) = start_date {
        predicates.push(format!(
            "{date_col} >= {}",
            date_format.format_date_literal(s, false)
        ));
    }
    if let Some(e) = end_date {
        predicates.push(format!(
            "{date_col} <= {}",
            date_format.format_date_literal(e, true)
        ));
    }

    let mut sql = format!("SELECT {} FROM {qualified_table}", select_items.join(", "));
    if ch_spec.final_ {
        sql.push_str(" FINAL");
    }
    if !predicates.is_empty() {
        sql.push_str(" WHERE ");
        sql.push_str(&predicates.join(" AND "));
    }
    sql.push_str(&format!(" GROUP BY {key_col}, {date_col} FORMAT Parquet"));
    Ok(Some(sql))
}

/// Deterministic credential-free 64-hex-char SHA-256 disk cache key for a ClickHouse rollup slice.
pub fn compute_clickhouse_rollup_cache_key(
    spec: &IntradayRollupJoinSpec,
    ch_spec: &ClickHouseTableSpec,
    start_date: Option<NaiveDate>,
    end_date: Option<NaiveDate>,
) -> String {
    let payload = json!({
        "aggs": spec.aggs,
        "bar_cutoff_time": spec.bar_cutoff_time,
        "bar_derived": spec.bar_derived,
        "date_col": spec.source.date_col,
        "date_format": ch_spec.date_format,
        "end_date": end_date.map(|d| d.format("%Y-%m-%d").to_string()),
        "filter": spec.filter,
        "final": ch_spec.final_,
        "kind": "clickhouse_rollup_v1",
        "right_key": spec.right_key,
        "start_date": start_date.map(|d| d.format("%Y-%m-%d").to_string()),
        "table": ch_spec.table,
        "timestamp_col": spec.source.timestamp_col,
        "where_clause": ch_spec.where_clause,
    });
    let raw = serde_json::to_string(&payload).unwrap_or_default();
    Sha256Hasher::digest_hex(raw.as_bytes())
}

fn probe_time_column_format(
    endpoint: &str,
    qualified_table: &str,
    time_col: &str,
    user: Option<&str>,
    password: Option<&str>,
    timeout_secs: u64,
    secrets: &[String],
) -> Result<ClickHouseTimeFormat, DataError> {
    validate_ch_ident(time_col, "rollup_time_col")?;
    let probe_sql = format!("DESCRIBE TABLE {qualified_table} FORMAT TabSeparated");
    let raw = execute_http_post(
        endpoint.to_string(),
        probe_sql,
        user.map(str::to_string),
        password.map(str::to_string),
        timeout_secs,
        secrets.to_vec(),
    )?;
    let text = String::from_utf8_lossy(&raw);
    for line in text.lines() {
        let mut cols = line.split('\t');
        if let (Some(name), Some(ch_type)) = (cols.next(), cols.next())
            && name.trim() == time_col
        {
            return ClickHouseTimeFormat::infer_from_ch_type(ch_type);
        }
    }
    Ok(ClickHouseTimeFormat::DateTime)
}

/// Execute a year-chunked read-only (`?readonly=1`) ClickHouse `GROUP BY` rollup pushdown with
/// per-year SHA-256 local Parquet caching and strict post-query cutoff verification.
///
/// Returns `Ok(None)` when the rollup contains stateful/unsupported ops requiring local Rust
/// evaluation.
pub fn try_load_clickhouse_rollup_with_env<F>(
    spec: &IntradayRollupJoinSpec,
    ch_spec: &ClickHouseTableSpec,
    min_date: Option<NaiveDate>,
    cutoff: Option<NaiveDate>,
    env_lookup: F,
) -> Result<Option<DataTable>, DataError>
where
    F: Fn(&str) -> Option<String>,
{
    let time_col = spec.source.timestamp_col.as_deref();
    // Quick dry-run compile check before touching network or env vars so stateful ops fall back
    // immediately without requiring ClickHouse probes.
    let probe_fmt = ClickHouseDateFormat::parse_opt(ch_spec.date_format.as_deref())?
        .unwrap_or(ClickHouseDateFormat::Date);
    if try_compile_clickhouse_rollup_sql(
        spec,
        ch_spec,
        None,
        probe_fmt,
        time_col,
        ClickHouseTimeFormat::DateTime,
        min_date,
        cutoff,
    )?
    .is_none()
    {
        return Ok(None);
    }

    let chunks: Vec<(Option<NaiveDate>, Option<NaiveDate>)> = match (min_date, cutoff) {
        (Some(s), Some(e)) => split_date_range_by_year(s, e)
            .into_iter()
            .map(|(_, lo, hi)| (Some(lo), Some(hi)))
            .collect(),
        other => vec![other],
    };
    if chunks.is_empty() {
        return Ok(Some(DataTable::empty()));
    }

    let cache_dir = resolve_cache_dir_with_env(ch_spec, &env_lookup);
    let date_col = spec.source.date_col.as_str();

    // Check if every year chunk is already satisfied from local disk cache (100% offline path).
    let mut cached_tables: Vec<Option<DataTable>> = Vec::with_capacity(chunks.len());
    let mut all_cached = true;
    for &(lo, hi) in &chunks {
        let key = compute_clickhouse_rollup_cache_key(spec, ch_spec, lo, hi);
        let hit = if let Some(ref dir) = cache_dir {
            let p = dir.join(format!("ch_rollup_{key}.parquet"));
            if let Some(bytes) = crate::storage::fs_read::read_regular_nofollow_opt(
                &p,
                MAX_CLICKHOUSE_RESPONSE_BYTES,
            )? {
                let tbl = read_parquet_bytes_to_table(&bytes)?;
                if let Some(c) = cutoff {
                    verify_table_cutoff_strict(&tbl, date_col, c)?;
                }
                Some(tbl)
            } else {
                None
            }
        } else {
            None
        };
        if hit.is_none() {
            all_cached = false;
        }
        cached_tables.push(hit);
    }

    if all_cached {
        let non_empty: Vec<DataTable> = cached_tables
            .into_iter()
            .flatten()
            .filter(|t| !t.is_empty())
            .collect();
        return Ok(Some(if non_empty.is_empty() {
            DataTable::empty()
        } else {
            DataTable::concat_tables(non_empty)?
        }));
    }

    // Resolve connection parameters strictly from env vars.
    let raw_url = env_lookup(&ch_spec.url_env)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| DataError::Contract {
            detail: format!(
                "ClickHouse URL environment variable {:?} is not set or empty",
                ch_spec.url_env
            ),
        })?;
    let user = env_lookup(&ch_spec.user_env)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let password = env_lookup(&ch_spec.password_env);
    let database = env_lookup(&ch_spec.database_env)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let mut secrets: Vec<String> = vec![raw_url.clone()];
    if let Some(host) = extract_host_secret(&raw_url) {
        secrets.push(host);
    }
    if let Some(ref u) = user {
        secrets.push(u.clone());
    }
    if let Some(ref p) = password
        && !p.is_empty()
    {
        secrets.push(p.clone());
    }

    let endpoint = ensure_readonly_url(&raw_url)?;
    let qualified_table = resolve_qualified_table(ch_spec, database.as_deref())?;

    let resolved_date_fmt = match ClickHouseDateFormat::parse_opt(ch_spec.date_format.as_deref())? {
        Some(f) => f,
        None => probe_date_column_format(
            &endpoint,
            &qualified_table,
            date_col,
            user.as_deref(),
            password.as_deref(),
            ch_spec.timeout_secs,
            &secrets,
        )?,
    };
    let resolved_time_fmt = if let Some(tc) = time_col {
        probe_time_column_format(
            &endpoint,
            &qualified_table,
            tc,
            user.as_deref(),
            password.as_deref(),
            ch_spec.timeout_secs,
            &secrets,
        )?
    } else {
        ClickHouseTimeFormat::DateTime
    };

    let mut out_tables = Vec::with_capacity(chunks.len());
    for ((lo, hi), cached_opt) in chunks.into_iter().zip(cached_tables) {
        if let Some(tbl) = cached_opt {
            if !tbl.is_empty() {
                out_tables.push(tbl);
            }
            continue;
        }
        let Some(sql) = try_compile_clickhouse_rollup_sql(
            spec,
            ch_spec,
            database.as_deref(),
            resolved_date_fmt,
            time_col,
            resolved_time_fmt,
            lo,
            hi,
        )?
        else {
            return Ok(None);
        };
        let body = execute_http_post(
            endpoint.clone(),
            sql,
            user.clone(),
            password.clone(),
            ch_spec.timeout_secs,
            secrets.clone(),
        )?;
        let tbl = read_parquet_bytes_to_table(&body)?;
        if let Some(c) = cutoff {
            verify_table_cutoff_strict(&tbl, date_col, c)?;
        }
        if let Some(ref dir) = cache_dir {
            let key = compute_clickhouse_rollup_cache_key(spec, ch_spec, lo, hi);
            write_cache_bytes_atomic(dir, &format!("rollup_{key}"), &body);
        }
        if !tbl.is_empty() {
            out_tables.push(tbl);
        }
    }

    Ok(Some(if out_tables.is_empty() {
        DataTable::empty()
    } else {
        DataTable::concat_tables(out_tables)?
    }))
}

/// Scatter a pre-aggregated ClickHouse `(key, date) -> aggs` table onto the primary daily grid.
pub(crate) fn scatter_clickhouse_rollup_onto_primary(
    table: &mut DataTable,
    rolled: &DataTable,
    j: &IntradayRollupJoinSpec,
    key_col: &str,
    primary_dates: &(Vec<i32>, Vec<u8>),
    parsed_aggs: &[(String, String, ParsedRollupAgg)],
) -> Result<(), DataError> {
    let n_primary = table.num_rows();
    if rolled.is_empty() {
        for (out_col, _, parsed) in parsed_aggs {
            let col = if parsed.is_count() {
                ColumnData::f64_non_null(vec![0.0; n_primary])
            } else {
                ColumnData::full_null(ColumnKind::F64, n_primary)
            };
            table.set_column(out_col.clone(), col)?;
        }
        return Ok(());
    }
    let r_sym_col = resolve_sym_col(rolled, &j.right_key);
    let r_sym_arr = rolled
        .column(&r_sym_col)
        .ok_or_else(|| DataError::Contract {
            detail: format!("ClickHouse rollup result missing key column {r_sym_col:?}"),
        })?
        .to_str_array();
    let (r_days, r_valid) = rolled
        .column(&j.source.date_col)
        .ok_or_else(|| DataError::Contract {
            detail: format!(
                "ClickHouse rollup result missing date column {:?}",
                j.source.date_col
            ),
        })?
        .to_date32();
    let mut row_map: AHashMap<(&str, i32), usize> = AHashMap::with_capacity(rolled.num_rows());
    for r in 0..rolled.num_rows() {
        if !r_sym_arr.is_null(r) && r_valid[r] != 0 {
            row_map.insert((r_sym_arr.value(r), r_days[r]), r);
        }
    }
    let left_key = if table.has_column(&j.left_key) {
        j.left_key.as_str()
    } else {
        key_col
    };
    let left_sym_arr = table
        .column(left_key)
        .ok_or_else(|| DataError::Contract {
            detail: format!("IntradayRollupJoin missing primary left_key column {left_key:?}"),
        })?
        .to_str_array();
    let (p_days, p_valid) = primary_dates;

    let mut agg_outputs: Vec<(String, ColumnData)> = Vec::with_capacity(parsed_aggs.len());
    for (out_col, _, parsed) in parsed_aggs {
        let (vals, mask) = rolled
            .column(out_col)
            .ok_or_else(|| DataError::Contract {
                detail: format!("ClickHouse rollup result missing agg column {out_col:?}"),
            })?
            .to_f64_with_valid();
        let is_count = parsed.is_count();
        let mut out_v = Vec::with_capacity(n_primary);
        let mut out_m = Vec::with_capacity(n_primary);
        let mut any_null = false;
        for (row, (&d, &m)) in p_days.iter().zip(p_valid.iter()).enumerate() {
            let matched = if !left_sym_arr.is_null(row) && m != 0 {
                row_map
                    .get(&(left_sym_arr.value(row), d))
                    .and_then(|&rr| valid_f64(&vals, &mask, rr))
            } else {
                None
            };
            match matched {
                Some(v) => {
                    out_v.push(v);
                    out_m.push(1u8);
                }
                None if is_count => {
                    out_v.push(0.0);
                    out_m.push(1u8);
                }
                None => {
                    out_v.push(f64::NAN);
                    out_m.push(0u8);
                    any_null = true;
                }
            }
        }
        agg_outputs.push((
            out_col.clone(),
            ColumnData::F64 {
                values: out_v,
                valid: if any_null { Some(out_m) } else { None },
            },
        ));
    }
    for (out_col, col_data) in agg_outputs {
        table.set_column(out_col, col_data)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::panel::dataspec::spec_types::{SessionClock, TableSource};

    fn make_ch_rollup_spec(
        bar_derived: Vec<(&str, &str)>,
        aggs: Vec<(&str, &str)>,
    ) -> (IntradayRollupJoinSpec, ClickHouseTableSpec) {
        let ch = ClickHouseTableSpec::new("market_bars")
            .with_date_format("date")
            .with_where_clause("volume > 0");
        let ts = TableSource::new(ch.clone())
            .with_key("symbol")
            .with_date_col("trade_date")
            .with_timestamp_col("bar_ts");
        let mut spec = IntradayRollupJoinSpec::new(ts);
        spec.left_key = "symbol".into();
        spec.right_key = "symbol".into();
        spec.bar_derived = bar_derived
            .into_iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        spec.aggs = aggs
            .into_iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        (spec, ch)
    }

    #[test]
    fn rollup_sql_compiles_conditional_time_slices_and_chunks_years() {
        let (spec, ch) = make_ch_rollup_spec(
            vec![("ret", "(close - open) / open")],
            vec![
                (
                    "open_vol",
                    "sum_if(volume, time_between('09:30:00', '10:00:00'))",
                ),
                (
                    "pm_mean_ret",
                    "mean_if(ret, time_between('13:00:00', '15:00:00'))",
                ),
                (
                    "am_std_ret",
                    "std_if(ret, time_between('09:30:00', '11:30:00'))",
                ),
                (
                    "am_skew_ret",
                    "skew_if(ret, time_between('09:30:00', '11:30:00'))",
                ),
                (
                    "am_kurt_ret",
                    "kurt_if(ret, time_between('09:30:00', '11:30:00'))",
                ),
                (
                    "am_corr",
                    "corr_if(ret, volume, time_between('09:30:00', '11:30:00'))",
                ),
                ("active_cnt", "count_if(volume > 100)"),
                (
                    "last_am_px",
                    "last_if(close, time_between('09:30:00', '11:30:00'))",
                ),
            ],
        );

        let d0 = NaiveDate::from_ymd_opt(2023, 11, 1).unwrap();
        let d1 = NaiveDate::from_ymd_opt(2024, 3, 15).unwrap();
        let chunks = split_date_range_by_year(d0, d1);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].0, 2023);
        assert_eq!(chunks[1].0, 2024);

        let sql = try_compile_clickhouse_rollup_sql(
            &spec,
            &ch,
            Some("research"),
            ClickHouseDateFormat::Date,
            Some("bar_ts"),
            ClickHouseTimeFormat::DateTime,
            Some(chunks[0].1),
            Some(chunks[0].2),
        )
        .unwrap()
        .expect("pure conditional rollup must compile to ClickHouse GROUP BY SQL");

        assert!(sql.contains("FROM research.market_bars"));
        assert!(sql.contains("if(countIf((isFinite(toFloat64(volume)) AND (((toHour(bar_ts) * 3600 + toMinute(bar_ts) * 60 + toSecond(bar_ts)) BETWEEN 34200 AND 36000)))) >= 1, toFloat64(sumIf(volume, (isFinite(toFloat64(volume)) AND (((toHour(bar_ts) * 3600 + toMinute(bar_ts) * 60 + toSecond(bar_ts)) BETWEEN 34200 AND 36000))))), CAST(NULL AS Nullable(Float64))) AS open_vol"));
        assert!(sql.contains(">= 1, toFloat64(avgIf("));
        assert!(sql.contains(">= 2, toFloat64(stddevSampIf("));
        assert!(sql.contains(">= 3, toFloat64(skewPopIf("));
        assert!(sql.contains(">= 4, (toFloat64(kurtPopIf("));
        assert!(sql.contains(">= 2, toFloat64(corrIf("));
        assert!(sql.contains("isFinite(toFloat64(volume))"));
        assert!(sql.contains("toFloat64(countIf((volume > (100.0)))) AS active_cnt"));
        assert!(sql.contains(">= 1, toFloat64(argMaxIf(close, bar_ts,"));
        assert!(sql.contains("CAST(NULL AS Nullable(Float64))"));
        assert!(sql.contains("GROUP BY symbol, trade_date FORMAT Parquet"));

        // Cache keys are credential-free and deterministic
        let k1 = compute_clickhouse_rollup_cache_key(&spec, &ch, Some(d0), Some(d1));
        let k2 = compute_clickhouse_rollup_cache_key(&spec, &ch, Some(d0), Some(d1));
        assert_eq!(k1, k2);
        assert_eq!(k1.len(), 64);
    }

    #[test]
    fn rollup_sql_returns_none_for_stateful_ops_and_night_rollover() {
        let (spec_stateful, ch) = make_ch_rollup_spec(
            vec![("prev_c", "lag_g(close, 1)")],
            vec![("sum_prev", "sum(prev_c)")],
        );
        assert!(
            try_compile_clickhouse_rollup_sql(
                &spec_stateful,
                &ch,
                None,
                ClickHouseDateFormat::Date,
                Some("bar_ts"),
                ClickHouseTimeFormat::DateTime,
                None,
                None,
            )
            .unwrap()
            .is_none(),
            "stateful lag_g must cleanly fall back to Rust"
        );

        let (mut spec_night, ch2) = make_ch_rollup_spec(vec![], vec![("v", "sum(volume)")]);
        spec_night.session_clock = Some(SessionClock::CnFutures);
        assert!(
            try_compile_clickhouse_rollup_sql(
                &spec_night,
                &ch2,
                None,
                ClickHouseDateFormat::Date,
                Some("bar_ts"),
                ClickHouseTimeFormat::DateTime,
                None,
                None,
            )
            .unwrap()
            .is_none(),
            "night rollover clock must cleanly fall back to Rust"
        );
    }
}
