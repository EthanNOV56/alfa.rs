//! Shared key atoms, output buffers, row-ordering/calendar helpers, and slice
//! rollup aggregators for all Stage-1 PIT join families (L1).
//!
//! Pure leaf inside `panel::align` — every join kernel (`joins`, `joins_event`,
//! `joins_dense`, `joins_futures`, `joins_options`, `joins_ext`, `joins_intraday`)
//! depends strictly downward on `common` with zero sibling back-edges.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashSet};

use arrow::array::{Array, StringBuilder};

use crate::DataError;
use crate::panel::dataspec::dsl::{DslEvalContext, eval_dsl_bool_mask, extract_const_num};
use crate::panel::dataspec::dsl_parse::{DslAst, ast_referenced_cols, parse_dsl};
use crate::panel::dataspec::table::{ColumnData, DataTable};

#[inline]
pub(super) fn valid_f64(vals: &[f64], mask: &[u8], i: usize) -> Option<f64> {
    if mask.get(i).copied().unwrap_or(0) != 0 {
        vals.get(i).copied().filter(|v| v.is_finite())
    } else {
        None
    }
}

pub(super) fn apply_join_filter(
    table: DataTable,
    filter_expr: Option<&str>,
) -> Result<DataTable, DataError> {
    let Some(expr) = filter_expr else {
        return Ok(table);
    };
    if expr.trim().is_empty() || table.is_empty() {
        return Ok(table);
    }
    let ctx = DslEvalContext::default();
    let mask = eval_dsl_bool_mask(expr, &table, &ctx)?;
    Ok(table.filter_mask(&mask))
}

/// Resolve physical value columns and their output aliases from a join source table.
/// Returns `Vec<(physical_col_name, output_col_name)>`.
pub(super) fn resolve_value_col_mapping(
    src: &DataTable,
    keep_keys: &[&str],
    fields: Option<&[String]>,
    aliases: &BTreeMap<String, String>,
) -> Result<Vec<(String, String)>, DataError> {
    if let Some(phys) = fields {
        let missing: Vec<&String> = phys.iter().filter(|c| !src.has_column(c)).collect();
        if !missing.is_empty() {
            return Err(DataError::Contract {
                detail: format!(
                    "join requested missing field(s) {missing:?} (available: {:?})",
                    src.column_names()
                ),
            });
        }
        let mut out = Vec::with_capacity(phys.len());
        let mut seen = HashSet::new();
        for p in phys {
            if seen.insert(p.as_str()) {
                let target = aliases.get(p).cloned().unwrap_or_else(|| p.clone());
                out.push((p.clone(), target));
            }
        }
        Ok(out)
    } else {
        let mut out = Vec::new();
        for (name, _) in src.columns() {
            if keep_keys.contains(&name.as_str()) {
                continue;
            }
            let target = aliases.get(name).cloned().unwrap_or_else(|| name.clone());
            out.push((name.clone(), target));
        }
        Ok(out)
    }
}

/// Parsed `Date32` epoch-day buffer `(days, valid)`.
pub type ParsedDates = (Vec<i32>, Vec<u8>);

#[derive(Hash, PartialEq, Eq)]
pub(super) enum KeyAtom {
    Date(i32),
    Str(String),
}

#[derive(Hash, PartialEq, Eq)]
pub(super) enum UniqueAtom<'a> {
    F64(u64),
    I64(i64),
    Bool(u8),
    Date32(i32),
    Str(&'a str),
}

pub(super) enum AggOutBuf {
    F64 { values: Vec<f64>, valid: Vec<u8> },
    Date32 { values: Vec<i32>, valid: Vec<u8> },
    Str { values: Vec<Option<String>> },
}

impl AggOutBuf {
    pub(super) fn set_null(&mut self, row: usize) {
        match self {
            Self::F64 { values, valid } => {
                values[row] = f64::NAN;
                valid[row] = 0;
            }
            Self::Date32 { values, valid } => {
                values[row] = 0;
                valid[row] = 0;
            }
            Self::Str { values } => {
                values[row] = None;
            }
        }
    }

    pub(super) fn copy_cell(&mut self, src_row: usize, dst_row: usize) {
        match self {
            Self::F64 { values, valid } => {
                values[dst_row] = values[src_row];
                valid[dst_row] = valid[src_row];
            }
            Self::Date32 { values, valid } => {
                values[dst_row] = values[src_row];
                valid[dst_row] = valid[src_row];
            }
            Self::Str { values } => {
                values[dst_row] = values[src_row].clone();
            }
        }
    }

    pub(super) fn into_column_data(self) -> ColumnData {
        match self {
            Self::F64 { values, valid } => ColumnData::f64_nullable(values, valid),
            Self::Date32 { values, valid } => ColumnData::date32_nullable(values, valid),
            Self::Str { values } => {
                let mut b = StringBuilder::with_capacity(values.len(), values.len() * 8);
                for opt in values {
                    match opt {
                        Some(s) => b.append_value(s),
                        None => b.append_null(),
                    }
                }
                ColumnData::Str(b.finish())
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

pub(super) fn resolve_join_left_key<'a>(
    table: &DataTable,
    left_on: Option<&'a str>,
    by: &'a str,
    primary_key: &'a str,
    join_name: &str,
) -> Result<&'a str, DataError> {
    if let Some(l) = left_on {
        if !table.has_column(l) {
            return Err(DataError::Contract {
                detail: format!(
                    "{join_name} left_on column {l:?} not found on left table (available: {:?})",
                    table.column_names()
                ),
            });
        }
        Ok(l)
    } else if table.has_column(by) {
        Ok(by)
    } else if table.has_column(primary_key) {
        Ok(primary_key)
    } else {
        Err(DataError::Contract {
            detail: format!(
                "{join_name} left key column {by:?} not found on left table (available: {:?})",
                table.column_names()
            ),
        })
    }
}

/// Compare two rows of `col` deterministically with nulls-first (`None < Some`, matching Polars
/// `nulls_last=False`). For `F64`, `NaN` is treated as null so finite values always win over `NaN`.
pub(super) fn cmp_col_rows(col: &ColumnData, a: usize, b: usize) -> Ordering {
    match col {
        ColumnData::F64 { values, valid } => {
            let a_null = valid.as_ref().is_some_and(|m| m[a] == 0) || values[a].is_nan();
            let b_null = valid.as_ref().is_some_and(|m| m[b] == 0) || values[b].is_nan();
            match (a_null, b_null) {
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Less,
                (false, true) => Ordering::Greater,
                (false, false) => values[a].total_cmp(&values[b]),
            }
        }
        ColumnData::I64 { values, valid } => {
            let ka = (!valid.as_ref().is_some_and(|m| m[a] == 0)).then_some(values[a]);
            let kb = (!valid.as_ref().is_some_and(|m| m[b] == 0)).then_some(values[b]);
            ka.cmp(&kb)
        }
        ColumnData::Bool { values, valid } => {
            let ka = (!valid.as_ref().is_some_and(|m| m[a] == 0)).then_some(values[a] != 0);
            let kb = (!valid.as_ref().is_some_and(|m| m[b] == 0)).then_some(values[b] != 0);
            ka.cmp(&kb)
        }
        ColumnData::Date32 { values, valid } => {
            let ka = (!valid.as_ref().is_some_and(|m| m[a] == 0)).then_some(values[a]);
            let kb = (!valid.as_ref().is_some_and(|m| m[b] == 0)).then_some(values[b]);
            ka.cmp(&kb)
        }
        ColumnData::Str(arr) => {
            let ka = (!arr.is_null(a)).then(|| arr.value(a));
            let kb = (!arr.is_null(b)).then(|| arr.value(b));
            ka.cmp(&kb)
        }
    }
}

/// Stably sort `(event_day, orig_row_idx)` pairs by `(event_day, *order_cols, orig_row_idx)`.
pub(super) fn sort_events_with_order_by(evs: &mut [(i32, usize)], order_cols: &[&ColumnData]) {
    if order_cols.is_empty() {
        evs.sort_by(|&(da, ra), &(db, rb)| da.cmp(&db).then_with(|| ra.cmp(&rb)));
    } else {
        evs.sort_by(|&(da, ra), &(db, rb)| {
            da.cmp(&db).then_with(|| {
                for col in order_cols {
                    let ord = cmp_col_rows(col, ra, rb);
                    if ord != Ordering::Equal {
                        return ord;
                    }
                }
                ra.cmp(&rb)
            })
        });
    }
}

/// Stably sort `(vintage_day, eff_event_day, orig_row_idx)` tuples by `(vintage_day, *order_cols, orig_row_idx)`.
pub(super) fn sort_vintage_events_with_order_by(
    evs: &mut [(i32, i32, usize)],
    order_cols: &[&ColumnData],
) {
    if order_cols.is_empty() {
        evs.sort_by(|&(va, ea, ra), &(vb, eb, rb)| {
            va.cmp(&vb)
                .then_with(|| ea.cmp(&eb))
                .then_with(|| ra.cmp(&rb))
        });
    } else {
        evs.sort_by(|&(va, ea, ra), &(vb, eb, rb)| {
            va.cmp(&vb).then_with(|| {
                for col in order_cols {
                    let ord = cmp_col_rows(col, ra, rb);
                    if ord != Ordering::Equal {
                        return ord;
                    }
                }
                ea.cmp(&eb).then_with(|| ra.cmp(&rb))
            })
        });
    }
}

/// Map an event epoch day `ed` onto a strictly causal trading-calendar position `pos`
/// satisfying the exact biconditional `pos <= d_pos <=> ed <= all_cal[d_pos]` (AF-052).
///
/// - Non-trading-day events inside `[all_cal[0], all_cal.last()]` map FORWARD to the next trading day.
/// - Events strictly after `all_cal.last()` are dropped (`None`).
/// - Events strictly before `all_cal[0]` map to a negative trading-day offset
///   `-(((all_cal[0] - ed) * 5 + 6) / 7).max(1)` so pre-calendar weekend events remain causal
///   while ancient events do not falsely collapse onto `pos = 0`.
pub(super) fn map_event_date_to_cal_pos(all_cal: &[i32], ed: i32) -> Option<i64> {
    let &first = all_cal.first()?;
    let &last = all_cal.last()?;
    if ed > last {
        return None;
    }
    if ed < first {
        let delta = i64::from(first - ed);
        return Some(-((delta * 5 + 6) / 7).max(1));
    }
    Some(all_cal.partition_point(|&c| c < ed) as i64)
}

pub(super) fn resolve_sym_col(table: &DataTable, preferred: &str) -> String {
    if table.has_column(preferred) {
        return preferred.to_string();
    }
    for cand in ["ts_code", "symbol", "code"] {
        if table.has_column(cand) {
            return cand.to_string();
        }
    }
    preferred.to_string()
}

pub(super) fn dedup_preserve(items: &mut Vec<String>) {
    let mut seen = HashSet::new();
    items.retain(|x| seen.insert(x.clone()));
}

pub(super) fn dedup_keep_last_by_day(evs: &mut Vec<(i32, usize)>) {
    if evs.len() <= 1 {
        return;
    }
    let mut write = 0usize;
    for read in 0..evs.len() {
        if read + 1 < evs.len() && evs[read].0 == evs[read + 1].0 {
            continue;
        }
        evs[write] = evs[read];
        write += 1;
    }
    evs.truncate(write);
}

pub(super) fn merge_sorted_unique(a: &[i32], b: &[i32]) -> Vec<i32> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let next = if a[i] < b[j] {
            let v = a[i];
            i += 1;
            v
        } else if b[j] < a[i] {
            let v = b[j];
            j += 1;
            v
        } else {
            let v = a[i];
            i += 1;
            j += 1;
            v
        };
        if out.last().copied() != Some(next) {
            out.push(next);
        }
    }
    for &v in &a[i..] {
        if out.last().copied() != Some(v) {
            out.push(v);
        }
    }
    for &v in &b[j..] {
        if out.last().copied() != Some(v) {
            out.push(v);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Intraday Rollup Aggregators
// ---------------------------------------------------------------------------

pub(super) enum ParsedRollupAgg {
    Sum(DslAst),
    Mean(DslAst),
    Std(DslAst),
    Skew(DslAst),
    Kurt(DslAst),
    Quantile(DslAst, f64),
    First(DslAst),
    Last(DslAst),
    Min(DslAst),
    Max(DslAst),
    Count(Option<DslAst>),
    Cov(DslAst, DslAst),
    Corr(DslAst, DslAst),
}

impl ParsedRollupAgg {
    pub(super) fn is_count(&self) -> bool {
        matches!(self, Self::Count(_))
    }

    pub(super) fn referenced_cols(&self, out: &mut HashSet<String>) {
        match self {
            Self::Sum(a)
            | Self::Mean(a)
            | Self::Std(a)
            | Self::Skew(a)
            | Self::Kurt(a)
            | Self::Quantile(a, _)
            | Self::First(a)
            | Self::Last(a)
            | Self::Min(a)
            | Self::Max(a) => {
                out.extend(ast_referenced_cols(a));
            }
            Self::Count(Some(a)) => {
                out.extend(ast_referenced_cols(a));
            }
            Self::Count(None) => {}
            Self::Cov(a, b) | Self::Corr(a, b) => {
                out.extend(ast_referenced_cols(a));
                out.extend(ast_referenced_cols(b));
            }
        }
    }
}

pub(super) fn parse_rollup_agg(expr: &str) -> Result<ParsedRollupAgg, DataError> {
    let ast = parse_dsl(expr)?;
    let DslAst::Call { name, args } = ast else {
        return Err(DataError::Contract {
            detail: format!("IntradayRollupJoin agg {expr:?} must be an aggregation call"),
        });
    };
    let mut it = args.into_iter();
    match name.as_str() {
        "sum" => Ok(ParsedRollupAgg::Sum(it.next().ok_or_else(|| {
            DataError::Contract {
                detail: format!("sum() requires 1 argument in {expr:?}"),
            }
        })?)),
        "mean" => Ok(ParsedRollupAgg::Mean(it.next().ok_or_else(|| {
            DataError::Contract {
                detail: format!("mean() requires 1 argument in {expr:?}"),
            }
        })?)),
        "std" => Ok(ParsedRollupAgg::Std(it.next().ok_or_else(|| {
            DataError::Contract {
                detail: format!("std() requires 1 argument in {expr:?}"),
            }
        })?)),
        "skew" => Ok(ParsedRollupAgg::Skew(it.next().ok_or_else(|| {
            DataError::Contract {
                detail: format!("skew() requires 1 argument in {expr:?}"),
            }
        })?)),
        "kurt" => Ok(ParsedRollupAgg::Kurt(it.next().ok_or_else(|| {
            DataError::Contract {
                detail: format!("kurt() requires 1 argument in {expr:?}"),
            }
        })?)),
        "first" => Ok(ParsedRollupAgg::First(it.next().ok_or_else(|| {
            DataError::Contract {
                detail: format!("first() requires 1 argument in {expr:?}"),
            }
        })?)),
        "last" => Ok(ParsedRollupAgg::Last(it.next().ok_or_else(|| {
            DataError::Contract {
                detail: format!("last() requires 1 argument in {expr:?}"),
            }
        })?)),
        "min" => Ok(ParsedRollupAgg::Min(it.next().ok_or_else(|| {
            DataError::Contract {
                detail: format!("min() requires 1 argument in {expr:?}"),
            }
        })?)),
        "max" => Ok(ParsedRollupAgg::Max(it.next().ok_or_else(|| {
            DataError::Contract {
                detail: format!("max() requires 1 argument in {expr:?}"),
            }
        })?)),
        "count" => Ok(ParsedRollupAgg::Count(it.next())),
        "quantile" => {
            let inner = it.next().ok_or_else(|| DataError::Contract {
                detail: format!("quantile() requires 2 arguments in {expr:?}"),
            })?;
            let q_node = it.next().ok_or_else(|| DataError::Contract {
                detail: format!("quantile() requires 2 arguments in {expr:?}"),
            })?;
            let q = extract_const_num(&q_node).ok_or_else(|| DataError::Contract {
                detail: format!("quantile() second argument must be numeric literal in {expr:?}"),
            })?;
            Ok(ParsedRollupAgg::Quantile(inner, q))
        }
        "cov" => {
            let y = it.next().ok_or_else(|| DataError::Contract {
                detail: format!("cov() requires 2 arguments in {expr:?}"),
            })?;
            let x = it.next().ok_or_else(|| DataError::Contract {
                detail: format!("cov() requires 2 arguments in {expr:?}"),
            })?;
            Ok(ParsedRollupAgg::Cov(y, x))
        }
        "corr" => {
            let y = it.next().ok_or_else(|| DataError::Contract {
                detail: format!("corr() requires 2 arguments in {expr:?}"),
            })?;
            let x = it.next().ok_or_else(|| DataError::Contract {
                detail: format!("corr() requires 2 arguments in {expr:?}"),
            })?;
            Ok(ParsedRollupAgg::Corr(y, x))
        }
        other => Err(DataError::Contract {
            detail: format!("unsupported IntradayRollupJoin aggregation {other:?} in {expr:?}"),
        }),
    }
}

pub(super) fn agg_slice_unary(
    vals: &[f64],
    mask: &[u8],
    start: usize,
    end: usize,
    kind: &ParsedRollupAgg,
) -> Option<f64> {
    match kind {
        ParsedRollupAgg::Sum(_) => {
            let mut sum = 0.0;
            let mut any = false;
            for r in start..end {
                if let Some(v) = valid_f64(vals, mask, r) {
                    sum += v;
                    any = true;
                }
            }
            any.then_some(sum)
        }
        ParsedRollupAgg::Mean(_) => {
            let mut sum = 0.0;
            let mut cnt = 0usize;
            for r in start..end {
                if let Some(v) = valid_f64(vals, mask, r) {
                    sum += v;
                    cnt += 1;
                }
            }
            (cnt > 0).then(|| sum / cnt as f64)
        }
        ParsedRollupAgg::First(_) => {
            for r in start..end {
                if let Some(v) = valid_f64(vals, mask, r) {
                    return Some(v);
                }
            }
            None
        }
        ParsedRollupAgg::Last(_) => {
            for r in (start..end).rev() {
                if let Some(v) = valid_f64(vals, mask, r) {
                    return Some(v);
                }
            }
            None
        }
        ParsedRollupAgg::Min(_) => {
            let mut best: Option<f64> = None;
            for r in start..end {
                if let Some(v) = valid_f64(vals, mask, r) {
                    best = Some(best.map_or(v, |b| b.min(v)));
                }
            }
            best
        }
        ParsedRollupAgg::Max(_) => {
            let mut best: Option<f64> = None;
            for r in start..end {
                if let Some(v) = valid_f64(vals, mask, r) {
                    best = Some(best.map_or(v, |b| b.max(v)));
                }
            }
            best
        }
        ParsedRollupAgg::Std(_) => {
            let mut buf = Vec::new();
            for r in start..end {
                if let Some(v) = valid_f64(vals, mask, r) {
                    buf.push(v);
                }
            }
            if buf.len() < 2 {
                return None;
            }
            let nf = buf.len() as f64;
            let mean = buf.iter().sum::<f64>() / nf;
            let ss: f64 = buf.iter().map(|&v| (v - mean) * (v - mean)).sum();
            let s = (ss / (nf - 1.0)).sqrt();
            s.is_finite().then_some(s)
        }
        ParsedRollupAgg::Skew(_) => {
            let mut buf = Vec::new();
            for r in start..end {
                if let Some(v) = valid_f64(vals, mask, r) {
                    buf.push(v);
                }
            }
            if buf.len() < 3 {
                return None;
            }
            let nf = buf.len() as f64;
            let mean = buf.iter().sum::<f64>() / nf;
            let mut m2 = 0.0;
            let mut m3 = 0.0;
            for &v in &buf {
                let d = v - mean;
                let d2 = d * d;
                m2 += d2;
                m3 += d2 * d;
            }
            m2 /= nf;
            m3 /= nf;
            if m2 <= 0.0 {
                return None;
            }
            let sk = m3 / m2.powf(1.5);
            sk.is_finite().then_some(sk)
        }
        ParsedRollupAgg::Kurt(_) => {
            let mut buf = Vec::new();
            for r in start..end {
                if let Some(v) = valid_f64(vals, mask, r) {
                    buf.push(v);
                }
            }
            if buf.len() < 4 {
                return None;
            }
            let nf = buf.len() as f64;
            let mean = buf.iter().sum::<f64>() / nf;
            let mut m2 = 0.0;
            let mut m4 = 0.0;
            for &v in &buf {
                let d = v - mean;
                let d2 = d * d;
                m2 += d2;
                m4 += d2 * d2;
            }
            m2 /= nf;
            m4 /= nf;
            if m2 <= 0.0 {
                return None;
            }
            let ku = m4 / (m2 * m2) - 3.0;
            ku.is_finite().then_some(ku)
        }
        ParsedRollupAgg::Quantile(_, q) => {
            let mut buf = Vec::new();
            for r in start..end {
                if let Some(v) = valid_f64(vals, mask, r) {
                    buf.push(v);
                }
            }
            if buf.is_empty() {
                return None;
            }
            buf.sort_by(f64::total_cmp);
            let pos = q * (buf.len().saturating_sub(1)) as f64;
            let lo = (pos.floor() as usize).min(buf.len().saturating_sub(1));
            let hi = (pos.ceil() as usize).min(buf.len().saturating_sub(1));
            let frac = pos - lo as f64;
            let v_lo = buf.get(lo).copied()?;
            let v_hi = buf.get(hi).copied()?;
            Some(v_lo + frac * (v_hi - v_lo))
        }
        ParsedRollupAgg::Count(_) | ParsedRollupAgg::Cov(_, _) | ParsedRollupAgg::Corr(_, _) => {
            None
        }
    }
}

pub(super) fn agg_slice_pair(
    yv: &[f64],
    ym: &[u8],
    xv: &[f64],
    xm: &[u8],
    start: usize,
    end: usize,
    is_corr: bool,
) -> Option<f64> {
    let mut ys = Vec::new();
    let mut xs = Vec::new();
    for r in start..end {
        if let (Some(y), Some(x)) = (valid_f64(yv, ym, r), valid_f64(xv, xm, r)) {
            ys.push(y);
            xs.push(x);
        }
    }
    if ys.len() < 2 {
        return None;
    }
    let nf = ys.len() as f64;
    let my = ys.iter().sum::<f64>() / nf;
    let mx = xs.iter().sum::<f64>() / nf;
    let mut sxy = 0.0;
    let mut sxx = 0.0;
    let mut syy = 0.0;
    for (&y, &x) in ys.iter().zip(xs.iter()) {
        let dy = y - my;
        let dx = x - mx;
        sxy += dy * dx;
        sxx += dx * dx;
        syy += dy * dy;
    }
    let out = if is_corr {
        let denom = (sxx * syy).sqrt();
        if denom > 0.0 { sxy / denom } else { f64::NAN }
    } else {
        sxy / (nf - 1.0)
    };
    out.is_finite().then_some(out)
}

// ---------------------------------------------------------------------------
// 11. IntradayRollupJoin Execution Kernel
// ---------------------------------------------------------------------------
