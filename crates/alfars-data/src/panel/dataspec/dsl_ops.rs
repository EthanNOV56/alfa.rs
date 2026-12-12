//! Operator evaluation kernels for Stage-1 DataSpec DSL (L1).
//!
//! Implements date/calendar ops (`bar_index_since_listing`, `calendar_days_between`,
//! `trading_days_between`, `trading_days_since`), string predicates/slicing, comparisons,
//! binary/unary math, piecewise-linear `interp_curve`, and per-symbol `ts_delay`/`ffill`.

use std::collections::{HashSet, VecDeque};

use ahash::AHashMap;
use arrow::array::{Array, StringBuilder};

use crate::DataError;

use super::dsl::{
    DslValueKind, EvalVal, Evaluator, eval_date_to_vecs, extract_const_num,
    piecewise_linear_clamped,
};
use super::dsl_parse::{DslAst, LitVal};

#[inline]
pub(super) fn unpack_args<'b, const N: usize>(
    op: &str,
    args: &'b [DslAst],
) -> Result<&'b [DslAst; N], DataError> {
    args.try_into().map_err(|_| DataError::Contract {
        detail: format!("{op}() expects exactly {N} argument(s), got {}", args.len()),
    })
}

#[inline]
pub(super) fn valid_f64_at(vals: &[f64], mask: &[u8], i: usize) -> Option<f64> {
    if mask.get(i).copied().unwrap_or(0) != 0 {
        vals.get(i).copied()
    } else {
        None
    }
}

#[inline]
pub(super) fn opt_f64_at(vals: &[f64], mask: &[u8], i: usize) -> f64 {
    valid_f64_at(vals, mask, i).unwrap_or(f64::NAN)
}

impl<'a> Evaluator<'a> {
    pub(super) fn eval_bar_index_since_listing(&self) -> Result<EvalVal, DataError> {
        let key_col = self.ctx.key_col.ok_or_else(|| DataError::Contract {
            detail: "bar_index_since_listing() requires primary key and date columns".into(),
        })?;
        let date_col = self.ctx.date_col.ok_or_else(|| DataError::Contract {
            detail: "bar_index_since_listing() requires primary key and date columns".into(),
        })?;
        let n = self.n();
        if n == 0 {
            return Ok(EvalVal::ColF64(Vec::new(), None));
        }

        let key_arr = self
            .table
            .column(key_col)
            .ok_or_else(|| DataError::Contract {
                detail: format!("bar_index_since_listing missing key column {key_col:?}"),
            })?
            .to_str_array();

        let cal = self.ctx.calendar_dates;
        let offset_ctx = if let (Some(min_d), Some(list_col)) =
            (self.ctx.pruned_min_date, self.table.column("list_date"))
            && !cal.is_empty()
        {
            let (dt_days, dt_valid) = if let Some(pre) = self.ctx.preparsed_dates {
                pre.clone()
            } else {
                self.table
                    .column(date_col)
                    .ok_or_else(|| DataError::Contract {
                        detail: format!("bar_index_since_listing missing date column {date_col:?}"),
                    })?
                    .to_date32()
            };
            let (list_days, list_valid) = list_col.to_date32();
            Some((min_d, dt_days, dt_valid, list_days, list_valid))
        } else {
            None
        };

        let calc_offset = |first_row: usize| -> f64 {
            let Some((min_d, dt_days, dt_valid, list_days, list_valid)) = &offset_ctx else {
                return 0.0;
            };
            if dt_valid.get(first_row).copied().unwrap_or(0) != 0
                && list_valid.get(first_row).copied().unwrap_or(0) != 0
                && let (Some(&f_d), Some(&l_d)) = (dt_days.get(first_row), list_days.get(first_row))
                && l_d < *min_d
                && l_d < f_d
            {
                let f_pos = cal.partition_point(|&c| c < f_d);
                let l_pos = cal.partition_point(|&c| c < l_d);
                return (f_pos.saturating_sub(l_pos)) as f64;
            }
            0.0
        };

        let mut out = vec![0.0_f64; n];
        if self.ctx.sorted_by_key_date {
            let mut i = 0usize;
            while i < n {
                let k_opt = (!key_arr.is_null(i)).then(|| key_arr.value(i));
                let start = i;
                i += 1;
                while i < n {
                    let next_k = (!key_arr.is_null(i)).then(|| key_arr.value(i));
                    if next_k != k_opt {
                        break;
                    }
                    i += 1;
                }
                let off = calc_offset(start);
                if let Some(slice) = out.get_mut(start..i) {
                    for (local_idx, slot) in slice.iter_mut().enumerate() {
                        *slot = (local_idx + 1) as f64 + off;
                    }
                }
            }
        } else {
            let mut state: AHashMap<Option<&str>, (usize, f64)> = AHashMap::new();
            for (i, slot) in out.iter_mut().enumerate() {
                let k = (!key_arr.is_null(i)).then(|| key_arr.value(i));
                let entry = state.entry(k).or_insert_with(|| (0, calc_offset(i)));
                entry.0 += 1;
                *slot = entry.0 as f64 + entry.1;
            }
        }
        Ok(EvalVal::ColF64(out, None))
    }

    pub(super) fn eval_calendar_days_between(&self, args: &[DslAst]) -> Result<EvalVal, DataError> {
        let [a0, a1] = unpack_args("calendar_days_between", args)?;
        let n = self.n();
        let d1 = self.col_or_lit_as_date(a0)?;
        let d2 = self.col_or_lit_as_date(a1)?;
        let (v1, m1) = eval_date_to_vecs(d1, n);
        let (v2, m2) = eval_date_to_vecs(d2, n);
        let mut out_v = Vec::with_capacity(n);
        let mut out_m = Vec::with_capacity(n);
        let mut any_null = false;
        for (((&d1_i, &m1_i), &d2_i), &m2_i) in v1.iter().zip(&m1).zip(&v2).zip(&m2) {
            if m1_i != 0 && m2_i != 0 {
                out_v.push(f64::from(d2_i - d1_i));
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

    pub(super) fn eval_trading_days(
        &self,
        op: &str,
        args: &[DslAst],
    ) -> Result<EvalVal, DataError> {
        let n = self.n();
        let (d1, d2) = if op == "trading_days_since" {
            let [a0] = unpack_args(op, args)?;
            let dc = self.ctx.date_col.ok_or_else(|| DataError::Contract {
                detail: "trading_days_since(d1) requires primary date column".into(),
            })?;
            let d1 = self.col_or_lit_as_date(a0)?;
            let d2 = if let Some((days, valid)) = self.ctx.preparsed_dates {
                EvalVal::ColDate(days.clone(), valid.clone())
            } else {
                let (days, valid) = self
                    .table
                    .column(dc)
                    .ok_or_else(|| DataError::Contract {
                        detail: format!("trading_days_since missing date column {dc:?}"),
                    })?
                    .to_date32();
                EvalVal::ColDate(days, valid)
            };
            (d1, d2)
        } else {
            let [a0, a1] = unpack_args(op, args)?;
            (self.col_or_lit_as_date(a0)?, self.col_or_lit_as_date(a1)?)
        };
        let cal = self.ctx.calendar_dates;
        if cal.is_empty() {
            return Err(DataError::Contract {
                detail: format!("{op}() requires calendar dates (pass DataSpec(calendar=...))"),
            });
        }
        let (v1, m1) = eval_date_to_vecs(d1, n);
        let (v2, m2) = eval_date_to_vecs(d2, n);
        let is_since = op == "trading_days_since";
        let add_one = if is_since { 1.0 } else { 0.0 };
        let mut out_v = Vec::with_capacity(n);
        let mut out_m = Vec::with_capacity(n);
        let mut any_null = false;
        for (((&d1_i, &m1_i), &d2_i), &m2_i) in v1.iter().zip(&m1).zip(&v2).zip(&m2) {
            if m1_i != 0 && m2_i != 0 {
                let (p1, p2) = if is_since {
                    (
                        cal.partition_point(|&c| c < d1_i) as i64,
                        cal.partition_point(|&c| c < d2_i) as i64,
                    )
                } else {
                    (
                        cal.partition_point(|&c| c <= d1_i) as i64,
                        cal.partition_point(|&c| c <= d2_i) as i64,
                    )
                };
                out_v.push((p2 - p1) as f64 + add_one);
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

    pub(super) fn eval_str_slice(&self, args: &[DslAst]) -> Result<EvalVal, DataError> {
        let [a0, a1, a2] = unpack_args("str_slice", args)?;
        let n = self.n();
        let s_arr = self.eval(a0)?.as_str_array(n);
        let start = extract_const_num(a1).ok_or_else(|| DataError::Contract {
            detail: "str_slice start and len must be integer literals".into(),
        })? as isize;
        let length = (extract_const_num(a2).ok_or_else(|| DataError::Contract {
            detail: "str_slice start and len must be integer literals".into(),
        })? as isize)
            .max(0) as usize;
        let mut b = StringBuilder::with_capacity(n, n * length.min(16));
        for i in 0..n {
            if s_arr.is_null(i) {
                b.append_null();
                continue;
            }
            let s = s_arr.value(i);
            let char_len = s.chars().count();
            let eff_start = if start < 0 {
                (char_len as isize + start).max(0) as usize
            } else {
                (start as usize).min(char_len)
            };
            let sliced: String = s.chars().skip(eff_start).take(length).collect();
            b.append_value(sliced);
        }
        Ok(EvalVal::ColStr(b.finish()))
    }

    pub(super) fn eval_str_pred(&self, op: &str, args: &[DslAst]) -> Result<EvalVal, DataError> {
        let [first, rest @ ..] = args else {
            return Err(DataError::Contract {
                detail: format!("{op}(col, lit) expects at least 2 arguments"),
            });
        };
        if rest.is_empty() {
            return Err(DataError::Contract {
                detail: format!("{op}(col, lit) expects at least 2 arguments"),
            });
        }
        let n = self.n();
        let s_arr = self.eval(first)?.as_str_array(n);
        if op == "in_str" {
            let mut lits = Vec::with_capacity(rest.len());
            for a in rest {
                match a {
                    DslAst::Lit(LitVal::Str(s)) => lits.push(s.as_str()),
                    _ => {
                        return Err(DataError::Contract {
                            detail: "in_str(col, lit1, ...) expects string literals".into(),
                        });
                    }
                }
            }
            let lit_set: HashSet<&str> = lits.into_iter().collect();
            let out: Vec<u8> = (0..n)
                .map(|i| u8::from(!s_arr.is_null(i) && lit_set.contains(s_arr.value(i))))
                .collect();
            return Ok(EvalVal::ColBool(out));
        }

        let [pat_arg] = rest else {
            return Err(DataError::Contract {
                detail: format!("{op}() expects exactly 2 argument(s), got {}", args.len()),
            });
        };
        let pat = match pat_arg {
            DslAst::Lit(LitVal::Str(s)) => s.as_str(),
            _ => {
                return Err(DataError::Contract {
                    detail: format!("{op}(col, lit) expects a string literal"),
                });
            }
        };
        let out: Vec<u8> = match op {
            "eq_str" => (0..n)
                .map(|i| u8::from(!s_arr.is_null(i) && s_arr.value(i) == pat))
                .collect(),
            "startswith" | "starts_with" => (0..n)
                .map(|i| u8::from(!s_arr.is_null(i) && s_arr.value(i).starts_with(pat)))
                .collect(),
            "endswith" | "ends_with" => (0..n)
                .map(|i| u8::from(!s_arr.is_null(i) && s_arr.value(i).ends_with(pat)))
                .collect(),
            "contains_str" | "contains" => (0..n)
                .map(|i| u8::from(!s_arr.is_null(i) && s_arr.value(i).contains(pat)))
                .collect(),
            _ => unreachable!(),
        };
        Ok(EvalVal::ColBool(out))
    }

    pub(super) fn eval_cmp(&self, op: &str, args: &[DslAst]) -> Result<EvalVal, DataError> {
        let [a0, a1] = unpack_args(op, args)?;
        let n = self.n();
        let v1 = self.eval(a0)?;
        let v2 = self.eval(a1)?;
        if v1.kind() == DslValueKind::Date || v2.kind() == DslValueKind::Date {
            let d1 = self.node_as_date(a0, v1)?;
            let d2 = self.node_as_date(a1, v2)?;
            let (a, am) = eval_date_to_vecs(d1, n);
            let (b, bm) = eval_date_to_vecs(d2, n);
            let out: Vec<u8> = a
                .iter()
                .zip(&am)
                .zip(&b)
                .zip(&bm)
                .map(|(((&av, &am_i), &bv), &bm_i)| {
                    if am_i == 0 || bm_i == 0 {
                        0
                    } else {
                        u8::from(match op {
                            "gt" => av > bv,
                            "ge" => av >= bv,
                            "lt" => av < bv,
                            "le" => av <= bv,
                            "eq" => av == bv,
                            "ne" => av != bv,
                            _ => unreachable!(),
                        })
                    }
                })
                .collect();
            return Ok(EvalVal::ColBool(out));
        }

        if v1.kind() == DslValueKind::Str && v2.kind() == DslValueKind::Str {
            let sa = v1.as_str_array(n);
            let sb = v2.as_str_array(n);
            let out: Vec<u8> = (0..n)
                .map(|i| {
                    if sa.is_null(i) || sb.is_null(i) {
                        0
                    } else {
                        let a = sa.value(i);
                        let b = sb.value(i);
                        u8::from(match op {
                            "eq" => a == b,
                            "ne" => a != b,
                            "lt" => a < b,
                            "le" => a <= b,
                            "gt" => a > b,
                            "ge" => a >= b,
                            _ => false,
                        })
                    }
                })
                .collect();
            return Ok(EvalVal::ColBool(out));
        }

        let (a, am) = v1.as_f64_vec(n);
        let (b, bm) = v2.as_f64_vec(n);
        let out: Vec<u8> = a
            .iter()
            .zip(&am)
            .zip(&b)
            .zip(&bm)
            .map(|(((&av, &am_i), &bv), &bm_i)| {
                if am_i == 0 || bm_i == 0 {
                    0
                } else {
                    u8::from(match op {
                        "gt" => av > bv,
                        "ge" => av >= bv,
                        "lt" => av < bv,
                        "le" => av <= bv,
                        "eq" => av == bv,
                        "ne" => av != bv,
                        _ => unreachable!(),
                    })
                }
            })
            .collect();
        Ok(EvalVal::ColBool(out))
    }

    pub(super) fn eval_binary_math(&self, op: &str, args: &[DslAst]) -> Result<EvalVal, DataError> {
        let [a0, a1] = unpack_args(op, args)?;
        let n = self.n();
        let (a, am) = self.eval(a0)?.as_f64_vec(n);
        let (b, bm) = self.eval(a1)?.as_f64_vec(n);
        let mut out_v = Vec::with_capacity(n);
        let mut out_m = Vec::with_capacity(n);
        let mut any_null = false;

        match op {
            "min" | "max" => {
                let is_min = op == "min";
                for (((&av, &am_i), &bv), &bm_i) in a.iter().zip(&am).zip(&b).zip(&bm) {
                    match (am_i != 0, bm_i != 0) {
                        (true, true) => {
                            out_v.push(if is_min { av.min(bv) } else { av.max(bv) });
                            out_m.push(1);
                        }
                        (true, false) => {
                            out_v.push(av);
                            out_m.push(1);
                        }
                        (false, true) => {
                            out_v.push(bv);
                            out_m.push(1);
                        }
                        (false, false) => {
                            out_v.push(f64::NAN);
                            out_m.push(0);
                            any_null = true;
                        }
                    }
                }
            }
            "div" => {
                for (((&av, &am_i), &bv), &bm_i) in a.iter().zip(&am).zip(&b).zip(&bm) {
                    if am_i != 0 && bm_i != 0 && bv.is_finite() && bv != 0.0 {
                        out_v.push(av / bv);
                        out_m.push(1);
                    } else {
                        out_v.push(f64::NAN);
                        out_m.push(0);
                        any_null = true;
                    }
                }
            }
            _ => {
                for (((&av, &am_i), &bv), &bm_i) in a.iter().zip(&am).zip(&b).zip(&bm) {
                    if am_i == 0 || bm_i == 0 {
                        out_v.push(f64::NAN);
                        out_m.push(0);
                        any_null = true;
                        continue;
                    }
                    let r = match op {
                        "add" => av + bv,
                        "sub" => av - bv,
                        "mul" => av * bv,
                        "pow" | "power" => av.powf(bv),
                        _ => unreachable!(),
                    };
                    out_v.push(r);
                    out_m.push(1);
                }
            }
        }

        Ok(EvalVal::ColF64(
            out_v,
            if any_null { Some(out_m) } else { None },
        ))
    }

    pub(super) fn eval_unary_math(&self, op: &str, args: &[DslAst]) -> Result<EvalVal, DataError> {
        let [a0] = unpack_args(op, args)?;
        let n = self.n();
        let (a, am) = self.eval(a0)?.as_f64_vec(n);
        let mut out_v = Vec::with_capacity(n);
        let mut out_m = Vec::with_capacity(n);
        let mut any_null = false;

        for (&x, &am_i) in a.iter().zip(&am) {
            if am_i == 0 {
                out_v.push(f64::NAN);
                out_m.push(0);
                any_null = true;
                continue;
            }
            let res = match op {
                "neg" => Some(-x),
                "abs" => Some(x.abs()),
                "log" => (x > 0.0).then(|| x.ln()),
                "log10" => (x > 0.0).then(|| x.log10()),
                "exp" => (x <= 709.0).then(|| x.exp()),
                "sqrt" => (x >= 0.0).then(|| x.sqrt()),
                _ => unreachable!(),
            };
            match res {
                Some(r) => {
                    out_v.push(r);
                    out_m.push(1);
                }
                None => {
                    out_v.push(f64::NAN);
                    out_m.push(0);
                    any_null = true;
                }
            }
        }
        Ok(EvalVal::ColF64(
            out_v,
            if any_null { Some(out_m) } else { None },
        ))
    }

    pub(super) fn eval_interp_curve(&self, args: &[DslAst]) -> Result<EvalVal, DataError> {
        let [x_arg, rest_args @ ..] = args else {
            return Err(DataError::Contract {
                detail: "interp_curve requires at least one (knot, y) pair".into(),
            });
        };
        if rest_args.len() < 2 {
            return Err(DataError::Contract {
                detail: "interp_curve requires at least one (knot, y) pair".into(),
            });
        }
        let n = self.n();
        let (pairs_slice, fb_arg) = if rest_args.len() % 2 == 1 {
            match rest_args.split_last() {
                Some((last, init)) => (init, Some(last)),
                None => (rest_args, None),
            }
        } else {
            (rest_args, None)
        };
        let n_pairs = pairs_slice.len() / 2;

        let (xv, xm) = self.eval(x_arg)?.as_f64_vec(n);
        let (fbv, fbm) = if let Some(fb) = fb_arg {
            self.eval(fb)?.as_f64_vec(n)
        } else {
            (vec![f64::NAN; n], vec![0u8; n])
        };

        let mut const_knots: Option<Vec<f64>> = Some(Vec::with_capacity(n_pairs));
        for [k_arg, _] in pairs_slice.as_chunks::<2>().0 {
            if let Some(v) = extract_const_num(k_arg) {
                if let Some(ck) = const_knots.as_mut() {
                    ck.push(v);
                }
            } else {
                const_knots = None;
                break;
            }
        }

        let mut y_cols: Vec<(Vec<f64>, Vec<u8>)> = Vec::with_capacity(n_pairs);
        for [_, y_arg] in pairs_slice.as_chunks::<2>().0 {
            y_cols.push(self.eval(y_arg)?.as_f64_vec(n));
        }

        let mut out_v = fbv;
        let mut out_m = fbm;

        if let Some(ck) = const_knots {
            let mut valid_knots: Vec<(f64, usize)> = ck
                .into_iter()
                .enumerate()
                .filter(|&(_, k)| k.is_finite())
                .map(|(p, k)| (k, p))
                .collect();
            valid_knots.sort_by(|a, b| a.0.total_cmp(&b.0));

            if !valid_knots.is_empty() {
                let mut pts: Vec<(f64, f64)> = Vec::with_capacity(valid_knots.len());
                for (i, (((&x, &xm_i), ov), om)) in xv
                    .iter()
                    .zip(&xm)
                    .zip(&mut out_v)
                    .zip(&mut out_m)
                    .enumerate()
                {
                    if xm_i == 0 || !x.is_finite() {
                        continue;
                    }
                    pts.clear();
                    for &(k, p) in &valid_knots {
                        if let Some((yv, ym)) = y_cols.get(p)
                            && let Some(y) = valid_f64_at(yv, ym, i)
                            && y.is_finite()
                        {
                            pts.push((k, y));
                        }
                    }
                    if pts.is_empty() {
                        continue;
                    }
                    *ov = piecewise_linear_clamped(x, &pts);
                    *om = 1;
                }
            }
        } else {
            let mut k_cols: Vec<(Vec<f64>, Vec<u8>)> = Vec::with_capacity(n_pairs);
            for [k_arg, _] in pairs_slice.as_chunks::<2>().0 {
                k_cols.push(self.eval(k_arg)?.as_f64_vec(n));
            }
            let mut pts: Vec<(f64, f64)> = Vec::with_capacity(n_pairs);
            for (i, (((&x, &xm_i), ov), om)) in xv
                .iter()
                .zip(&xm)
                .zip(&mut out_v)
                .zip(&mut out_m)
                .enumerate()
            {
                if xm_i == 0 || !x.is_finite() {
                    continue;
                }
                pts.clear();
                for ((kv, km), (yv, ym)) in k_cols.iter().zip(&y_cols) {
                    if let (Some(k), Some(y)) = (valid_f64_at(kv, km, i), valid_f64_at(yv, ym, i))
                        && k.is_finite()
                        && y.is_finite()
                    {
                        pts.push((k, y));
                    }
                }
                if pts.is_empty() {
                    continue;
                }
                pts.sort_by(|a, b| a.0.total_cmp(&b.0));
                *ov = piecewise_linear_clamped(x, &pts);
                *om = 1;
            }
        }

        let any_null = out_m.contains(&0);
        if any_null {
            for (ov, &om) in out_v.iter_mut().zip(&out_m) {
                if om == 0 {
                    *ov = f64::NAN;
                }
            }
        }
        Ok(EvalVal::ColF64(
            out_v,
            if any_null { Some(out_m) } else { None },
        ))
    }

    pub(super) fn eval_ts_delay(&self, args: &[DslAst]) -> Result<EvalVal, DataError> {
        let (x_arg, w_arg) = match args {
            [a0] => (a0, None),
            [a0, a1] => (a0, Some(a1)),
            _ => {
                return Err(DataError::Contract {
                    detail: "ts_delay(x, w) expects 1 or 2 arguments".into(),
                });
            }
        };
        let key_col = self.ctx.key_col.ok_or_else(|| DataError::Contract {
            detail: "ts_delay in derived requires key column".into(),
        })?;
        let n = self.n();
        let (fv, fm) = self.eval(x_arg)?.as_f64_vec(n);
        let w = w_arg
            .and_then(extract_const_num)
            .map_or(1, |v| (v as isize).max(0) as usize);
        if w == 0 {
            let any_null = fm.contains(&0);
            return Ok(EvalVal::ColF64(fv, if any_null { Some(fm) } else { None }));
        }
        let key_arr = self
            .table
            .column(key_col)
            .ok_or_else(|| DataError::Contract {
                detail: format!("ts_delay missing key column {key_col:?}"),
            })?
            .to_str_array();

        let mut out_v = vec![f64::NAN; n];
        let mut out_m = vec![0u8; n];
        if self.ctx.sorted_by_key_date {
            if w < n {
                for (prev_i, ((ov, om), (&prev_v, &prev_m))) in out_v
                    .iter_mut()
                    .zip(&mut out_m)
                    .skip(w)
                    .zip(fv.iter().zip(&fm))
                    .enumerate()
                {
                    let cur_i = prev_i + w;
                    let same = !key_arr.is_null(cur_i)
                        && !key_arr.is_null(prev_i)
                        && key_arr.value(cur_i) == key_arr.value(prev_i);
                    if same && prev_m != 0 {
                        *ov = prev_v;
                        *om = 1;
                    }
                }
            }
        } else {
            let mut bufs: AHashMap<Option<&str>, VecDeque<Option<f64>>> = AHashMap::new();
            for (i, (((&v, &m), ov), om)) in fv
                .iter()
                .zip(&fm)
                .zip(&mut out_v)
                .zip(&mut out_m)
                .enumerate()
            {
                let k = (!key_arr.is_null(i)).then(|| key_arr.value(i));
                let q = bufs
                    .entry(k)
                    .or_insert_with(|| VecDeque::with_capacity(w + 1));
                if q.len() == w
                    && let Some(Some(prev)) = q.pop_front()
                {
                    *ov = prev;
                    *om = 1;
                }
                q.push_back((m != 0).then_some(v));
            }
        }
        let any_null = out_m.contains(&0);
        Ok(EvalVal::ColF64(
            out_v,
            if any_null { Some(out_m) } else { None },
        ))
    }

    pub(super) fn eval_ffill(&self, args: &[DslAst]) -> Result<EvalVal, DataError> {
        let [a0] = unpack_args("ffill", args)?;
        let key_col = self.ctx.key_col.ok_or_else(|| DataError::Contract {
            detail: "ffill in derived requires key column".into(),
        })?;
        let n = self.n();
        let (fv, fm) = self.eval(a0)?.as_f64_vec(n);
        let key_arr = self
            .table
            .column(key_col)
            .ok_or_else(|| DataError::Contract {
                detail: format!("ffill missing key column {key_col:?}"),
            })?
            .to_str_array();

        let mut out_v = vec![f64::NAN; n];
        let mut out_m = vec![0u8; n];
        let mut any_null = false;

        if self.ctx.sorted_by_key_date {
            let mut last_val: Option<f64> = None;
            let mut prev_key: Option<&str> = None;
            for (i, (((&v, &m), ov), om)) in fv
                .iter()
                .zip(&fm)
                .zip(&mut out_v)
                .zip(&mut out_m)
                .enumerate()
            {
                let cur_key = (!key_arr.is_null(i)).then(|| key_arr.value(i));
                if i == 0 || cur_key != prev_key {
                    last_val = None;
                    prev_key = cur_key;
                }
                if m != 0 && v.is_finite() {
                    last_val = Some(v);
                }
                match last_val {
                    Some(lv) => {
                        *ov = lv;
                        *om = 1;
                    }
                    None => {
                        any_null = true;
                    }
                }
            }
        } else {
            let mut last_map: AHashMap<Option<&str>, f64> = AHashMap::new();
            for (i, (((&v, &m), ov), om)) in fv
                .iter()
                .zip(&fm)
                .zip(&mut out_v)
                .zip(&mut out_m)
                .enumerate()
            {
                let k = (!key_arr.is_null(i)).then(|| key_arr.value(i));
                if m != 0 && v.is_finite() {
                    last_map.insert(k, v);
                }
                match last_map.get(&k) {
                    Some(&lv) => {
                        *ov = lv;
                        *om = 1;
                    }
                    None => {
                        any_null = true;
                    }
                }
            }
        }
        Ok(EvalVal::ColF64(
            out_v,
            if any_null { Some(out_m) } else { None },
        ))
    }
}
