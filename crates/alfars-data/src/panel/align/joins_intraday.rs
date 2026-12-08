//! Stage-1 `IntradayRollupJoin` kernel & completed-session microstructure operators
//! (`AF-084`, `AF-085`, `AF-090`).
//!
//! Pure Rust, zero `unsafe`, zero Polars, strictly causal per `(symbol, trading_day)` with
//! cross-midnight `SessionClock` support and `tol=0.0` truncation invariance.

use std::collections::{HashSet, VecDeque};

use ahash::AHashMap;
use arrow::array::Array;
use chrono::NaiveDate;

use crate::DataError;

use super::joins::{apply_join_filter, resolve_sym_col};
use crate::panel::dataspec::dsl::{
    DslEvalContext, DslValueKind, EvalVal, Evaluator, IntradayBarContext,
    eval_dsl_ast_with_intraday, extract_const_num,
};
use crate::panel::dataspec::dsl_parse::{DslAst, LitVal, ast_referenced_cols, parse_dsl};
use crate::panel::dataspec::spec::{IntradayRollupJoinSpec, SessionClock, parse_hms_strict};
use crate::panel::dataspec::table::{ColumnData, ColumnKind, DataTable, naive_date_to_epoch_days};
use crate::storage::io::{column_time_of_day_secs, load_table_raw};

#[inline]
fn valid_f64(vals: &[f64], mask: &[u8], i: usize) -> Option<f64> {
    if mask.get(i).copied().unwrap_or(0) != 0 {
        vals.get(i).copied().filter(|v| v.is_finite())
    } else {
        None
    }
}

#[inline]
fn next_trading_day(day: i32, full_cal_i32: &[i32]) -> i32 {
    if full_cal_i32.is_empty() {
        return day.saturating_add(1);
    }
    let pos = full_cal_i32.partition_point(|&c| c <= day);
    full_cal_i32
        .get(pos)
        .copied()
        .unwrap_or_else(|| day.saturating_add(1))
}

fn eval_bool_const(node: &DslAst) -> Option<bool> {
    match node {
        DslAst::Lit(LitVal::Bool(b)) => Some(*b),
        _ => extract_const_num(node).map(|v| v != 0.0),
    }
}

// ---------------------------------------------------------------------------
// AF-085 Completed-Session Microstructure Operators (Evaluator extensions)
// ---------------------------------------------------------------------------

impl<'a> Evaluator<'a> {
    fn require_intraday(&self, op: &str) -> Result<&'a IntradayBarContext<'a>, DataError> {
        self.intraday.ok_or_else(|| DataError::Contract {
            detail: format!("{op}() is only supported inside IntradayRollupJoin bar_derived/aggs"),
        })
    }

    /// `lag_g(x, k[, group_col])`: strictly causal within-`(symbol, trading_day[, group_col])` lag.
    pub(in crate::panel) fn eval_intraday_lag_g(
        &self,
        args: &[DslAst],
    ) -> Result<EvalVal, DataError> {
        let intra = self.require_intraday("lag_g")?;
        if args.len() != 2 && args.len() != 3 {
            return Err(DataError::Contract {
                detail: format!(
                    "lag_g(x, k[, group_col]) expects 2 or 3 arguments, got {}",
                    args.len()
                ),
            });
        }
        let x_arg = args.first().ok_or_else(|| DataError::Contract {
            detail: "lag_g() missing first argument".into(),
        })?;
        let k_arg = args.get(1).ok_or_else(|| DataError::Contract {
            detail: "lag_g() missing lag argument k".into(),
        })?;
        let k_f = extract_const_num(k_arg).ok_or_else(|| DataError::Contract {
            detail: "lag_g() second argument k must be a non-negative integer literal".into(),
        })?;
        if !k_f.is_finite() || k_f < 0.0 || k_f.fract() != 0.0 || k_f > f64::from(i32::MAX) {
            return Err(DataError::Contract {
                detail: format!(
                    "lag_g() lag k must be a non-negative integer in 0..={} (got {k_f})",
                    i32::MAX
                ),
            });
        }
        let k = k_f as usize;
        let n = self.n();
        let (xv, xm) = self.eval(x_arg)?.as_f64_vec(n);
        if k == 0 {
            let any_null = xm.contains(&0);
            return Ok(EvalVal::ColF64(xv, if any_null { Some(xm) } else { None }));
        }

        let mut out_v = vec![f64::NAN; n];
        let mut out_m = vec![0u8; n];
        let mut any_null = false;

        if let Some(g_arg) = args.get(2) {
            let g_arr = self.eval(g_arg)?.as_str_array(n);
            for &(start, end) in intra.session_ranges {
                let cap = k.min(end.saturating_sub(start)).saturating_add(1);
                let mut rings: AHashMap<Option<&str>, VecDeque<(f64, u8)>> = AHashMap::new();
                for row in start..end {
                    let g_key = (!g_arr.is_null(row)).then(|| g_arr.value(row));
                    let cur = (
                        xv.get(row).copied().unwrap_or(f64::NAN),
                        xm.get(row).copied().unwrap_or(0),
                    );
                    let ring = rings
                        .entry(g_key)
                        .or_insert_with(|| VecDeque::with_capacity(cap));
                    if ring.len() == k {
                        let (lv, lm) = ring.pop_front().unwrap_or((f64::NAN, 0));
                        if let (Some(vs), Some(ms)) = (out_v.get_mut(row), out_m.get_mut(row)) {
                            *vs = lv;
                            *ms = lm;
                        }
                        if lm == 0 {
                            any_null = true;
                        }
                    } else {
                        any_null = true;
                    }
                    ring.push_back(cur);
                }
            }
        } else {
            for &(start, end) in intra.session_ranges {
                for row in start..end {
                    let pos = row.saturating_sub(start);
                    if pos >= k {
                        let src = row.saturating_sub(k);
                        let lv = xv.get(src).copied().unwrap_or(f64::NAN);
                        let lm = xm.get(src).copied().unwrap_or(0);
                        if let (Some(vs), Some(ms)) = (out_v.get_mut(row), out_m.get_mut(row)) {
                            *vs = lv;
                            *ms = lm;
                        }
                        if lm == 0 {
                            any_null = true;
                        }
                    } else {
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

    /// `group_cumsum(x[, group_col])` and `group_cummax(x[, group_col])`.
    pub(in crate::panel) fn eval_intraday_group_cum(
        &self,
        args: &[DslAst],
        is_max: bool,
    ) -> Result<EvalVal, DataError> {
        let op = if is_max {
            "group_cummax"
        } else {
            "group_cumsum"
        };
        let intra = self.require_intraday(op)?;
        if args.len() != 1 && args.len() != 2 {
            return Err(DataError::Contract {
                detail: format!(
                    "{op}(x[, group_col]) expects 1 or 2 arguments, got {}",
                    args.len()
                ),
            });
        }
        let x_arg = args.first().ok_or_else(|| DataError::Contract {
            detail: format!("{op}() missing first argument"),
        })?;
        let n = self.n();
        let (xv, xm) = self.eval(x_arg)?.as_f64_vec(n);

        let mut out_v = vec![f64::NAN; n];
        let mut out_m = vec![0u8; n];
        let mut any_null = false;

        if let Some(g_arg) = args.get(1) {
            let g_arr = self.eval(g_arg)?.as_str_array(n);
            for &(start, end) in intra.session_ranges {
                let mut acc_map: AHashMap<Option<&str>, f64> = AHashMap::new();
                for row in start..end {
                    let g_key = (!g_arr.is_null(row)).then(|| g_arr.value(row));
                    if let Some(v) = valid_f64(&xv, &xm, row) {
                        let next_val = match acc_map.get(&g_key).copied() {
                            Some(prev) => {
                                if is_max {
                                    prev.max(v)
                                } else {
                                    prev + v
                                }
                            }
                            None => v,
                        };
                        acc_map.insert(g_key, next_val);
                        if let (Some(vs), Some(ms)) = (out_v.get_mut(row), out_m.get_mut(row)) {
                            *vs = next_val;
                            *ms = 1;
                        }
                    } else {
                        any_null = true;
                    }
                }
            }
        } else {
            for &(start, end) in intra.session_ranges {
                let mut acc: Option<f64> = None;
                for row in start..end {
                    if let Some(v) = valid_f64(&xv, &xm, row) {
                        let next_val = match acc {
                            Some(prev) => {
                                if is_max {
                                    prev.max(v)
                                } else {
                                    prev + v
                                }
                            }
                            None => v,
                        };
                        acc = Some(next_val);
                        if let (Some(vs), Some(ms)) = (out_v.get_mut(row), out_m.get_mut(row)) {
                            *vs = next_val;
                            *ms = 1;
                        }
                    } else {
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

    /// `group_cumfrac_mask(score, thr[, weight[, descending=1]])` and
    /// `vol_topq_mask(score, volume, top_frac[, descending=1])`.
    pub(in crate::panel) fn eval_intraday_cumfrac_mask(
        &self,
        args: &[DslAst],
        is_vol_topq: bool,
    ) -> Result<EvalVal, DataError> {
        let op = if is_vol_topq {
            "vol_topq_mask"
        } else {
            "group_cumfrac_mask"
        };
        let intra = self.require_intraday(op)?;
        let (score_arg, thr_arg, weight_arg, desc_arg) = if is_vol_topq {
            if args.len() != 3 && args.len() != 4 {
                return Err(DataError::Contract {
                    detail: format!(
                        "vol_topq_mask(score, volume, top_frac[, descending]) expects 3 or 4 arguments, got {}",
                        args.len()
                    ),
                });
            }
            (args.first(), args.get(2), args.get(1), args.get(3))
        } else {
            if !(2..=4).contains(&args.len()) {
                return Err(DataError::Contract {
                    detail: format!(
                        "group_cumfrac_mask(score, thr[, weight[, descending]]) expects 2 to 4 arguments, got {}",
                        args.len()
                    ),
                });
            }
            (args.first(), args.get(1), args.get(2), args.get(3))
        };

        let score_node = score_arg.ok_or_else(|| DataError::Contract {
            detail: format!("{op}() missing score argument"),
        })?;
        let thr_node = thr_arg.ok_or_else(|| DataError::Contract {
            detail: format!("{op}() missing threshold argument"),
        })?;
        let thr = extract_const_num(thr_node).ok_or_else(|| DataError::Contract {
            detail: format!("{op}() threshold must be a numeric literal in [0, 1]"),
        })?;
        if !thr.is_finite() || !(0.0..=1.0).contains(&thr) {
            return Err(DataError::Contract {
                detail: format!("{op}() threshold must be in [0, 1] (got {thr})"),
            });
        }
        let descending = match desc_arg {
            Some(d) => eval_bool_const(d).ok_or_else(|| DataError::Contract {
                detail: format!("{op}() descending flag must be a constant boolean/number"),
            })?,
            None => true,
        };

        let n = self.n();
        let (sv, sm) = self.eval(score_node)?.as_f64_vec(n);
        let weight_vecs = match weight_arg {
            Some(w_node) => Some(self.eval(w_node)?.as_f64_vec(n)),
            None => None,
        };

        let mut out_v = vec![0.0_f64; n];
        for &(start, end) in intra.session_ranges {
            let mut items: Vec<(usize, usize, f64, f64)> = Vec::new();
            let mut total_w = 0.0_f64;
            for row in start..end {
                let Some(score) = valid_f64(&sv, &sm, row) else {
                    continue;
                };
                let w = match &weight_vecs {
                    Some((wv, wm)) => match valid_f64(wv, wm, row) {
                        Some(v) if v > 0.0 => v,
                        _ => continue,
                    },
                    None => 1.0,
                };
                total_w += w;
                items.push((row, row.saturating_sub(start), score, w));
            }
            if items.is_empty() || total_w <= 0.0 {
                continue;
            }
            if descending {
                items.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.1.cmp(&b.1)));
            } else {
                items.sort_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.1.cmp(&b.1)));
            }
            let mut cum_prev = 0.0_f64;
            for (row, _, _, w) in items {
                if cum_prev / total_w < thr - 1e-12
                    && let Some(slot) = out_v.get_mut(row)
                {
                    *slot = 1.0;
                }
                cum_prev += w;
            }
        }
        Ok(EvalVal::ColF64(out_v, None))
    }

    /// `intraday_same_slot_agg(val, slot_col, window_days, agg[, min_samples[, exclude_current[, x_col]]])`.
    pub(in crate::panel) fn eval_intraday_same_slot_agg(
        &self,
        args: &[DslAst],
    ) -> Result<EvalVal, DataError> {
        let intra = self.require_intraday("intraday_same_slot_agg")?;
        if !(4..=7).contains(&args.len()) {
            return Err(DataError::Contract {
                detail: format!(
                    "intraday_same_slot_agg() expects 4 to 7 arguments, got {}",
                    args.len()
                ),
            });
        }
        let val_node = args.first().ok_or_else(|| DataError::Contract {
            detail: "intraday_same_slot_agg() missing val argument".into(),
        })?;
        let slot_node = args.get(1).ok_or_else(|| DataError::Contract {
            detail: "intraday_same_slot_agg() missing slot_col argument".into(),
        })?;
        let win_node = args.get(2).ok_or_else(|| DataError::Contract {
            detail: "intraday_same_slot_agg() missing window_days argument".into(),
        })?;
        let agg_node = args.get(3).ok_or_else(|| DataError::Contract {
            detail: "intraday_same_slot_agg() missing agg argument".into(),
        })?;

        let win_f = extract_const_num(win_node).ok_or_else(|| DataError::Contract {
            detail: "intraday_same_slot_agg() window_days must be a positive integer literal"
                .into(),
        })?;
        if !win_f.is_finite() || win_f < 1.0 || win_f.fract() != 0.0 {
            return Err(DataError::Contract {
                detail: format!(
                    "intraday_same_slot_agg() window_days must be >= 1 integer (got {win_f})"
                ),
            });
        }
        let window_days = win_f as usize;

        let agg_name = match agg_node {
            DslAst::Lit(LitVal::Str(s)) => s.trim().to_ascii_lowercase(),
            _ => {
                return Err(DataError::Contract {
                    detail: "intraday_same_slot_agg() agg must be a string literal ('mean', 'std', or 'cs_regresi')".into(),
                });
            }
        };
        if !matches!(agg_name.as_str(), "mean" | "std" | "cs_regresi" | "regresi") {
            return Err(DataError::Contract {
                detail: format!(
                    "unsupported intraday_same_slot_agg() agg {agg_name:?} (expected 'mean', 'std', or 'cs_regresi')"
                ),
            });
        }
        let is_regresi = matches!(agg_name.as_str(), "cs_regresi" | "regresi");

        let default_min = if agg_name == "mean" { 1 } else { 2 };
        let min_samples = match args.get(4) {
            Some(ms_node) => {
                let mf = extract_const_num(ms_node).ok_or_else(|| DataError::Contract {
                    detail: "intraday_same_slot_agg() min_samples must be a positive integer"
                        .into(),
                })?;
                if !mf.is_finite() || mf < 1.0 || mf.fract() != 0.0 {
                    return Err(DataError::Contract {
                        detail: format!(
                            "intraday_same_slot_agg() min_samples must be >= 1 integer (got {mf})"
                        ),
                    });
                }
                mf as usize
            }
            None => default_min,
        };

        let exclude_current = match args.get(5) {
            Some(ex_node) => eval_bool_const(ex_node).ok_or_else(|| DataError::Contract {
                detail:
                    "intraday_same_slot_agg() exclude_current must be a constant boolean/number"
                        .into(),
            })?,
            None => false,
        };

        let n = self.n();
        let (yv, ym) = self.eval(val_node)?.as_f64_vec(n);
        let slot_arr = self.eval(slot_node)?.as_str_array(n);
        let x_vecs = if is_regresi {
            let x_node = args.get(6).ok_or_else(|| DataError::Contract {
                detail:
                    "intraday_same_slot_agg() with agg='cs_regresi' requires 7th argument x_col"
                        .into(),
            })?;
            Some(self.eval(x_node)?.as_f64_vec(n))
        } else {
            None
        };

        // Group row indices by (symbol, slot_str); rows are already ordered ascending by trading_day.
        let mut groups: AHashMap<(&str, &str), Vec<usize>> = AHashMap::new();
        for (row, sym) in intra.symbols.iter().enumerate() {
            if !slot_arr.is_null(row) {
                groups
                    .entry((sym.as_str(), slot_arr.value(row)))
                    .or_default()
                    .push(row);
            }
        }

        let mut out_v = vec![f64::NAN; n];
        let mut out_m = vec![0u8; n];
        let mut any_null = false;

        for rows in groups.values() {
            for (pos, &cur_row) in rows.iter().enumerate() {
                let cur_day = intra.trading_days.get(cur_row).copied().unwrap_or(0);
                // Select trailing window of up to `window_days` observations causally
                let end_idx = if exclude_current {
                    // Exclude current row and any same-day rows
                    let mut e = pos;
                    while e > 0 {
                        let prev_row = rows.get(e - 1).copied().unwrap_or(0);
                        let prev_day = intra.trading_days.get(prev_row).copied().unwrap_or(0);
                        if prev_day < cur_day {
                            break;
                        }
                        e -= 1;
                    }
                    e
                } else {
                    pos + 1
                };
                let start_idx = end_idx.saturating_sub(window_days);
                let slice = rows.get(start_idx..end_idx).unwrap_or(&[]);

                let result: Option<f64> = if is_regresi {
                    if let (Some((xv, xm)), Some(y_cur)) =
                        (x_vecs.as_ref(), valid_f64(&yv, &ym, cur_row))
                        && let Some(x_cur) = valid_f64(xv, xm, cur_row)
                    {
                        let mut cnt = 0usize;
                        let mut sx = 0.0;
                        let mut sy = 0.0;
                        let mut sxx = 0.0;
                        let mut sxy = 0.0;
                        for &r in slice {
                            if let (Some(x), Some(y)) =
                                (valid_f64(xv, xm, r), valid_f64(&yv, &ym, r))
                            {
                                cnt += 1;
                                sx += x;
                                sy += y;
                                sxx += x * x;
                                sxy += x * y;
                            }
                        }
                        if cnt >= min_samples.max(2) {
                            let cf = cnt as f64;
                            let mx = sx / cf;
                            let my = sy / cf;
                            let var_x = sxx - cf * mx * mx;
                            if var_x > 1e-18 {
                                let beta = (sxy - cf * mx * my) / var_x;
                                let alpha = my - beta * mx;
                                let resid = y_cur - (alpha + beta * x_cur);
                                resid.is_finite().then_some(resid)
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else if agg_name == "mean" {
                    let mut cnt = 0usize;
                    let mut sum = 0.0;
                    for &r in slice {
                        if let Some(v) = valid_f64(&yv, &ym, r) {
                            cnt += 1;
                            sum += v;
                        }
                    }
                    if cnt >= min_samples {
                        Some(sum / cnt as f64)
                    } else {
                        None
                    }
                } else {
                    // "std" (sample ddof=1)
                    let mut vals = Vec::with_capacity(slice.len());
                    for &r in slice {
                        if let Some(v) = valid_f64(&yv, &ym, r) {
                            vals.push(v);
                        }
                    }
                    if vals.len() >= min_samples.max(2) {
                        let cf = vals.len() as f64;
                        let mean = vals.iter().sum::<f64>() / cf;
                        let ss: f64 = vals.iter().map(|&v| (v - mean) * (v - mean)).sum();
                        let s = (ss / (cf - 1.0)).sqrt();
                        s.is_finite().then_some(s)
                    } else {
                        None
                    }
                };

                if let Some(val) = result {
                    if let (Some(vs), Some(ms)) = (out_v.get_mut(cur_row), out_m.get_mut(cur_row)) {
                        *vs = val;
                        *ms = 1;
                    }
                } else {
                    any_null = true;
                }
            }
        }
        if out_m.contains(&0) {
            any_null = true;
        }
        Ok(EvalVal::ColF64(
            out_v,
            if any_null { Some(out_m) } else { None },
        ))
    }

    /// `lob_ofi(bp, bv, ap, av[, session_col])`: Cont-Kukanov-Stoikov Order Flow Imbalance
    /// with strict `0.0` reset at every trading day boundary and intraday session boundary.
    pub(in crate::panel) fn eval_intraday_lob_ofi(
        &self,
        args: &[DslAst],
    ) -> Result<EvalVal, DataError> {
        let intra = self.require_intraday("lob_ofi")?;
        if args.len() != 4 && args.len() != 5 {
            return Err(DataError::Contract {
                detail: format!(
                    "lob_ofi(bp, bv, ap, av[, session_col]) expects 4 or 5 arguments, got {}",
                    args.len()
                ),
            });
        }
        let bp_node = args.first().ok_or_else(|| DataError::Contract {
            detail: "lob_ofi() missing bp argument".into(),
        })?;
        let bv_node = args.get(1).ok_or_else(|| DataError::Contract {
            detail: "lob_ofi() missing bv argument".into(),
        })?;
        let ap_node = args.get(2).ok_or_else(|| DataError::Contract {
            detail: "lob_ofi() missing ap argument".into(),
        })?;
        let av_node = args.get(3).ok_or_else(|| DataError::Contract {
            detail: "lob_ofi() missing av argument".into(),
        })?;

        let n = self.n();
        let (bp_v, bp_m) = self.eval(bp_node)?.as_f64_vec(n);
        let (bv_v, bv_m) = self.eval(bv_node)?.as_f64_vec(n);
        let (ap_v, ap_m) = self.eval(ap_node)?.as_f64_vec(n);
        let (av_v, av_m) = self.eval(av_node)?.as_f64_vec(n);
        let sess_arr = match args.get(4) {
            Some(s_node) => Some(self.eval(s_node)?.as_str_array(n)),
            None => None,
        };

        let mut out_v = vec![f64::NAN; n];
        let mut out_m = vec![0u8; n];
        let mut any_null = false;

        for &(start, end) in intra.session_ranges {
            if start >= end {
                continue;
            }
            // First bar of every trading day strictly emits 0.0
            if let (Some(vs), Some(ms)) = (out_v.get_mut(start), out_m.get_mut(start)) {
                *vs = 0.0;
                *ms = 1;
            }
            for row in (start + 1)..end {
                let prev = row - 1;
                let clock_changed = intra.session_ids.get(row) != intra.session_ids.get(prev);
                let col_changed = sess_arr.as_ref().is_some_and(|arr| {
                    let cur_s = (!arr.is_null(row)).then(|| arr.value(row));
                    let prev_s = (!arr.is_null(prev)).then(|| arr.value(prev));
                    cur_s != prev_s
                });
                if clock_changed || col_changed {
                    if let (Some(vs), Some(ms)) = (out_v.get_mut(row), out_m.get_mut(row)) {
                        *vs = 0.0;
                        *ms = 1;
                    }
                    continue;
                }
                if let (
                    Some(bp_t),
                    Some(bv_t),
                    Some(ap_t),
                    Some(av_t),
                    Some(bp_p),
                    Some(bv_p),
                    Some(ap_p),
                    Some(av_p),
                ) = (
                    valid_f64(&bp_v, &bp_m, row),
                    valid_f64(&bv_v, &bv_m, row),
                    valid_f64(&ap_v, &ap_m, row),
                    valid_f64(&av_v, &av_m, row),
                    valid_f64(&bp_v, &bp_m, prev),
                    valid_f64(&bv_v, &bv_m, prev),
                    valid_f64(&ap_v, &ap_m, prev),
                    valid_f64(&av_v, &av_m, prev),
                ) {
                    let d_vb = if bp_t > bp_p {
                        bv_t
                    } else if bp_t == bp_p {
                        bv_t - bv_p
                    } else {
                        -bv_p
                    };
                    let d_va = if ap_t < ap_p {
                        av_t
                    } else if ap_t == ap_p {
                        av_t - av_p
                    } else {
                        -av_p
                    };
                    let ofi = d_vb - d_va;
                    if ofi.is_finite() {
                        if let (Some(vs), Some(ms)) = (out_v.get_mut(row), out_m.get_mut(row)) {
                            *vs = ofi;
                            *ms = 1;
                        }
                    } else {
                        any_null = true;
                    }
                } else {
                    any_null = true;
                }
            }
        }

        Ok(EvalVal::ColF64(
            out_v,
            if any_null { Some(out_m) } else { None },
        ))
    }
}

// ---------------------------------------------------------------------------
// Intraday Rollup Aggregators
// ---------------------------------------------------------------------------

enum ParsedRollupAgg {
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
    fn is_count(&self) -> bool {
        matches!(self, Self::Count(_))
    }

    fn referenced_cols(&self, out: &mut HashSet<String>) {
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

fn parse_rollup_agg(expr: &str) -> Result<ParsedRollupAgg, DataError> {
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

fn agg_slice_unary(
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

fn agg_slice_pair(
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

pub(super) fn exec_intraday_rollup_join(
    table: &mut DataTable,
    j: &IntradayRollupJoinSpec,
    key_col: &str,
    primary_dates: &(Vec<i32>, Vec<u8>),
    cutoff: Option<NaiveDate>,
    full_cal_i32: &[i32],
) -> Result<(), DataError> {
    let parsed_aggs: Vec<(String, String, ParsedRollupAgg)> = j
        .aggs
        .iter()
        .map(|(out_col, expr)| Ok((out_col.clone(), expr.clone(), parse_rollup_agg(expr)?)))
        .collect::<Result<Vec<_>, DataError>>()?;

    let effective_clock: Option<&SessionClock> =
        j.session_clock.as_ref().or(j.source.session_clock.as_ref());

    // Build source with effective clock so load_table_raw also honors night-session rollover
    let mut eff_source = j.source.clone();
    if eff_source.session_clock.is_none()
        && let Some(clk) = effective_clock
    {
        eff_source.session_clock = Some(clk.clone());
    }

    let src_raw = load_table_raw(
        &eff_source,
        cutoff,
        None,
        Some(eff_source.date_col.as_str()),
        None,
        None,
    )?;
    let src_filtered = apply_join_filter(src_raw, j.filter.as_deref())?;

    // Midday lookahead guard when bar_cutoff_time is set: reject referencing any column that
    // belongs only to the primary daily table (not present in bar source or prior bar_derived).
    // Skip when `src_filtered` is schema-less (`num_cols() == 0`), e.g. when an early cutoff
    // prunes all intraday Hive partitions; static `primary.*`/`primary::*` checks in `spec.rs`
    // remain unconditional.
    if j.bar_cutoff_time.is_some() && src_filtered.num_cols() > 0 {
        let primary_cols: HashSet<String> = table.column_names().into_iter().collect();
        let mut avail_bar_cols: HashSet<String> = src_filtered.column_names().into_iter().collect();
        avail_bar_cols.insert("symbol".into());
        avail_bar_cols.insert("trade_date".into());
        for (col_name, expr_str) in &j.bar_derived {
            let ast = parse_dsl(expr_str)?;
            for ref_col in ast_referenced_cols(&ast) {
                if !avail_bar_cols.contains(&ref_col) && primary_cols.contains(&ref_col) {
                    return Err(DataError::Contract {
                        detail: format!(
                            "IntradayRollupJoin with bar_cutoff_time forbids referencing same-day daily column {ref_col:?} in bar_derived[{col_name:?}] (midday lookahead)"
                        ),
                    });
                }
            }
            avail_bar_cols.insert(col_name.clone());
        }
        for (out_col, _, parsed) in &parsed_aggs {
            let mut refs = HashSet::new();
            parsed.referenced_cols(&mut refs);
            for ref_col in refs {
                if !avail_bar_cols.contains(&ref_col) && primary_cols.contains(&ref_col) {
                    return Err(DataError::Contract {
                        detail: format!(
                            "IntradayRollupJoin with bar_cutoff_time forbids referencing same-day daily column {ref_col:?} in aggs[{out_col:?}] (midday lookahead)"
                        ),
                    });
                }
            }
        }
    }

    let n_primary = table.num_rows();
    if src_filtered.is_empty() {
        for (out_col, _, parsed) in &parsed_aggs {
            let col = if parsed.is_count() {
                ColumnData::f64_non_null(vec![0.0; n_primary])
            } else {
                ColumnData::full_null(ColumnKind::F64, n_primary)
            };
            table.set_column(out_col.clone(), col)?;
        }
        return Ok(());
    }

    // Resolve bar key, time-of-day, and effective trading_day columns
    let right_sym_col = resolve_sym_col(&src_filtered, &j.right_key);
    let time_col_name: Option<String> = eff_source
        .timestamp_col
        .as_deref()
        .filter(|c| src_filtered.has_column(c))
        .map(str::to_string)
        .or_else(|| {
            ["bar_time", "timestamp", "datetime", "time"]
                .into_iter()
                .find(|&c| src_filtered.has_column(c))
                .map(str::to_string)
        });

    if j.bar_cutoff_time.is_some() && time_col_name.is_none() {
        return Err(DataError::Contract {
            detail: "IntradayRollupJoin with bar_cutoff_time requires a timestamp/time-of-day column (set source.timestamp_col or include bar_time/timestamp/datetime/time)".into(),
        });
    }

    let n_src = src_filtered.num_rows();
    let bar_secs: Vec<Option<i32>> = match time_col_name.as_deref() {
        Some(tc) => src_filtered
            .column(tc)
            .map(column_time_of_day_secs)
            .unwrap_or_else(|| vec![None; n_src]),
        None => vec![None; n_src],
    };

    // Determine effective trading_day per bar row (never double-roll pre-assigned trading_day)
    let trading_days_raw: Vec<Option<i32>> = if let Some(td_col) =
        src_filtered.column("trading_day")
    {
        let (days, valid) = td_col.to_date32();
        days.iter()
            .zip(valid.iter())
            .map(|(&d, &m)| (m != 0).then_some(d))
            .collect()
    } else {
        let date_col_opt = src_filtered.column(&eff_source.date_col).or_else(|| {
            time_col_name
                .as_deref()
                .and_then(|c| src_filtered.column(c))
        });
        let (days, valid) = match date_col_opt {
            Some(c) => c.to_date32(),
            None => {
                return Err(DataError::Contract {
                    detail: format!(
                        "IntradayRollupJoin source missing date column {:?} and 'trading_day'",
                        eff_source.date_col
                    ),
                });
            }
        };
        let roll_sec = effective_clock.and_then(|c| c.night_rollover_sec());
        days.iter()
            .zip(valid.iter())
            .zip(bar_secs.iter())
            .map(|((&d, &m), &sec_opt)| {
                if m == 0 {
                    return None;
                }
                if let (Some(r), Some(sec)) = (roll_sec, sec_opt)
                    && (sec >= r
                        || (!full_cal_i32.is_empty() && full_cal_i32.binary_search(&d).is_err()))
                {
                    return Some(next_trading_day(d, full_cal_i32));
                }
                Some(d)
            })
            .collect()
    };

    let cutoff_day = cutoff.map(naive_date_to_epoch_days);
    let bar_cutoff_sort_sec: Option<i32> = match j.bar_cutoff_time.as_deref() {
        Some(raw) => {
            let s = parse_hms_strict(raw).ok_or_else(|| DataError::Contract {
                detail: format!("invalid IntradayRollupJoin.bar_cutoff_time {raw:?}"),
            })?;
            Some(effective_clock.map_or(s, |clk| clk.intra_day_sort_sec(s)))
        }
        None => None,
    };

    let sym_arr_raw = src_filtered
        .column(&right_sym_col)
        .ok_or_else(|| DataError::Contract {
            detail: format!("IntradayRollupJoin source missing key column {right_sym_col:?}"),
        })?
        .to_str_array();

    // Physically prune rows outside trading_day <= cutoff and bar_cutoff_time, then sort
    // deterministically by (symbol, trading_day, sort_sec, orig_row).
    let mut kept_meta: Vec<(usize, String, i32, i32, i32)> = Vec::with_capacity(n_src);
    for (row, (td_opt, sec_opt)) in trading_days_raw.iter().zip(bar_secs.iter()).enumerate() {
        let Some(td) = *td_opt else {
            continue;
        };
        if sym_arr_raw.is_null(row) {
            continue;
        }
        if cutoff_day.is_some_and(|c| td > c) {
            continue;
        }
        let sec = match (*sec_opt, bar_cutoff_sort_sec) {
            (Some(s), _) => s,
            (None, Some(_)) => continue,
            (None, None) => 0,
        };
        let sort_sec = effective_clock.map_or(sec, |clk| clk.intra_day_sort_sec(sec));
        if let Some(cut_s) = bar_cutoff_sort_sec
            && sort_sec > cut_s
        {
            continue;
        }
        let sess_id = effective_clock.map_or(0, |clk| clk.session_id_for_sec(sec));
        kept_meta.push((
            row,
            sym_arr_raw.value(row).to_string(),
            td,
            sort_sec,
            sess_id,
        ));
    }

    if kept_meta.is_empty() {
        for (out_col, _, parsed) in &parsed_aggs {
            let col = if parsed.is_count() {
                ColumnData::f64_non_null(vec![0.0; n_primary])
            } else {
                ColumnData::full_null(ColumnKind::F64, n_primary)
            };
            table.set_column(out_col.clone(), col)?;
        }
        return Ok(());
    }

    kept_meta.sort_by(|a, b| {
        a.1.cmp(&b.1)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
            .then_with(|| a.0.cmp(&b.0))
    });

    let order: Vec<usize> = kept_meta.iter().map(|m| m.0).collect();
    let mut bar_table = src_filtered.take_indices(&order);
    let symbols: Vec<String> = kept_meta.iter().map(|m| m.1.clone()).collect();
    let trading_days: Vec<i32> = kept_meta.iter().map(|m| m.2).collect();
    let session_ids: Vec<i32> = kept_meta.iter().map(|m| m.4).collect();

    // Build contiguous session ranges & (symbol, trading_day) -> session index map
    let n_bars = bar_table.num_rows();
    let mut session_ranges: Vec<(usize, usize)> = Vec::new();
    let mut session_map: AHashMap<(&str, i32), usize> = AHashMap::new();
    let mut i = 0usize;
    while i < n_bars {
        let sym = symbols.get(i).map(String::as_str).unwrap_or("");
        let td = trading_days.get(i).copied().unwrap_or(0);
        let start = i;
        i += 1;
        while i < n_bars
            && symbols.get(i).map(String::as_str) == Some(sym)
            && trading_days.get(i).copied() == Some(td)
        {
            i += 1;
        }
        let s_idx = session_ranges.len();
        session_ranges.push((start, i));
        session_map.insert((sym, td), s_idx);
    }

    let dsl_ctx = DslEvalContext {
        key_col: Some(&right_sym_col),
        date_col: Some(&eff_source.date_col),
        calendar_dates: full_cal_i32,
        pruned_min_date: None,
        sorted_by_key_date: true,
        preparsed_dates: None,
    };
    let intra_ctx = IntradayBarContext {
        session_ranges: &session_ranges,
        symbols: &symbols,
        trading_days: &trading_days,
        session_ids: &session_ids,
    };

    // Evaluate bar_derived sequentially in declaration order
    for (col_name, expr_str) in &j.bar_derived {
        let ast = parse_dsl(expr_str)?;
        let res = eval_dsl_ast_with_intraday(expr_str, &ast, &bar_table, &dsl_ctx, &intra_ctx)?;
        let col = if res.kind == DslValueKind::Bool {
            res.data.cast_to(ColumnKind::F64)
        } else {
            res.data
        };
        bar_table.set_column(col_name.clone(), col)?;
    }

    // Re-borrow bar_table immutably to evaluate daily rollup aggs per session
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

    let n_sessions = session_ranges.len();
    let mut agg_outputs: Vec<(String, ColumnData)> = Vec::with_capacity(parsed_aggs.len());

    for (out_col, expr_str, parsed) in &parsed_aggs {
        let mut sess_vals: Vec<Option<f64>> = vec![None; n_sessions];
        match parsed {
            ParsedRollupAgg::Count(None) => {
                for (s_idx, &(start, end)) in session_ranges.iter().enumerate() {
                    if let Some(slot) = sess_vals.get_mut(s_idx) {
                        *slot = Some((end.saturating_sub(start)) as f64);
                    }
                }
            }
            ParsedRollupAgg::Count(Some(inner)) => {
                let res =
                    eval_dsl_ast_with_intraday(expr_str, inner, &bar_table, &dsl_ctx, &intra_ctx)?;
                let (vals, mask) = res.data.to_f64_with_valid();
                for (s_idx, &(start, end)) in session_ranges.iter().enumerate() {
                    let mut cnt = 0usize;
                    for r in start..end {
                        if valid_f64(&vals, &mask, r).is_some() {
                            cnt += 1;
                        }
                    }
                    if let Some(slot) = sess_vals.get_mut(s_idx) {
                        *slot = Some(cnt as f64);
                    }
                }
            }
            ParsedRollupAgg::Cov(y_ast, x_ast) | ParsedRollupAgg::Corr(y_ast, x_ast) => {
                let is_corr = matches!(parsed, ParsedRollupAgg::Corr(_, _));
                let y_res =
                    eval_dsl_ast_with_intraday(expr_str, y_ast, &bar_table, &dsl_ctx, &intra_ctx)?;
                let x_res =
                    eval_dsl_ast_with_intraday(expr_str, x_ast, &bar_table, &dsl_ctx, &intra_ctx)?;
                let (yv, ym) = y_res.data.to_f64_with_valid();
                let (xv, xm) = x_res.data.to_f64_with_valid();
                for (s_idx, &(start, end)) in session_ranges.iter().enumerate() {
                    if let Some(slot) = sess_vals.get_mut(s_idx) {
                        *slot = agg_slice_pair(&yv, &ym, &xv, &xm, start, end, is_corr);
                    }
                }
            }
            ParsedRollupAgg::Sum(inner)
            | ParsedRollupAgg::Mean(inner)
            | ParsedRollupAgg::Std(inner)
            | ParsedRollupAgg::Skew(inner)
            | ParsedRollupAgg::Kurt(inner)
            | ParsedRollupAgg::Quantile(inner, _)
            | ParsedRollupAgg::First(inner)
            | ParsedRollupAgg::Last(inner)
            | ParsedRollupAgg::Min(inner)
            | ParsedRollupAgg::Max(inner) => {
                let res =
                    eval_dsl_ast_with_intraday(expr_str, inner, &bar_table, &dsl_ctx, &intra_ctx)?;
                let (vals, mask) = res.data.to_f64_with_valid();
                for (s_idx, &(start, end)) in session_ranges.iter().enumerate() {
                    if let Some(slot) = sess_vals.get_mut(s_idx) {
                        *slot = agg_slice_unary(&vals, &mask, start, end, parsed);
                    }
                }
            }
        }

        // Scatter-gather rolled-up session values onto primary (left_key, primary_dates) grid
        let mut out_v = Vec::with_capacity(n_primary);
        let mut out_m = Vec::with_capacity(n_primary);
        let mut any_null = false;
        let is_count = parsed.is_count();
        for (row, (&d, &m)) in p_days.iter().zip(p_valid.iter()).enumerate() {
            let matched = if !left_sym_arr.is_null(row) && m != 0 {
                session_map
                    .get(&(left_sym_arr.value(row), d))
                    .and_then(|&s_idx| sess_vals.get(s_idx).copied().flatten())
            } else {
                None
            };
            match matched {
                Some(v) if v.is_finite() => {
                    out_v.push(v);
                    out_m.push(1u8);
                }
                _ if is_count => {
                    out_v.push(0.0);
                    out_m.push(1u8);
                }
                _ => {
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
