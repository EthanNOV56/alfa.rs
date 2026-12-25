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

use super::common::{
    ParsedRollupAgg, RollupAggKind, agg_slice_pair, agg_slice_unary, apply_join_filter,
    parse_rollup_agg, resolve_sym_col, valid_f64,
};
use crate::panel::dataspec::dsl::{
    DslEvalContext, DslValueKind, EvalVal, Evaluator, IntradayBarContext,
    eval_dsl_ast_with_intraday, extract_const_num,
};
use crate::panel::dataspec::dsl_parse::{
    DslAst, LitVal, ast_called_ops, ast_referenced_cols, parse_dsl,
};
use crate::panel::dataspec::spec::{
    IntradayRollupJoinSpec, SessionClock, SourceRef, parse_hms_strict,
};
use crate::panel::dataspec::table::{
    ColumnData, ColumnKind, DataTable, epoch_days_to_naive_date, naive_date_to_epoch_days,
};
use crate::storage::io::{column_time_of_day_secs, load_table_raw};
use crate::storage::sources::clickhouse::rollup::{
    scatter_clickhouse_rollup_onto_primary, split_date_range_by_year,
    try_load_clickhouse_rollup_with_env,
};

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
                if (thr >= 1.0 || cum_prev / total_w < thr - 1e-12)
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
                        let mut pairs = Vec::with_capacity(slice.len());
                        for &r in slice {
                            if let (Some(x), Some(y)) =
                                (valid_f64(xv, xm, r), valid_f64(&yv, &ym, r))
                            {
                                pairs.push((x, y));
                            }
                        }
                        if pairs.len() >= min_samples.max(2)
                            && let Some(&(x0, y0)) = pairs.first()
                        {
                            let cf = pairs.len() as f64;
                            let mx = x0 + pairs.iter().map(|&(x, _)| x - x0).sum::<f64>() / cf;
                            let my = y0 + pairs.iter().map(|&(_, y)| y - y0).sum::<f64>() / cf;
                            let mut var_x = 0.0_f64;
                            let mut cov_xy = 0.0_f64;
                            for &(x, y) in &pairs {
                                let dx = x - mx;
                                let dy = y - my;
                                var_x += dx * dx;
                                cov_xy += dx * dy;
                            }
                            if var_x > 1e-18 {
                                let beta = cov_xy / var_x;
                                let resid = (y_cur - my) - beta * (x_cur - mx);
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

    /// `time_between(lo, hi)` or `time_between(time_col, lo, hi)`: inclusive time-of-day
    /// slice predicate (`"HH:MM:SS"` strings or `HHMMSS` integers, `0 <= lo <= hi < 86400`).
    pub(in crate::panel) fn eval_intraday_time_between(
        &self,
        args: &[DslAst],
    ) -> Result<EvalVal, DataError> {
        let parse_bound = |node: &DslAst| -> Result<i32, DataError> {
            match node {
                DslAst::Lit(LitVal::Str(s)) => {
                    parse_hms_strict(s).ok_or_else(|| DataError::Contract {
                        detail: format!(
                            "time_between() invalid time literal {s:?} (expected HH:MM:SS)"
                        ),
                    })
                }
                _ => {
                    let v = extract_const_num(node).ok_or_else(|| DataError::Contract {
                        detail:
                            "time_between() bounds must be 'HH:MM:SS' strings or HHMMSS integers"
                                .into(),
                    })?;
                    if !v.is_finite() || v.fract() != 0.0 || !(0.0..=235_959.0).contains(&v) {
                        return Err(DataError::Contract {
                            detail: format!("time_between() invalid HHMMSS integer bound {v}"),
                        });
                    }
                    let iv = v as i64;
                    let h = (iv / 10_000) as i32;
                    let m = ((iv / 100) % 100) as i32;
                    let s = (iv % 100) as i32;
                    if (0..=23).contains(&h) && (0..=59).contains(&m) && (0..=59).contains(&s) {
                        Ok(h * 3600 + m * 60 + s)
                    } else {
                        Err(DataError::Contract {
                            detail: format!("time_between() invalid HHMMSS integer bound {iv}"),
                        })
                    }
                }
            }
        };

        let n = self.n();
        let (secs_owned, lo_node, hi_node): (Option<Vec<Option<i32>>>, &DslAst, &DslAst) =
            match args {
                [lo, hi] => {
                    let _ = self.require_intraday("time_between")?;
                    (None, lo, hi)
                }
                [DslAst::Col(col_name), lo, hi] => {
                    let col = self
                        .table
                        .column(col_name)
                        .ok_or_else(|| DataError::Contract {
                            detail: format!("time_between() unknown time column {col_name:?}"),
                        })?;
                    (Some(column_time_of_day_secs(col)), lo, hi)
                }
                _ => {
                    return Err(DataError::Contract {
                        detail: format!(
                            "time_between() expects 2 or 3 arguments ((lo, hi) or (time_col, lo, hi)), got {}",
                            args.len()
                        ),
                    });
                }
            };

        let lo_sec = parse_bound(lo_node)?;
        let hi_sec = parse_bound(hi_node)?;
        if lo_sec > hi_sec {
            return Err(DataError::Contract {
                detail: format!("time_between() requires lo <= hi (got {lo_sec} > {hi_sec})"),
            });
        }
        let secs: &[Option<i32>] = match &secs_owned {
            Some(v) => v.as_slice(),
            None => self.require_intraday("time_between")?.bar_secs,
        };
        let mut out = Vec::with_capacity(n);
        for row in 0..n {
            let ok = secs
                .get(row)
                .copied()
                .flatten()
                .is_some_and(|s| s >= lo_sec && s <= hi_sec);
            out.push(u8::from(ok));
        }
        Ok(EvalVal::ColBool(out))
    }
}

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

    // Fast path 1: Declarative ClickHouse `GROUP BY` year-chunked pushdown (clean fallback on None).
    if let SourceRef::ClickHouse(ref ch_spec) = j.source.source {
        let (p_days, p_valid) = primary_dates;
        let min_p_date = p_days
            .iter()
            .zip(p_valid.iter())
            .filter_map(|(&d, &m)| (m != 0).then_some(d))
            .min()
            .and_then(epoch_days_to_naive_date);
        let max_p_date = p_days
            .iter()
            .zip(p_valid.iter())
            .filter_map(|(&d, &m)| (m != 0).then_some(d))
            .max()
            .and_then(epoch_days_to_naive_date);
        let eff_hi = match (max_p_date, cutoff) {
            (Some(m), Some(c)) => Some(m.min(c)),
            (Some(m), None) => Some(m),
            (None, c) => c,
        };
        if let Some(rolled_tbl) =
            try_load_clickhouse_rollup_with_env(j, ch_spec, min_p_date, eff_hi, |k| {
                std::env::var(k).ok()
            })?
        {
            return scatter_clickhouse_rollup_onto_primary(
                table,
                &rolled_tbl,
                j,
                key_col,
                primary_dates,
                &parsed_aggs,
            );
        }
    }

    // Build source with effective clock so load_table_raw also honors night-session rollover
    let mut eff_source = j.source.clone();
    if eff_source.session_clock.is_none()
        && let Some(clk) = effective_clock
    {
        eff_source.session_clock = Some(clk.clone());
    }

    // Fast path 2: Local year-streaming Parquet rollup when multi-year file-backed source has
    // no cross-day `intraday_same_slot_agg` and no night-session rollover clock.
    let uses_cross_day_slot = j.bar_derived.iter().any(|(_, expr)| {
        parse_dsl(expr)
            .ok()
            .is_some_and(|ast| ast_called_ops(&ast).contains("intraday_same_slot_agg"))
    }) || parsed_aggs.iter().any(|(_, expr, _)| {
        parse_dsl(expr)
            .ok()
            .is_some_and(|ast| ast_called_ops(&ast).contains("intraday_same_slot_agg"))
    });
    if eff_source.source.is_file_backed()
        && !uses_cross_day_slot
        && effective_clock.is_none_or(|c| c.night_rollover_sec().is_none())
    {
        let (p_days, p_valid) = primary_dates;
        let min_p = p_days
            .iter()
            .zip(p_valid.iter())
            .filter_map(|(&d, &m)| (m != 0).then_some(d))
            .min()
            .and_then(epoch_days_to_naive_date);
        let max_p = p_days
            .iter()
            .zip(p_valid.iter())
            .filter_map(|(&d, &m)| (m != 0).then_some(d))
            .max()
            .and_then(epoch_days_to_naive_date);
        if let (Some(lo_dt), Some(hi_dt)) = (min_p, max_p) {
            let eff_hi = cutoff.map_or(hi_dt, |c| hi_dt.min(c));
            let year_chunks = split_date_range_by_year(lo_dt, eff_hi);
            if year_chunks.len() > 1 {
                return exec_intraday_rollup_year_streaming(
                    table,
                    j,
                    &eff_source,
                    effective_clock,
                    key_col,
                    primary_dates,
                    cutoff,
                    full_cal_i32,
                    &parsed_aggs,
                    &year_chunks,
                );
            }
        }
    }

    let src_raw = load_table_raw(
        &eff_source,
        cutoff,
        None,
        Some(eff_source.date_col.as_str()),
        None,
        None,
    )?;
    exec_intraday_rollup_on_raw(
        table,
        src_raw,
        j,
        &eff_source,
        effective_clock,
        key_col,
        primary_dates,
        cutoff,
        full_cal_i32,
        &parsed_aggs,
        None,
    )
}

type RollupChunkAcc = AHashMap<(String, i32), Vec<Option<f64>>>;

#[allow(
    clippy::too_many_arguments,
    reason = "year-streaming intraday rollup coordinator sharing primary table state"
)]
fn exec_intraday_rollup_year_streaming(
    table: &mut DataTable,
    j: &IntradayRollupJoinSpec,
    eff_source: &crate::panel::dataspec::spec::TableSource,
    effective_clock: Option<&SessionClock>,
    key_col: &str,
    primary_dates: &(Vec<i32>, Vec<u8>),
    cutoff: Option<NaiveDate>,
    full_cal_i32: &[i32],
    parsed_aggs: &[(String, String, ParsedRollupAgg)],
    year_chunks: &[(i32, NaiveDate, NaiveDate)],
) -> Result<(), DataError> {
    let mut accumulated: RollupChunkAcc = AHashMap::new();
    for &(_, yr_lo, yr_hi) in year_chunks {
        let src_raw = load_table_raw(
            eff_source,
            Some(yr_hi),
            Some(yr_lo),
            Some(eff_source.date_col.as_str()),
            None,
            None,
        )?;
        exec_intraday_rollup_on_raw(
            table,
            src_raw,
            j,
            eff_source,
            effective_clock,
            key_col,
            primary_dates,
            cutoff,
            full_cal_i32,
            parsed_aggs,
            Some(&mut accumulated),
        )?;
    }

    let n_primary = table.num_rows();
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
    for (agg_idx, (out_col, _, parsed)) in parsed_aggs.iter().enumerate() {
        let is_count = parsed.is_count();
        let mut out_v = Vec::with_capacity(n_primary);
        let mut out_m = Vec::with_capacity(n_primary);
        let mut any_null = false;
        for (row, (&d, &m)) in p_days.iter().zip(p_valid.iter()).enumerate() {
            let matched = if !left_sym_arr.is_null(row) && m != 0 {
                accumulated
                    .get(&(left_sym_arr.value(row).to_string(), d))
                    .and_then(|vals| vals.get(agg_idx).copied().flatten())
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

#[allow(
    clippy::too_many_arguments,
    reason = "shared single-pass and year-chunked intraday rollup core"
)]
fn exec_intraday_rollup_on_raw(
    table: &mut DataTable,
    src_raw: DataTable,
    j: &IntradayRollupJoinSpec,
    eff_source: &crate::panel::dataspec::spec::TableSource,
    effective_clock: Option<&SessionClock>,
    key_col: &str,
    primary_dates: &(Vec<i32>, Vec<u8>),
    cutoff: Option<NaiveDate>,
    full_cal_i32: &[i32],
    parsed_aggs: &[(String, String, ParsedRollupAgg)],
    mut chunk_acc: Option<&mut RollupChunkAcc>,
) -> Result<(), DataError> {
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
        for (out_col, _, parsed) in parsed_aggs {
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
        if chunk_acc.is_none() {
            for (out_col, _, parsed) in parsed_aggs {
                let col = if parsed.is_count() {
                    ColumnData::f64_non_null(vec![0.0; n_primary])
                } else {
                    ColumnData::full_null(ColumnKind::F64, n_primary)
                };
                table.set_column(out_col.clone(), col)?;
            }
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
    let mut kept_meta: Vec<(usize, String, i32, i32, i32, Option<i32>)> = Vec::with_capacity(n_src);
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
            *sec_opt,
        ));
    }

    if kept_meta.is_empty() {
        if chunk_acc.is_none() {
            for (out_col, _, parsed) in parsed_aggs {
                let col = if parsed.is_count() {
                    ColumnData::f64_non_null(vec![0.0; n_primary])
                } else {
                    ColumnData::full_null(ColumnKind::F64, n_primary)
                };
                table.set_column(out_col.clone(), col)?;
            }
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
    let kept_bar_secs: Vec<Option<i32>> = kept_meta.iter().map(|m| m.5).collect();

    // Build contiguous session ranges & (symbol, trading_day) -> session index map
    let n_bars = bar_table.num_rows();
    let mut session_ranges: Vec<(usize, usize)> = Vec::new();
    let mut session_keys: Vec<(String, i32)> = Vec::new();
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
        session_keys.push((sym.to_string(), td));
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
        bar_secs: &kept_bar_secs,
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
    let mut all_sess_vals: Vec<Vec<Option<f64>>> = Vec::with_capacity(parsed_aggs.len());

    for (_, expr_str, parsed) in parsed_aggs {
        let cond_mask_opt: Option<Vec<u8>> = match &parsed.cond {
            Some(c_ast) => {
                let c_res =
                    eval_dsl_ast_with_intraday(expr_str, c_ast, &bar_table, &dsl_ctx, &intra_ctx)?;
                let (cv, cm) = c_res.data.to_f64_with_valid();
                Some(
                    cv.iter()
                        .zip(cm.iter())
                        .map(|(&v, &m)| u8::from(m != 0 && v.is_finite() && v != 0.0))
                        .collect(),
                )
            }
            None => None,
        };
        let mut sess_vals: Vec<Option<f64>> = vec![None; n_sessions];
        match &parsed.kind {
            RollupAggKind::Count(None) => {
                for (s_idx, &(start, end)) in session_ranges.iter().enumerate() {
                    let cnt = match &cond_mask_opt {
                        Some(cm) => (start..end)
                            .filter(|&r| cm.get(r).copied().unwrap_or(0) != 0)
                            .count(),
                        None => end.saturating_sub(start),
                    };
                    if let Some(slot) = sess_vals.get_mut(s_idx) {
                        *slot = Some(cnt as f64);
                    }
                }
            }
            RollupAggKind::Count(Some(inner)) => {
                let res =
                    eval_dsl_ast_with_intraday(expr_str, inner, &bar_table, &dsl_ctx, &intra_ctx)?;
                let (vals, mut mask) = res.data.to_f64_with_valid();
                if let Some(ref cm) = cond_mask_opt {
                    for (m, &c) in mask.iter_mut().zip(cm.iter()) {
                        *m &= c;
                    }
                }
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
            RollupAggKind::Cov(y_ast, x_ast) | RollupAggKind::Corr(y_ast, x_ast) => {
                let is_corr = matches!(parsed.kind, RollupAggKind::Corr(_, _));
                let y_res =
                    eval_dsl_ast_with_intraday(expr_str, y_ast, &bar_table, &dsl_ctx, &intra_ctx)?;
                let x_res =
                    eval_dsl_ast_with_intraday(expr_str, x_ast, &bar_table, &dsl_ctx, &intra_ctx)?;
                let (yv, mut ym) = y_res.data.to_f64_with_valid();
                let (xv, mut xm) = x_res.data.to_f64_with_valid();
                if let Some(ref cm) = cond_mask_opt {
                    for (m, &c) in ym.iter_mut().zip(cm.iter()) {
                        *m &= c;
                    }
                    for (m, &c) in xm.iter_mut().zip(cm.iter()) {
                        *m &= c;
                    }
                }
                for (s_idx, &(start, end)) in session_ranges.iter().enumerate() {
                    if let Some(slot) = sess_vals.get_mut(s_idx) {
                        *slot = agg_slice_pair(&yv, &ym, &xv, &xm, start, end, is_corr);
                    }
                }
            }
            RollupAggKind::Sum(inner)
            | RollupAggKind::Mean(inner)
            | RollupAggKind::Std(inner)
            | RollupAggKind::Skew(inner)
            | RollupAggKind::Kurt(inner)
            | RollupAggKind::Quantile(inner, _)
            | RollupAggKind::First(inner)
            | RollupAggKind::Last(inner)
            | RollupAggKind::Min(inner)
            | RollupAggKind::Max(inner) => {
                let res =
                    eval_dsl_ast_with_intraday(expr_str, inner, &bar_table, &dsl_ctx, &intra_ctx)?;
                let (vals, mut mask) = res.data.to_f64_with_valid();
                if let Some(ref cm) = cond_mask_opt {
                    for (m, &c) in mask.iter_mut().zip(cm.iter()) {
                        *m &= c;
                    }
                }
                for (s_idx, &(start, end)) in session_ranges.iter().enumerate() {
                    if let Some(slot) = sess_vals.get_mut(s_idx) {
                        *slot = agg_slice_unary(&vals, &mask, start, end, &parsed.kind);
                    }
                }
            }
        }
        all_sess_vals.push(sess_vals);
    }

    if let Some(ref mut acc) = chunk_acc {
        for (s_idx, key) in session_keys.into_iter().enumerate() {
            let row_vals: Vec<Option<f64>> = all_sess_vals
                .iter()
                .map(|v| v.get(s_idx).copied().flatten())
                .collect();
            acc.insert(key, row_vals);
        }
        return Ok(());
    }

    let mut agg_outputs: Vec<(String, ColumnData)> = Vec::with_capacity(parsed_aggs.len());
    for ((out_col, _, parsed), sess_vals) in parsed_aggs.iter().zip(all_sess_vals.iter()) {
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
