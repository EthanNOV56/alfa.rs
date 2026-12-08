//! Stage-1 derivative join kernels: causal `FuturesRollJoin` (`AF-086`) and
//! single-date `OptionSurfaceJoin` (`AF-087`).
//!
//! Pure Rust, zero `unsafe`, zero Polars, deterministic tie-breaking, and
//! `tol=0.0` truncation invariance.

use std::collections::BTreeMap;

use ahash::AHashMap;
use alfars_finmath::{BsOptionIvParams, bs_implied_vol_option_scalar, bs_option_delta_scalar};
use arrow::array::{Array, StringBuilder};
use chrono::{Datelike, NaiveDate};

use crate::DataError;

use super::joins::{apply_join_filter, resolve_sym_col};
use crate::panel::dataspec::spec::{FuturesRollJoinSpec, OptionSurfaceJoinSpec};
use crate::panel::dataspec::table::{
    ColumnData, ColumnKind, DataTable, epoch_days_to_naive_date, naive_date_to_epoch_days,
};
use crate::storage::io::load_table_raw;

#[inline]
fn valid_f64(vals: &[f64], mask: &[u8], i: usize) -> Option<f64> {
    if mask.get(i).copied().unwrap_or(0) != 0 {
        vals.get(i).copied().filter(|v| v.is_finite())
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// 12. FuturesRollJoin (AF-086, AF-131)
// ---------------------------------------------------------------------------

/// Deterministically infer futures contract expiry date from contract code relative to
/// `trade_date` (100% pure function, never reads wall-clock time; default delivery day = 15th).
///
/// Supported formats (optional `.EXCH` suffix stripped):
/// - 4-digit `YYMM`: e.g. `cu2405`, `IF2306`, `RB2410.SHF` (century resolved from `trade_date`)
/// - 3-digit CZCE `YMM`: e.g. `TA405`, `MA309`, `SR001.ZCE` (decade resolved from `trade_date`)
/// - 6-digit `YYYYMM`: e.g. `IF202405`
pub fn parse_contract_expiry_date(contract: &str, trade_date: NaiveDate) -> Option<NaiveDate> {
    let stem = contract.trim().split('.').next().unwrap_or("").trim();
    let bytes = stem.as_bytes();
    let mut digit_start = bytes.len();
    while digit_start > 0 && bytes.get(digit_start - 1).is_some_and(u8::is_ascii_digit) {
        digit_start -= 1;
    }
    let (prefix, digits) = stem.split_at_checked(digit_start)?;
    if prefix.is_empty() || !prefix.bytes().any(|b| b.is_ascii_alphabetic()) {
        return None;
    }

    let trade_ym = trade_date.year() * 12 + trade_date.month() as i32;
    let pick_closest_year = |candidates: [i32; 3], mm: u32| -> Option<i32> {
        let mut best: Option<(i32, i32, bool)> = None;
        for y in candidates {
            let ym = y * 12 + mm as i32;
            let dist = (ym - trade_ym).abs();
            let is_future_or_cur = ym >= trade_ym;
            let better = match best {
                None => true,
                Some((_, b_dist, b_fut)) => {
                    dist < b_dist || (dist == b_dist && is_future_or_cur && !b_fut)
                }
            };
            if better {
                best = Some((y, dist, is_future_or_cur));
            }
        }
        best.map(|(y, _, _)| y)
    };

    match digits.len() {
        4 => {
            let (yy_s, mm_s) = digits.split_at_checked(2)?;
            let yy: i32 = yy_s.parse().ok()?;
            let mm: u32 = mm_s.parse().ok()?;
            if !(1..=12).contains(&mm) {
                return None;
            }
            let century = (trade_date.year() / 100) * 100;
            let year =
                pick_closest_year([century - 100 + yy, century + yy, century + 100 + yy], mm)?;
            NaiveDate::from_ymd_opt(year, mm, 15)
        }
        3 => {
            let (yd_s, mm_s) = digits.split_at_checked(1)?;
            let yd: i32 = yd_s.parse().ok()?;
            let mm: u32 = mm_s.parse().ok()?;
            if !(1..=12).contains(&mm) {
                return None;
            }
            let decade = (trade_date.year() / 10) * 10;
            let year = pick_closest_year([decade - 10 + yd, decade + yd, decade + 10 + yd], mm)?;
            NaiveDate::from_ymd_opt(year, mm, 15)
        }
        6 => {
            let (yyyy_s, mm_s) = digits.split_at_checked(4)?;
            let yyyy: i32 = yyyy_s.parse().ok()?;
            let mm: u32 = mm_s.parse().ok()?;
            if !(1900..=2100).contains(&yyyy) || !(1..=12).contains(&mm) {
                return None;
            }
            NaiveDate::from_ymd_opt(yyyy, mm, 15)
        }
        _ => None,
    }
}

const ROLL_ADJ_OHLC_FIELDS: [&str; 4] = ["open", "high", "low", "close"];

#[derive(Clone)]
struct ContractObs {
    contract: String,
    expiry: i32,
    rank_val: Option<f64>,
    close: Option<f64>,
    settle: Option<f64>,
    orig_row: usize,
}

struct DayRollState {
    dominant_contract: Option<String>,
    sub_dominant_contract: Option<String>,
    is_roll_day: Option<f64>,
    roll_adj_ret: Option<f64>,
    roll_factor: Option<f64>,
    dominant_row: Option<usize>,
    sub_dominant_row: Option<usize>,
    near_row: Option<usize>,
    next_row: Option<usize>,
    far_row: Option<usize>,
    dominant_dte: Option<f64>,
    sub_dominant_dte: Option<f64>,
    near_dte: Option<f64>,
    next_dte: Option<f64>,
    far_dte: Option<f64>,
}

pub(super) fn exec_futures_roll_join(
    table: &mut DataTable,
    j: &FuturesRollJoinSpec,
    key_col: &str,
    primary_dates: &(Vec<i32>, Vec<u8>),
    cutoff: Option<NaiveDate>,
) -> Result<(), DataError> {
    let src_raw = load_table_raw(
        &j.source,
        cutoff,
        None,
        Some(j.source.date_col.as_str()),
        None,
        None,
    )?;
    let src = apply_join_filter(src_raw, j.filter.as_deref())?;
    let n_primary = table.num_rows();
    let has_sub_dominant = j.slots.iter().any(|s| s == "sub_dominant");
    let roll_adj_fields: Vec<&str> = ROLL_ADJ_OHLC_FIELDS
        .iter()
        .copied()
        .filter(|f| j.fields.iter().any(|jf| jf == f))
        .collect();

    if src.is_empty() {
        table.set_column(
            "dominant_contract",
            ColumnData::full_null(ColumnKind::Str, n_primary),
        )?;
        if has_sub_dominant {
            table.set_column(
                "sub_dominant_contract",
                ColumnData::full_null(ColumnKind::Str, n_primary),
            )?;
        }
        table.set_column(
            "is_roll_day",
            ColumnData::full_null(ColumnKind::F64, n_primary),
        )?;
        table.set_column(
            "roll_factor",
            ColumnData::full_null(ColumnKind::F64, n_primary),
        )?;
        if j.compute_roll_adjusted_ret {
            table.set_column(
                "roll_adj_ret",
                ColumnData::full_null(ColumnKind::F64, n_primary),
            )?;
        }
        for f in &roll_adj_fields {
            table.set_column(
                format!("roll_adj_{f}"),
                ColumnData::full_null(ColumnKind::F64, n_primary),
            )?;
        }
        for slot in &j.slots {
            table.set_column(
                format!("{slot}_dte"),
                ColumnData::full_null(ColumnKind::F64, n_primary),
            )?;
            for field in &j.fields {
                table.set_column(
                    format!("{slot}_{field}"),
                    ColumnData::full_null(ColumnKind::F64, n_primary),
                )?;
            }
        }
        return Ok(());
    }

    let prod_arr = src
        .column(&j.product_col)
        .ok_or_else(|| DataError::Contract {
            detail: format!(
                "FuturesRollJoin source missing product_col {:?}",
                j.product_col
            ),
        })?
        .to_str_array();
    let contract_arr = src
        .column(&j.contract_col)
        .ok_or_else(|| DataError::Contract {
            detail: format!(
                "FuturesRollJoin source missing contract_col {:?}",
                j.contract_col
            ),
        })?
        .to_str_array();
    let (dt_vals, dt_valid) = src
        .column(&j.source.date_col)
        .ok_or_else(|| DataError::Contract {
            detail: format!(
                "FuturesRollJoin source missing date_col {:?}",
                j.source.date_col
            ),
        })?
        .to_date32();
    let explicit_expiry: Option<(Vec<i32>, Vec<u8>)> = match &j.expiry_col {
        Some(exp_col) => Some(
            src.column(exp_col)
                .ok_or_else(|| DataError::Contract {
                    detail: format!("FuturesRollJoin source missing expiry_col {exp_col:?}"),
                })?
                .to_date32(),
        ),
        None => None,
    };
    let (rank_vals, rank_valid) = src
        .column(&j.rank_by)
        .ok_or_else(|| DataError::Contract {
            detail: format!("FuturesRollJoin source missing rank_by {:?}", j.rank_by),
        })?
        .to_f64_with_valid();

    let close_opt = src.column("close").map(ColumnData::to_f64_with_valid);
    let settle_opt = src.column("settle").map(ColumnData::to_f64_with_valid);

    // Group contract observations by product -> sorted date -> contract map (dedup last row)
    let mut by_prod: AHashMap<String, BTreeMap<i32, BTreeMap<String, ContractObs>>> =
        AHashMap::new();
    for row in 0..src.num_rows() {
        if prod_arr.is_null(row) || contract_arr.is_null(row) {
            continue;
        }
        if dt_valid.get(row).copied().unwrap_or(0) == 0 {
            continue;
        }
        let d = dt_vals.get(row).copied().unwrap_or(0);
        let contract = contract_arr.value(row).to_string();
        let exp = match &explicit_expiry {
            Some((exp_vals, exp_valid)) => {
                if exp_valid.get(row).copied().unwrap_or(0) == 0 {
                    continue;
                }
                exp_vals.get(row).copied().unwrap_or(0)
            }
            None => {
                let Some(td) = epoch_days_to_naive_date(d) else {
                    continue;
                };
                let Some(exp_dt) = parse_contract_expiry_date(&contract, td) else {
                    continue;
                };
                naive_date_to_epoch_days(exp_dt)
            }
        };
        let prod = prod_arr.value(row).to_string();
        let rank_val = valid_f64(&rank_vals, &rank_valid, row);
        let close = close_opt.as_ref().and_then(|(v, m)| valid_f64(v, m, row));
        let settle = settle_opt.as_ref().and_then(|(v, m)| valid_f64(v, m, row));
        by_prod
            .entry(prod)
            .or_default()
            .entry(d)
            .or_default()
            .insert(
                contract.clone(),
                ContractObs {
                    contract,
                    expiry: exp,
                    rank_val,
                    close,
                    settle,
                    orig_row: row,
                },
            );
    }

    // Execute strictly causal roll state machine per product
    let mut state_lookup: AHashMap<(String, i32), DayRollState> = AHashMap::new();
    for (prod, date_map) in &by_prod {
        let dates: Vec<i32> = date_map.keys().copied().collect();
        let mut current_dom: Option<(String, i32)> = None;
        let mut pending_cand: Option<String> = None;
        let mut streak: usize = 0;
        let mut roll_factor: f64 = 1.0;
        let mut has_active_dom = false;

        for (idx, &t_i) in dates.iter().enumerate() {
            let Some(today_map) = date_map.get(&t_i) else {
                continue;
            };
            let mut active: Vec<&ContractObs> =
                today_map.values().filter(|o| o.expiry >= t_i).collect();
            active.sort_by(|a, b| {
                a.expiry
                    .cmp(&b.expiry)
                    .then_with(|| a.contract.cmp(&b.contract))
            });

            let near_obs = active.first().copied();
            let next_obs = active.get(1).copied();
            let far_obs = active.last().copied();

            let active_by_code: AHashMap<&str, &ContractObs> =
                active.iter().map(|&o| (o.contract.as_str(), o)).collect();

            let prev_dom_name: Option<String> = current_dom.as_ref().map(|(c, _)| c.clone());
            let cur_dom_active = current_dom
                .as_ref()
                .and_then(|(c, _)| active_by_code.get(c.as_str()).copied());

            if idx < j.decision_lag_td {
                // Before sufficient lagged days exist, initialize from front unexpired contract
                // (static expiry schedule metadata only — zero day-t OI/volume peek).
                if cur_dom_active.is_none() {
                    current_dom = near_obs.map(|o| (o.contract.clone(), o.expiry));
                }
            } else {
                let lag_idx = idx.saturating_sub(j.decision_lag_td);
                let lag_day_map = dates.get(lag_idx).and_then(|d| date_map.get(d));
                let cur_exp_floor = if j.monotonic_forward {
                    current_dom
                        .as_ref()
                        .and_then(|(_, e)| (*e >= t_i).then_some(*e))
                } else {
                    None
                };

                let mut best_cand: Option<(String, i32, f64)> = None;
                if let Some(lmap) = lag_day_map {
                    for obs_lag in lmap.values() {
                        let Some(obs_today) = active_by_code.get(obs_lag.contract.as_str()) else {
                            continue;
                        };
                        let Some(rv) = obs_lag.rank_val else {
                            continue;
                        };
                        if let Some(min_exp) = cur_exp_floor
                            && obs_today.expiry < min_exp
                        {
                            continue;
                        }
                        let better = match &best_cand {
                            None => true,
                            Some((bc, be, br)) => {
                                rv > *br
                                    || (rv == *br
                                        && (obs_today.expiry < *be
                                            || (obs_today.expiry == *be
                                                && obs_today.contract < *bc)))
                            }
                        };
                        if better {
                            best_cand = Some((obs_today.contract.clone(), obs_today.expiry, rv));
                        }
                    }
                }

                if cur_dom_active.is_none() {
                    current_dom = best_cand.map(|(c, e, _)| (c, e)).or_else(|| {
                        active
                            .iter()
                            .copied()
                            .find(|o| cur_exp_floor.is_none_or(|min_exp| o.expiry >= min_exp))
                            .or(near_obs)
                            .map(|o| (o.contract.clone(), o.expiry))
                    });
                    pending_cand = None;
                    streak = 0;
                } else if let Some((cand_code, cand_exp, _)) = best_cand {
                    let cur_code = current_dom.as_ref().map(|(c, _)| c.as_str()).unwrap_or("");
                    if cand_code == cur_code {
                        pending_cand = None;
                        streak = 0;
                    } else {
                        if pending_cand.as_deref() == Some(cand_code.as_str()) {
                            streak += 1;
                        } else {
                            pending_cand = Some(cand_code.clone());
                            streak = 1;
                        }
                        if streak >= j.confirm_days {
                            current_dom = Some((cand_code, cand_exp));
                            pending_cand = None;
                            streak = 0;
                        }
                    }
                } else {
                    pending_cand = None;
                    streak = 0;
                }
            }

            let dom_obs = current_dom
                .as_ref()
                .and_then(|(c, _)| active_by_code.get(c.as_str()).copied());
            let new_dom_name = dom_obs.map(|o| o.contract.clone());
            let switched = idx > 0
                && new_dom_name.is_some()
                && prev_dom_name.is_some()
                && new_dom_name != prev_dom_name;
            let is_roll_day = new_dom_name
                .as_ref()
                .map(|_| if switched { 1.0 } else { 0.0 });

            // Causal sub-dominant selection (AF-131): strictly lagged t - decision_lag_td rank_by,
            // unexpired & != dominant; if monotonic_forward == true, require expiry > dominant.expiry.
            let sub_dom_obs: Option<&ContractObs> = if idx >= j.decision_lag_td
                && let Some(dom) = dom_obs
            {
                let lag_idx = idx - j.decision_lag_td;
                let mut best_sub: Option<(&ContractObs, f64)> = None;
                if let Some(lmap) = dates.get(lag_idx).and_then(|d| date_map.get(d)) {
                    for obs_lag in lmap.values() {
                        let Some(&obs_today) = active_by_code.get(obs_lag.contract.as_str()) else {
                            continue;
                        };
                        if obs_today.contract == dom.contract {
                            continue;
                        }
                        if j.monotonic_forward && obs_today.expiry <= dom.expiry {
                            continue;
                        }
                        let Some(rv) = obs_lag.rank_val else {
                            continue;
                        };
                        let better = match best_sub {
                            None => true,
                            Some((bo, br)) => {
                                rv > br
                                    || (rv == br
                                        && (obs_today.expiry < bo.expiry
                                            || (obs_today.expiry == bo.expiry
                                                && obs_today.contract < bo.contract)))
                            }
                        };
                        if better {
                            best_sub = Some((obs_today, rv));
                        }
                    }
                }
                best_sub.map(|(o, _)| o)
            } else {
                None
            };

            // Strictly causal forward-adjusted roll_factor (AF-131):
            // starts at 1.0 on first active day; on roll day t multiplies by
            // prev_close_old(t-1) / prev_close_new(t-1) so audit_truncation(tol=0.0) holds.
            let day_roll_factor: Option<f64> = if let Some(d_obs) = dom_obs {
                if !has_active_dom {
                    roll_factor = 1.0;
                    has_active_dom = true;
                } else if switched
                    && let Some(ref prev_name) = prev_dom_name
                    && let Some(t_prev) = dates.get(idx - 1)
                    && let Some(prev_map) = date_map.get(t_prev)
                {
                    let prev_old = prev_map
                        .get(prev_name.as_str())
                        .and_then(|o| o.close.or(o.settle));
                    let prev_new = prev_map
                        .get(d_obs.contract.as_str())
                        .and_then(|o| o.close.or(o.settle));
                    if let (Some(po), Some(pn)) = (prev_old, prev_new)
                        && po > 0.0
                        && pn > 0.0
                    {
                        let ratio = po / pn;
                        if ratio.is_finite() && ratio > 0.0 {
                            roll_factor *= ratio;
                        }
                    }
                }
                Some(roll_factor)
            } else {
                None
            };

            let roll_adj_ret = if j.compute_roll_adjusted_ret
                && idx > 0
                && let Some(d_obs) = dom_obs
                && let Some(t_prev) = dates.get(idx - 1)
                && let Some(prev_obs) = date_map
                    .get(t_prev)
                    .and_then(|m| m.get(d_obs.contract.as_str()))
            {
                let cur_px = d_obs.close.or(d_obs.settle);
                let prev_px = prev_obs.close.or(prev_obs.settle);
                match (cur_px, prev_px) {
                    (Some(c), Some(p)) if p > 0.0 => {
                        let r = c / p - 1.0;
                        r.is_finite().then_some(r)
                    }
                    _ => None,
                }
            } else {
                None
            };

            let dte_of = |obs: Option<&ContractObs>| -> Option<f64> {
                obs.map(|o| (o.expiry - t_i).max(0) as f64)
            };

            state_lookup.insert(
                (prod.clone(), t_i),
                DayRollState {
                    dominant_contract: new_dom_name,
                    sub_dominant_contract: sub_dom_obs.map(|o| o.contract.clone()),
                    is_roll_day,
                    roll_adj_ret,
                    roll_factor: day_roll_factor,
                    dominant_row: dom_obs.map(|o| o.orig_row),
                    sub_dominant_row: sub_dom_obs.map(|o| o.orig_row),
                    near_row: near_obs.map(|o| o.orig_row),
                    next_row: next_obs.map(|o| o.orig_row),
                    far_row: far_obs.map(|o| o.orig_row),
                    dominant_dte: dte_of(dom_obs),
                    sub_dominant_dte: dte_of(sub_dom_obs),
                    near_dte: dte_of(near_obs),
                    next_dte: dte_of(next_obs),
                    far_dte: dte_of(far_obs),
                },
            );
        }
    }

    // Align onto primary (left_product_key, primary_dates) grid
    let left_key = if table.has_column(&j.product_col) {
        j.product_col.as_str()
    } else {
        key_col
    };
    let left_sym_arr = table
        .column(left_key)
        .ok_or_else(|| DataError::Contract {
            detail: format!("FuturesRollJoin missing primary key column {left_key:?}"),
        })?
        .to_str_array();
    let (p_days, p_valid) = primary_dates;

    let mut dom_contract_b = StringBuilder::with_capacity(n_primary, n_primary * 12);
    let mut sub_dom_contract_b = if has_sub_dominant {
        Some(StringBuilder::with_capacity(n_primary, n_primary * 12))
    } else {
        None
    };
    let mut is_roll_v = Vec::with_capacity(n_primary);
    let mut is_roll_m = Vec::with_capacity(n_primary);
    let mut is_roll_any_null = false;
    let mut rf_v = Vec::with_capacity(n_primary);
    let mut rf_m = Vec::with_capacity(n_primary);
    let mut rf_any_null = false;
    let mut ret_v = Vec::with_capacity(n_primary);
    let mut ret_m = Vec::with_capacity(n_primary);
    let mut ret_any_null = false;
    let mut dom_rows_all: Vec<Option<usize>> = Vec::with_capacity(n_primary);

    let mut slot_indices: AHashMap<&str, Vec<Option<usize>>> = AHashMap::new();
    let mut slot_dtes: AHashMap<&str, (Vec<f64>, Vec<u8>, bool)> = AHashMap::new();
    for slot in &j.slots {
        slot_indices.insert(slot.as_str(), Vec::with_capacity(n_primary));
        slot_dtes.insert(
            slot.as_str(),
            (
                Vec::with_capacity(n_primary),
                Vec::with_capacity(n_primary),
                false,
            ),
        );
    }

    for (row, (&d, &m)) in p_days.iter().zip(p_valid.iter()).enumerate() {
        let state_opt = if !left_sym_arr.is_null(row) && m != 0 {
            state_lookup.get(&(left_sym_arr.value(row).to_string(), d))
        } else {
            None
        };
        match state_opt {
            Some(st) => {
                match &st.dominant_contract {
                    Some(c) => dom_contract_b.append_value(c),
                    None => dom_contract_b.append_null(),
                }
                if let Some(ref mut sb) = sub_dom_contract_b {
                    match &st.sub_dominant_contract {
                        Some(c) => sb.append_value(c),
                        None => sb.append_null(),
                    }
                }
                dom_rows_all.push(st.dominant_row);
                match st.is_roll_day {
                    Some(v) => {
                        is_roll_v.push(v);
                        is_roll_m.push(1u8);
                    }
                    None => {
                        is_roll_v.push(f64::NAN);
                        is_roll_m.push(0u8);
                        is_roll_any_null = true;
                    }
                }
                match st.roll_factor {
                    Some(v) => {
                        rf_v.push(v);
                        rf_m.push(1u8);
                    }
                    None => {
                        rf_v.push(f64::NAN);
                        rf_m.push(0u8);
                        rf_any_null = true;
                    }
                }
                if j.compute_roll_adjusted_ret {
                    match st.roll_adj_ret {
                        Some(v) => {
                            ret_v.push(v);
                            ret_m.push(1u8);
                        }
                        None => {
                            ret_v.push(f64::NAN);
                            ret_m.push(0u8);
                            ret_any_null = true;
                        }
                    }
                }
                for slot in &j.slots {
                    let (row_idx, dte_opt) = match slot.as_str() {
                        "dominant" => (st.dominant_row, st.dominant_dte),
                        "sub_dominant" => (st.sub_dominant_row, st.sub_dominant_dte),
                        "near" => (st.near_row, st.near_dte),
                        "next" => (st.next_row, st.next_dte),
                        "far" => (st.far_row, st.far_dte),
                        _ => (None, None),
                    };
                    if let Some(vec) = slot_indices.get_mut(slot.as_str()) {
                        vec.push(row_idx);
                    }
                    if let Some((dv, dm, any_null)) = slot_dtes.get_mut(slot.as_str()) {
                        match dte_opt {
                            Some(v) => {
                                dv.push(v);
                                dm.push(1u8);
                            }
                            None => {
                                dv.push(f64::NAN);
                                dm.push(0u8);
                                *any_null = true;
                            }
                        }
                    }
                }
            }
            None => {
                dom_contract_b.append_null();
                if let Some(ref mut sb) = sub_dom_contract_b {
                    sb.append_null();
                }
                dom_rows_all.push(None);
                is_roll_v.push(f64::NAN);
                is_roll_m.push(0u8);
                is_roll_any_null = true;
                rf_v.push(f64::NAN);
                rf_m.push(0u8);
                rf_any_null = true;
                if j.compute_roll_adjusted_ret {
                    ret_v.push(f64::NAN);
                    ret_m.push(0u8);
                    ret_any_null = true;
                }
                for slot in &j.slots {
                    if let Some(vec) = slot_indices.get_mut(slot.as_str()) {
                        vec.push(None);
                    }
                    if let Some((dv, dm, any_null)) = slot_dtes.get_mut(slot.as_str()) {
                        dv.push(f64::NAN);
                        dm.push(0u8);
                        *any_null = true;
                    }
                }
            }
        }
    }

    table.set_column(
        "dominant_contract",
        ColumnData::Str(dom_contract_b.finish()),
    )?;
    if let Some(mut sb) = sub_dom_contract_b {
        table.set_column("sub_dominant_contract", ColumnData::Str(sb.finish()))?;
    }
    table.set_column(
        "is_roll_day",
        ColumnData::F64 {
            values: is_roll_v,
            valid: if is_roll_any_null {
                Some(is_roll_m)
            } else {
                None
            },
        },
    )?;
    table.set_column(
        "roll_factor",
        ColumnData::F64 {
            values: rf_v.clone(),
            valid: if rf_any_null {
                Some(rf_m.clone())
            } else {
                None
            },
        },
    )?;
    if j.compute_roll_adjusted_ret {
        table.set_column(
            "roll_adj_ret",
            ColumnData::F64 {
                values: ret_v,
                valid: if ret_any_null { Some(ret_m) } else { None },
            },
        )?;
    }
    for f in &roll_adj_fields {
        let out_col = format!("roll_adj_{f}");
        match src.column(f).map(ColumnData::to_f64_with_valid) {
            Some((src_v, src_m)) => {
                let mut adj_v = Vec::with_capacity(n_primary);
                let mut adj_m = Vec::with_capacity(n_primary);
                let mut adj_any_null = false;
                for ((&dom_row, &rf_val), &rf_ok) in dom_rows_all
                    .iter()
                    .zip(rf_v.iter())
                    .zip(rf_m.iter())
                    .take(n_primary)
                {
                    let val_opt = dom_row
                        .and_then(|sr| valid_f64(&src_v, &src_m, sr))
                        .and_then(|px| {
                            if rf_ok != 0 && rf_val.is_finite() {
                                let p = px * rf_val;
                                p.is_finite().then_some(p)
                            } else {
                                None
                            }
                        });
                    match val_opt {
                        Some(v) => {
                            adj_v.push(v);
                            adj_m.push(1u8);
                        }
                        None => {
                            adj_v.push(f64::NAN);
                            adj_m.push(0u8);
                            adj_any_null = true;
                        }
                    }
                }
                table.set_column(
                    out_col,
                    ColumnData::F64 {
                        values: adj_v,
                        valid: if adj_any_null { Some(adj_m) } else { None },
                    },
                )?;
            }
            None => {
                table.set_column(out_col, ColumnData::full_null(ColumnKind::F64, n_primary))?;
            }
        }
    }
    for slot in &j.slots {
        if let Some((dv, dm, any_null)) = slot_dtes.remove(slot.as_str()) {
            table.set_column(
                format!("{slot}_dte"),
                ColumnData::F64 {
                    values: dv,
                    valid: if any_null { Some(dm) } else { None },
                },
            )?;
        }
        let Some(indices) = slot_indices.get(slot.as_str()) else {
            continue;
        };
        for field in &j.fields {
            let out_col = format!("{slot}_{field}");
            let col_data = match src.column(field) {
                Some(src_col) => src_col.take_opt(indices),
                None => ColumnData::full_null(ColumnKind::F64, n_primary),
            };
            table.set_column(out_col, col_data)?;
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// 13. OptionSurfaceJoin (AF-087)
// ---------------------------------------------------------------------------

struct OptContractRow {
    contract: String,
    is_call: bool,
    strike: f64,
    dte: i64,
    price: f64,
    spot_override: Option<f64>,
    rf_override: Option<f64>,
    q_override: Option<f64>,
    vol: f64,
    oi: f64,
    mult_key: Option<i64>,
}

struct ExpirySurface {
    dte: i64,
    tau: f64,
    atm_iv: Option<f64>,
    rr25: Option<f64>,
    bf25: Option<f64>,
}

struct ComputedSurface {
    atm_iv: Vec<Option<f64>>,
    rr25: Vec<Option<f64>>,
    bf25: Vec<Option<f64>>,
    term_slope: Option<f64>,
    pc_vol_ratio: Option<f64>,
    pc_oi_ratio: Option<f64>,
}

fn parse_call_put(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "c" | "call" | "1" | "true" => Some(true),
        "p" | "put" | "-1" | "0" | "false" => Some(false),
        _ => None,
    }
}

fn interp_total_variance_iv(pts: &[(i64, f64, f64)], target_d: i64) -> Option<f64> {
    if pts.is_empty() || target_d <= 0 {
        return None;
    }
    let first = pts.first()?;
    let last = pts.last()?;
    if target_d <= first.0 {
        return Some(first.2);
    }
    if target_d >= last.0 {
        return Some(last.2);
    }
    for win in pts.windows(2) {
        let (d1, t1, iv1) = win.first().copied()?;
        let (d2, t2, iv2) = win.get(1).copied()?;
        if target_d == d1 {
            return Some(iv1);
        }
        if target_d == d2 {
            return Some(iv2);
        }
        if target_d > d1 && target_d < d2 && t2 > t1 {
            let t_target = target_d as f64 / 365.0;
            let w1 = iv1 * iv1 * t1;
            let w2 = iv2 * iv2 * t2;
            let alpha = (t_target - t1) / (t2 - t1);
            let w_interp = w1 + alpha * (w2 - w1);
            if w_interp > 0.0 && w_interp.is_finite() {
                let sigma = (w_interp / t_target).sqrt();
                return sigma.is_finite().then_some(sigma);
            }
            return None;
        }
    }
    Some(last.2)
}

fn interp_linear_metric(pts: &[(i64, f64, f64)], target_d: i64) -> Option<f64> {
    if pts.is_empty() {
        return None;
    }
    let first = pts.first()?;
    let last = pts.last()?;
    if target_d <= first.0 {
        return Some(first.2);
    }
    if target_d >= last.0 {
        return Some(last.2);
    }
    for win in pts.windows(2) {
        let (d1, t1, v1) = win.first().copied()?;
        let (d2, t2, v2) = win.get(1).copied()?;
        if target_d == d1 {
            return Some(v1);
        }
        if target_d == d2 {
            return Some(v2);
        }
        if target_d > d1 && target_d < d2 && t2 > t1 {
            let t_target = target_d as f64 / 365.0;
            let alpha = (t_target - t1) / (t2 - t1);
            let val = v1 + alpha * (v2 - v1);
            return val.is_finite().then_some(val);
        }
    }
    Some(last.2)
}

pub(super) fn exec_option_surface_join(
    table: &mut DataTable,
    j: &OptionSurfaceJoinSpec,
    key_col: &str,
    primary_dates: &(Vec<i32>, Vec<u8>),
    cutoff: Option<NaiveDate>,
) -> Result<(), DataError> {
    let src_raw = load_table_raw(
        &j.source,
        cutoff,
        None,
        Some(j.source.date_col.as_str()),
        None,
        None,
    )?;
    let src = apply_join_filter(src_raw, j.filter.as_deref())?;
    let n_primary = table.num_rows();

    let emit_empty = |tbl: &mut DataTable| -> Result<(), DataError> {
        for metric in &j.metrics {
            match metric.as_str() {
                "atm_iv" | "rr25" | "bf25" => {
                    for &d in &j.target_tenors_days {
                        tbl.set_column(
                            format!("{metric}_{d}d"),
                            ColumnData::full_null(ColumnKind::F64, n_primary),
                        )?;
                    }
                    tbl.set_column(
                        metric.as_str(),
                        ColumnData::full_null(ColumnKind::F64, n_primary),
                    )?;
                }
                other => {
                    tbl.set_column(other, ColumnData::full_null(ColumnKind::F64, n_primary))?;
                }
            }
        }
        Ok(())
    };

    if src.is_empty() {
        return emit_empty(table);
    }

    // Primary underlying lookup for (spot, rf, div_yield)
    let left_key = if table.has_column(&j.underlying_col) {
        j.underlying_col.as_str()
    } else {
        key_col
    };
    let left_sym_arr = table
        .column(left_key)
        .ok_or_else(|| DataError::Contract {
            detail: format!("OptionSurfaceJoin missing primary key column {left_key:?}"),
        })?
        .to_str_array();
    let (p_days, p_valid) = primary_dates;

    let primary_spot_col_name = j
        .spot_col
        .as_deref()
        .filter(|c| table.has_column(c))
        .unwrap_or("close");
    let primary_spot = table
        .column(primary_spot_col_name)
        .map(ColumnData::to_f64_with_valid);
    let primary_rf = table.column(&j.rf_field).map(ColumnData::to_f64_with_valid);
    let primary_q = j
        .div_yield_field
        .as_deref()
        .and_then(|c| table.column(c))
        .map(ColumnData::to_f64_with_valid);

    let mut primary_ctx: AHashMap<(String, i32), (Option<f64>, f64, f64)> = AHashMap::new();
    for (row, (&d, &m)) in p_days.iter().zip(p_valid.iter()).enumerate() {
        if left_sym_arr.is_null(row) || m == 0 {
            continue;
        }
        let spot = primary_spot
            .as_ref()
            .and_then(|(v, mv)| valid_f64(v, mv, row));
        let rf = primary_rf
            .as_ref()
            .and_then(|(v, mv)| valid_f64(v, mv, row))
            .unwrap_or(0.0);
        let q = primary_q
            .as_ref()
            .and_then(|(v, mv)| valid_f64(v, mv, row))
            .unwrap_or(0.0);
        primary_ctx.insert((left_sym_arr.value(row).to_string(), d), (spot, rf, q));
    }

    // Extract option table columns
    let und_col = resolve_sym_col(&src, &j.underlying_col);
    let und_arr = src
        .column(&und_col)
        .ok_or_else(|| DataError::Contract {
            detail: format!(
                "OptionSurfaceJoin source missing underlying_col {:?}",
                j.underlying_col
            ),
        })?
        .to_str_array();
    let contract_arr = src
        .column(&j.contract_col)
        .ok_or_else(|| DataError::Contract {
            detail: format!(
                "OptionSurfaceJoin source missing contract_col {:?}",
                j.contract_col
            ),
        })?
        .to_str_array();
    let cp_arr = src
        .column(&j.call_put_col)
        .ok_or_else(|| DataError::Contract {
            detail: format!(
                "OptionSurfaceJoin source missing call_put_col {:?}",
                j.call_put_col
            ),
        })?
        .to_str_array();
    let (dt_vals, dt_valid) = src
        .column(&j.source.date_col)
        .ok_or_else(|| DataError::Contract {
            detail: format!(
                "OptionSurfaceJoin source missing date_col {:?}",
                j.source.date_col
            ),
        })?
        .to_date32();
    let (exp_vals, exp_valid) = src
        .column(&j.expiry_col)
        .ok_or_else(|| DataError::Contract {
            detail: format!(
                "OptionSurfaceJoin source missing expiry_col {:?}",
                j.expiry_col
            ),
        })?
        .to_date32();
    let (strike_vals, strike_valid) = src
        .column(&j.strike_col)
        .ok_or_else(|| DataError::Contract {
            detail: format!(
                "OptionSurfaceJoin source missing strike_col {:?}",
                j.strike_col
            ),
        })?
        .to_f64_with_valid();
    let (price_vals, price_valid) = src
        .column(&j.price_col)
        .ok_or_else(|| DataError::Contract {
            detail: format!(
                "OptionSurfaceJoin source missing price_col {:?}",
                j.price_col
            ),
        })?
        .to_f64_with_valid();

    let opt_spot = j
        .spot_col
        .as_deref()
        .and_then(|c| src.column(c))
        .map(ColumnData::to_f64_with_valid);
    let opt_rf = src.column(&j.rf_field).map(ColumnData::to_f64_with_valid);
    let opt_q = j
        .div_yield_field
        .as_deref()
        .and_then(|c| src.column(c))
        .map(ColumnData::to_f64_with_valid);
    let opt_vol = src.column(&j.vol_col).map(ColumnData::to_f64_with_valid);
    let opt_oi = src.column(&j.oi_col).map(ColumnData::to_f64_with_valid);
    let opt_mult = j
        .multiplier_col
        .as_deref()
        .and_then(|c| src.column(c))
        .map(ColumnData::to_f64_with_valid);

    // Group strictly single-date by (underlying, trade_date), deduplicating duplicate
    // contract_code rows (keep last deterministically by row order).
    let mut groups: AHashMap<(String, i32), BTreeMap<String, OptContractRow>> = AHashMap::new();
    for row in 0..src.num_rows() {
        if und_arr.is_null(row) || contract_arr.is_null(row) || cp_arr.is_null(row) {
            continue;
        }
        if dt_valid.get(row).copied().unwrap_or(0) == 0
            || exp_valid.get(row).copied().unwrap_or(0) == 0
        {
            continue;
        }
        let Some(is_call) = parse_call_put(cp_arr.value(row)) else {
            continue;
        };
        let trade_day = dt_vals.get(row).copied().unwrap_or(0);
        let exp_day = exp_vals.get(row).copied().unwrap_or(0);
        let dte = i64::from(exp_day) - i64::from(trade_day);
        if dte < j.min_dte || dte <= 0 {
            continue;
        }
        let Some(strike) = valid_f64(&strike_vals, &strike_valid, row) else {
            continue;
        };
        let Some(price) = valid_f64(&price_vals, &price_valid, row) else {
            continue;
        };
        if strike <= 0.0 || price <= 0.0 {
            continue;
        }
        let vol = opt_vol
            .as_ref()
            .and_then(|(v, m)| valid_f64(v, m, row))
            .filter(|&v| v >= 0.0)
            .unwrap_or(0.0);
        let oi = opt_oi
            .as_ref()
            .and_then(|(v, m)| valid_f64(v, m, row))
            .filter(|&v| v >= 0.0)
            .unwrap_or(0.0);
        let mult_key = opt_mult
            .as_ref()
            .and_then(|(v, m)| valid_f64(v, m, row))
            .filter(|&v| v > 0.0)
            .map(|v| (v * 1000.0).round() as i64);
        let spot_override = opt_spot
            .as_ref()
            .and_then(|(v, m)| valid_f64(v, m, row))
            .filter(|&v| v > 0.0);
        let rf_override = opt_rf.as_ref().and_then(|(v, m)| valid_f64(v, m, row));
        let q_override = opt_q.as_ref().and_then(|(v, m)| valid_f64(v, m, row));

        let contract = contract_arr.value(row).to_string();
        groups
            .entry((und_arr.value(row).to_string(), trade_day))
            .or_default()
            .insert(
                contract.clone(),
                OptContractRow {
                    contract,
                    is_call,
                    strike,
                    dte,
                    price,
                    spot_override,
                    rf_override,
                    q_override,
                    vol,
                    oi,
                    mult_key,
                },
            );
    }

    let n_tenors = j.target_tenors_days.len();
    let mut surfaces: AHashMap<(String, i32), ComputedSurface> = AHashMap::new();

    for ((und, trade_day), rows_by_contract) in &groups {
        // Apply multiplier_policy strictly within this single-date group
        let selected_mult: Option<i64> = if opt_mult.is_some() && j.multiplier_policy != "all" {
            let mut oi_by_mult: BTreeMap<i64, f64> = BTreeMap::new();
            for r in rows_by_contract.values() {
                if let Some(mk) = r.mult_key {
                    *oi_by_mult.entry(mk).or_insert(0.0) += r.oi;
                }
            }
            if j.multiplier_policy == "standard_only" && oi_by_mult.contains_key(&10_000_000) {
                Some(10_000_000)
            } else {
                let mut best: Option<(i64, f64)> = None;
                for (&mk, &tot_oi) in &oi_by_mult {
                    let take = match best {
                        None => true,
                        Some((bmk, boi)) => tot_oi > boi || (tot_oi == boi && mk < bmk),
                    };
                    if take {
                        best = Some((mk, tot_oi));
                    }
                }
                best.map(|(mk, _)| mk)
            }
        } else {
            None
        };

        let retained: Vec<&OptContractRow> = rows_by_contract
            .values()
            .filter(|r| selected_mult.is_none_or(|mk| r.mult_key == Some(mk)))
            .collect();

        if retained.is_empty() {
            continue;
        }

        // Put-call volume and OI ratios over retained contracts
        let mut call_vol = 0.0;
        let mut put_vol = 0.0;
        let mut call_oi = 0.0;
        let mut put_oi = 0.0;
        for r in &retained {
            if r.is_call {
                call_vol += r.vol;
                call_oi += r.oi;
            } else {
                put_vol += r.vol;
                put_oi += r.oi;
            }
        }
        let pc_vol_ratio = (call_vol > 0.0).then_some(put_vol / call_vol);
        let pc_oi_ratio = (call_oi > 0.0).then_some(put_oi / call_oi);

        let p_info = primary_ctx.get(&(und.clone(), *trade_day)).copied();
        let default_spot = p_info.and_then(|(s, _, _)| s);
        let default_rf = p_info.map_or(0.0, |(_, r, _)| r);
        let default_q = p_info.map_or(0.0, |(_, _, q)| q);

        // Group retained contracts by expiry DTE
        let mut by_dte: BTreeMap<i64, Vec<&OptContractRow>> = BTreeMap::new();
        for &r in &retained {
            by_dte.entry(r.dte).or_default().push(r);
        }

        let mut exp_surfaces: Vec<ExpirySurface> = Vec::with_capacity(by_dte.len());
        for (dte, contracts) in by_dte {
            let tau = dte as f64 / 365.0;
            let mut best_call_atm: Option<(f64, f64, &str, f64)> = None;
            let mut best_put_atm: Option<(f64, f64, &str, f64)> = None;
            let mut best_c25: Option<(f64, f64, &str, f64)> = None;
            let mut best_p25: Option<(f64, f64, &str, f64)> = None;

            for c in contracts {
                let Some(spot) = c.spot_override.or(default_spot) else {
                    continue;
                };
                if spot <= 0.0 {
                    continue;
                }
                let rf = c.rf_override.unwrap_or(default_rf);
                let q = c.q_override.unwrap_or(default_q);
                let iv = bs_implied_vol_option_scalar(BsOptionIvParams {
                    option_price: c.price,
                    spot,
                    strike: c.strike,
                    rf,
                    q,
                    tau,
                    is_call: c.is_call,
                    min_vol: 1e-4,
                    max_vol: 5.0,
                });
                if !iv.is_finite() {
                    continue;
                }
                let delta = bs_option_delta_scalar(spot, c.strike, tau, iv, rf, q, c.is_call);
                let fwd = spot * ((rf - q) * tau).exp();
                let dist_atm = (c.strike - fwd).abs();

                fn update_best<'a>(
                    slot: &mut Option<(f64, f64, &'a str, f64)>,
                    dist: f64,
                    strike: f64,
                    code: &'a str,
                    val: f64,
                ) {
                    let take = match *slot {
                        None => true,
                        Some((bd, bk, bc, _)) => {
                            dist < bd - 1e-12
                                || ((dist - bd).abs() <= 1e-12
                                    && (strike < bk || (strike == bk && code < bc)))
                        }
                    };
                    if take {
                        *slot = Some((dist, strike, code, val));
                    }
                }

                if c.is_call {
                    update_best(&mut best_call_atm, dist_atm, c.strike, &c.contract, iv);
                    if delta.is_finite() {
                        update_best(
                            &mut best_c25,
                            (delta - 0.25).abs(),
                            c.strike,
                            &c.contract,
                            iv,
                        );
                    }
                } else {
                    update_best(&mut best_put_atm, dist_atm, c.strike, &c.contract, iv);
                    if delta.is_finite() {
                        update_best(
                            &mut best_p25,
                            (delta + 0.25).abs(),
                            c.strike,
                            &c.contract,
                            iv,
                        );
                    }
                }
            }

            let atm_iv = match (best_call_atm, best_put_atm) {
                (Some((dc, _, _, vc)), Some((dp, _, _, vp))) => {
                    if (dc - dp).abs() <= 1e-9 {
                        Some(0.5 * (vc + vp))
                    } else if dc < dp {
                        Some(vc)
                    } else {
                        Some(vp)
                    }
                }
                (Some((_, _, _, vc)), None) => Some(vc),
                (None, Some((_, _, _, vp))) => Some(vp),
                (None, None) => None,
            };
            let iv_c25 = best_c25.map(|t| t.3);
            let iv_p25 = best_p25.map(|t| t.3);
            let rr25 = match (iv_c25, iv_p25) {
                (Some(c25), Some(p25)) => Some(c25 - p25),
                _ => None,
            };
            let bf25 = match (iv_c25, iv_p25, atm_iv) {
                (Some(c25), Some(p25), Some(atm)) => Some(0.5 * (c25 + p25) - atm),
                _ => None,
            };

            exp_surfaces.push(ExpirySurface {
                dte,
                tau,
                atm_iv,
                rr25,
                bf25,
            });
        }

        let atm_pts: Vec<(i64, f64, f64)> = exp_surfaces
            .iter()
            .filter_map(|e| e.atm_iv.map(|v| (e.dte, e.tau, v)))
            .collect();
        let rr_pts: Vec<(i64, f64, f64)> = exp_surfaces
            .iter()
            .filter_map(|e| e.rr25.map(|v| (e.dte, e.tau, v)))
            .collect();
        let bf_pts: Vec<(i64, f64, f64)> = exp_surfaces
            .iter()
            .filter_map(|e| e.bf25.map(|v| (e.dte, e.tau, v)))
            .collect();

        let mut atm_out = Vec::with_capacity(n_tenors);
        let mut rr_out = Vec::with_capacity(n_tenors);
        let mut bf_out = Vec::with_capacity(n_tenors);
        for &target_d in &j.target_tenors_days {
            atm_out.push(interp_total_variance_iv(&atm_pts, target_d));
            rr_out.push(interp_linear_metric(&rr_pts, target_d));
            bf_out.push(interp_linear_metric(&bf_pts, target_d));
        }

        let term_slope = if j.target_tenors_days.len() >= 2 {
            let min_pos = j
                .target_tenors_days
                .iter()
                .enumerate()
                .min_by_key(|&(_, &d)| d)
                .map(|(i, _)| i);
            let max_pos = j
                .target_tenors_days
                .iter()
                .enumerate()
                .max_by_key(|&(_, &d)| d)
                .map(|(i, _)| i);
            match (
                max_pos.and_then(|i| atm_out.get(i).copied().flatten()),
                min_pos.and_then(|i| atm_out.get(i).copied().flatten()),
            ) {
                (Some(far_iv), Some(near_iv)) => Some(far_iv - near_iv),
                _ => None,
            }
        } else if atm_pts.len() >= 2 {
            match (atm_pts.last(), atm_pts.first()) {
                (Some(far), Some(near)) => Some(far.2 - near.2),
                _ => None,
            }
        } else {
            None
        };

        surfaces.insert(
            (und.clone(), *trade_day),
            ComputedSurface {
                atm_iv: atm_out,
                rr25: rr_out,
                bf25: bf_out,
                term_slope,
                pc_vol_ratio,
                pc_oi_ratio,
            },
        );
    }

    // Build output columns aligned to primary (left_key, primary_dates)
    let build_f64_col = |extract: &dyn Fn(&ComputedSurface) -> Option<f64>| -> ColumnData {
        let mut vals = Vec::with_capacity(n_primary);
        let mut valid = Vec::with_capacity(n_primary);
        let mut any_null = false;
        for (row, (&d, &m)) in p_days.iter().zip(p_valid.iter()).enumerate() {
            let val_opt = if !left_sym_arr.is_null(row) && m != 0 {
                surfaces
                    .get(&(left_sym_arr.value(row).to_string(), d))
                    .and_then(extract)
            } else {
                None
            };
            match val_opt {
                Some(v) if v.is_finite() => {
                    vals.push(v);
                    valid.push(1u8);
                }
                _ => {
                    vals.push(f64::NAN);
                    valid.push(0u8);
                    any_null = true;
                }
            }
        }
        ColumnData::F64 {
            values: vals,
            valid: if any_null { Some(valid) } else { None },
        }
    };

    for metric in &j.metrics {
        match metric.as_str() {
            "atm_iv" => {
                for (t_idx, &d) in j.target_tenors_days.iter().enumerate() {
                    let col = build_f64_col(&|s| s.atm_iv.get(t_idx).copied().flatten());
                    table.set_column(format!("atm_iv_{d}d"), col)?;
                }
                let first_col = build_f64_col(&|s| s.atm_iv.first().copied().flatten());
                table.set_column("atm_iv", first_col)?;
            }
            "rr25" => {
                for (t_idx, &d) in j.target_tenors_days.iter().enumerate() {
                    let col = build_f64_col(&|s| s.rr25.get(t_idx).copied().flatten());
                    table.set_column(format!("rr25_{d}d"), col)?;
                }
                let first_col = build_f64_col(&|s| s.rr25.first().copied().flatten());
                table.set_column("rr25", first_col)?;
            }
            "bf25" => {
                for (t_idx, &d) in j.target_tenors_days.iter().enumerate() {
                    let col = build_f64_col(&|s| s.bf25.get(t_idx).copied().flatten());
                    table.set_column(format!("bf25_{d}d"), col)?;
                }
                let first_col = build_f64_col(&|s| s.bf25.first().copied().flatten());
                table.set_column("bf25", first_col)?;
            }
            "term_slope" => {
                let col = build_f64_col(&|s| s.term_slope);
                table.set_column("term_slope", col)?;
            }
            "pc_vol_ratio" => {
                let col = build_f64_col(&|s| s.pc_vol_ratio);
                table.set_column("pc_vol_ratio", col)?;
            }
            "pc_oi_ratio" => {
                let col = build_f64_col(&|s| s.pc_oi_ratio);
                table.set_column("pc_oi_ratio", col)?;
            }
            _ => {}
        }
    }

    Ok(())
}
