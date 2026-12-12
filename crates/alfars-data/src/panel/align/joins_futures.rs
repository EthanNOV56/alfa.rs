//! Stage-1 causal `FuturesRollJoin` (`AF-086`, `AF-131`) kernel (L1).
//!
//! Pure Rust, zero `unsafe`, zero Polars, deterministic tie-breaking, and
//! `tol=0.0` truncation invariance.

use std::collections::BTreeMap;

use ahash::AHashMap;
use arrow::array::{Array, StringBuilder};
use chrono::{Datelike, NaiveDate};

use crate::DataError;

use super::common::{apply_join_filter, valid_f64};
use crate::panel::dataspec::spec::FuturesRollJoinSpec;
use crate::panel::dataspec::table::{
    ColumnData, ColumnKind, DataTable, epoch_days_to_naive_date, naive_date_to_epoch_days,
};
use crate::storage::io::load_table_raw;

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
