//! Strictly causal completed-period calendar resampling (`resample_calendar`, AF-077A).
//!
//! Assigns each row `t` to its Gregorian/ISO calendar period `P(t)` (`"1W"`, `"1M"`, `"1Q"`)
//! from `TradingDate`, finalizes a period summary only when `P(t)` advances to a new period,
//! and emits the finalized summary at `completed.len() - 1 - lag_periods` (or `NaN` during
//! warmup). Never peeks at the current incomplete period or any future date (`tol = 0.0`).

use alfars_core::time::TradingDate;
use alfars_data::storage::sources::stable_category_hash_i64;
use chrono::{Datelike, NaiveDate};

/// Unix epoch (1970-01-01) in proleptic Gregorian CE days (matching `alfars_core::time`).
const EPOCH_CE_DAYS: i32 = 719_163;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalendarFreq {
    W1,
    M1,
    Q1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalendarAgg {
    Last,
    First,
    Sum,
    Mean,
    Std,
    Max,
    Min,
    Prod,
}

/// Decode string-literal category hash for `resample_calendar` frequency (`"1W"`, `"1M"`, `"1Q"`).
pub fn decode_calendar_freq(hash: i64) -> Option<CalendarFreq> {
    if hash == stable_category_hash_i64("1W") {
        Some(CalendarFreq::W1)
    } else if hash == stable_category_hash_i64("1M") {
        Some(CalendarFreq::M1)
    } else if hash == stable_category_hash_i64("1Q") {
        Some(CalendarFreq::Q1)
    } else {
        None
    }
}

/// Decode string-literal category hash for `resample_calendar` aggregation.
pub fn decode_calendar_agg(hash: i64) -> Option<CalendarAgg> {
    if hash == stable_category_hash_i64("last") {
        Some(CalendarAgg::Last)
    } else if hash == stable_category_hash_i64("first") {
        Some(CalendarAgg::First)
    } else if hash == stable_category_hash_i64("sum") {
        Some(CalendarAgg::Sum)
    } else if hash == stable_category_hash_i64("mean") {
        Some(CalendarAgg::Mean)
    } else if hash == stable_category_hash_i64("std") {
        Some(CalendarAgg::Std)
    } else if hash == stable_category_hash_i64("max") {
        Some(CalendarAgg::Max)
    } else if hash == stable_category_hash_i64("min") {
        Some(CalendarAgg::Min)
    } else if hash == stable_category_hash_i64("prod") {
        Some(CalendarAgg::Prod)
    } else {
        None
    }
}

/// Convert a slice of `TradingDate`s into calendar period keys `(year, sub_period)`.
pub fn calendar_period_keys(
    dates: &[TradingDate],
    freq: CalendarFreq,
) -> Result<Vec<(i32, u32)>, String> {
    let mut keys = Vec::with_capacity(dates.len());
    for td in dates {
        let days_u64 = td.days();
        let days_i32 = i32::try_from(days_u64)
            .map_err(|_| format!("resample_calendar date days out of range: {days_u64}"))?;
        let ce_days = EPOCH_CE_DAYS
            .checked_add(days_i32)
            .ok_or_else(|| format!("resample_calendar date overflow: {days_u64}"))?;
        let nd = NaiveDate::from_num_days_from_ce_opt(ce_days)
            .ok_or_else(|| format!("resample_calendar invalid TradingDate days={days_u64}"))?;
        let key = match freq {
            CalendarFreq::W1 => {
                let iw = nd.iso_week();
                (iw.year(), iw.week())
            }
            CalendarFreq::M1 => (nd.year(), nd.month()),
            CalendarFreq::Q1 => (nd.year(), (nd.month() - 1) / 3 + 1),
        };
        keys.push(key);
    }
    Ok(keys)
}

#[inline]
fn finalize_period(vals: &[f64], agg: CalendarAgg) -> f64 {
    let n = vals.len();
    if n == 0 {
        return f64::NAN;
    }
    let out = match agg {
        CalendarAgg::Last => vals.last().copied().unwrap_or(f64::NAN),
        CalendarAgg::First => vals.first().copied().unwrap_or(f64::NAN),
        CalendarAgg::Sum => vals.iter().copied().sum::<f64>(),
        CalendarAgg::Mean => vals.iter().copied().sum::<f64>() / (n as f64),
        CalendarAgg::Std => {
            if n < 2 {
                return f64::NAN;
            }
            let nf = n as f64;
            let mean = vals.iter().copied().sum::<f64>() / nf;
            let mut m2 = 0.0_f64;
            for &v in vals {
                let d = v - mean;
                m2 += d * d;
            }
            (m2 / (nf - 1.0)).max(0.0).sqrt()
        }
        CalendarAgg::Max => vals.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        CalendarAgg::Min => vals.iter().copied().fold(f64::INFINITY, f64::min),
        CalendarAgg::Prod => vals.iter().copied().product::<f64>(),
    };
    if out.is_finite() { out } else { f64::NAN }
}

/// Strictly causal completed-period calendar resample on a single instrument series.
pub fn resample_calendar_series(
    x: &[f64],
    period_keys: &[(i32, u32)],
    agg: CalendarAgg,
    lag_periods: usize,
) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![f64::NAN; n];
    if n == 0 || period_keys.len() != n {
        return out;
    }
    let mut completed: Vec<f64> = Vec::new();
    let mut cur_key: Option<(i32, u32)> = None;
    let mut cur_vals: Vec<f64> = Vec::new();

    for (out_slot, (&key, &v)) in out.iter_mut().zip(period_keys.iter().zip(x.iter())) {
        if cur_key != Some(key) {
            if cur_key.is_some() {
                completed.push(finalize_period(&cur_vals, agg));
                cur_vals.clear();
            }
            cur_key = Some(key);
        }
        if let Some(idx) = completed
            .len()
            .checked_sub(1)
            .and_then(|last| last.checked_sub(lag_periods))
            && let Some(&val) = completed.get(idx)
        {
            *out_slot = val;
        }
        if v.is_finite() {
            cur_vals.push(v);
        }
    }
    out
}
