//! Detailed matrix, universe, and callback parity comparators for truncation
//! and pseudo-production auditing.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::helpers::{
    DetailedMatrixCompare, DetailedUniverseCompare, RawMatrix, TruncationViolation,
};

// ---------------------------------------------------------------------------
// 3. Detailed Aligned Matrix, Universe & Callback Comparison (AF-100)
// ---------------------------------------------------------------------------

pub fn update_per_key_max(map: &mut BTreeMap<String, f64>, key: &str, diff: f64) {
    let entry = map.entry(key.to_string()).or_insert(0.0);
    if diff.is_nan() || entry.is_nan() {
        *entry = f64::NAN;
    } else if diff > *entry {
        *entry = diff;
    }
}

/// Detailed aligned matrix comparison mirroring `crate::pipeline::compare_aligned_matrices`
/// while capturing the exact first `(trade_date, symbol, full_val, trunc_val, abs_diff)` cell
/// violating `tol` (`AF-100`).
#[allow(
    clippy::too_many_arguments,
    reason = "aligned matrix parity comparison binds reference/actual panels, tolerances, and diagnostic context"
)]
pub fn compare_aligned_matrices_detailed(
    full_mat: &RawMatrix,
    trunc_mat: &RawMatrix,
    start_iso: Option<&str>,
    trunc_iso: &str,
    check_future_zero: bool,
    tol: f64,
    key: &str,
) -> DetailedMatrixCompare {
    let f_ncols = full_mat.symbols.len();
    let t_ncols = trunc_mat.symbols.len();
    if full_mat.values.len() != full_mat.dates.len() * f_ncols
        || trunc_mat.values.len() != trunc_mat.dates.len() * t_ncols
    {
        return DetailedMatrixCompare {
            max_abs_diff: f64::INFINITY,
            n_dates: 0,
            n_symbols: 0,
            first_violation: Some(TruncationViolation {
                trunc_date: trunc_iso.to_string(),
                key: key.to_string(),
                trade_date: trunc_iso.to_string(),
                symbol: "<shape_mismatch>".to_string(),
                full_val: f64::NAN,
                trunc_val: f64::NAN,
                abs_diff: f64::INFINITY,
            }),
        };
    }

    let mut f_d_idx: HashMap<&str, usize> = HashMap::with_capacity(full_mat.dates.len());
    for (i, d) in full_mat.dates.iter().enumerate() {
        f_d_idx.insert(d.as_str(), i);
    }
    let mut t_d_idx: HashMap<&str, usize> = HashMap::with_capacity(trunc_mat.dates.len());
    for (i, d) in trunc_mat.dates.iter().enumerate() {
        t_d_idx.insert(d.as_str(), i);
    }
    let mut f_s_idx: HashMap<&str, usize> = HashMap::with_capacity(full_mat.symbols.len());
    for (j, s) in full_mat.symbols.iter().enumerate() {
        f_s_idx.insert(s.as_str(), j);
    }
    let mut t_s_idx: HashMap<&str, usize> = HashMap::with_capacity(trunc_mat.symbols.len());
    for (j, s) in trunc_mat.symbols.iter().enumerate() {
        t_s_idx.insert(s.as_str(), j);
    }

    let mut common_dates: Vec<&str> = f_d_idx
        .keys()
        .copied()
        .filter(|&d| {
            t_d_idx.contains_key(d) && d <= trunc_iso && start_iso.is_none_or(|start| d >= start)
        })
        .collect();
    common_dates.sort_unstable();

    let mut common_syms: Vec<&str> = f_s_idx
        .keys()
        .copied()
        .filter(|&s| t_s_idx.contains_key(s))
        .collect();
    common_syms.sort_unstable();

    let n_dates = common_dates.len();
    let n_symbols = common_syms.len();
    if n_dates == 0 || n_symbols == 0 {
        return DetailedMatrixCompare {
            max_abs_diff: f64::INFINITY,
            n_dates,
            n_symbols,
            first_violation: Some(TruncationViolation {
                trunc_date: trunc_iso.to_string(),
                key: key.to_string(),
                trade_date: trunc_iso.to_string(),
                symbol: "<empty_intersection>".to_string(),
                full_val: f64::NAN,
                trunc_val: f64::NAN,
                abs_diff: f64::INFINITY,
            }),
        };
    }

    let mut max_diff = 0.0_f64;
    let mut saw_nan_diff = false;
    let mut first_violation: Option<TruncationViolation> = None;

    for &d_str in &common_dates {
        let (Some(&rf), Some(&rt)) = (f_d_idx.get(d_str), t_d_idx.get(d_str)) else {
            continue;
        };
        let f_row_off = rf * f_ncols;
        let t_row_off = rt * t_ncols;
        for &s_str in &common_syms {
            let (Some(&cf), Some(&ct)) = (f_s_idx.get(s_str), t_s_idx.get(s_str)) else {
                continue;
            };
            let a = full_mat
                .values
                .get(f_row_off + cf)
                .copied()
                .unwrap_or(f64::NAN);
            let b = trunc_mat
                .values
                .get(t_row_off + ct)
                .copied()
                .unwrap_or(f64::NAN);
            let a_nan = a.is_nan();
            let b_nan = b.is_nan();
            if a_nan != b_nan {
                if first_violation.is_none() {
                    first_violation = Some(TruncationViolation {
                        trunc_date: trunc_iso.to_string(),
                        key: key.to_string(),
                        trade_date: d_str.to_string(),
                        symbol: s_str.to_string(),
                        full_val: a,
                        trunc_val: b,
                        abs_diff: f64::INFINITY,
                    });
                }
                return DetailedMatrixCompare {
                    max_abs_diff: f64::INFINITY,
                    n_dates,
                    n_symbols,
                    first_violation,
                };
            }
            if !a_nan {
                let d = (a - b).abs();
                if d.is_nan() {
                    saw_nan_diff = true;
                    if first_violation.is_none() {
                        first_violation = Some(TruncationViolation {
                            trunc_date: trunc_iso.to_string(),
                            key: key.to_string(),
                            trade_date: d_str.to_string(),
                            symbol: s_str.to_string(),
                            full_val: a,
                            trunc_val: b,
                            abs_diff: d,
                        });
                    }
                } else {
                    if d > max_diff {
                        max_diff = d;
                    }
                    if d > tol && first_violation.is_none() {
                        first_violation = Some(TruncationViolation {
                            trunc_date: trunc_iso.to_string(),
                            key: key.to_string(),
                            trade_date: d_str.to_string(),
                            symbol: s_str.to_string(),
                            full_val: a,
                            trunc_val: b,
                            abs_diff: d,
                        });
                    }
                }
            }
        }
    }
    if saw_nan_diff {
        max_diff = f64::NAN;
    }

    if check_future_zero {
        let mut extra_syms: Vec<&str> = full_mat
            .symbols
            .iter()
            .map(String::as_str)
            .filter(|s| !t_s_idx.contains_key(s))
            .collect();
        extra_syms.sort_unstable();
        if !extra_syms.is_empty() {
            let mut extra_max = 0.0_f64;
            let mut found_non_nan = false;
            for &d_str in &common_dates {
                let Some(&rf) = f_d_idx.get(d_str) else {
                    continue;
                };
                let f_row_off = rf * f_ncols;
                for &s_str in &extra_syms {
                    let Some(&cf) = f_s_idx.get(s_str) else {
                        continue;
                    };
                    let v = full_mat
                        .values
                        .get(f_row_off + cf)
                        .copied()
                        .unwrap_or(f64::NAN);
                    if !v.is_nan() {
                        found_non_nan = true;
                        let av = v.abs();
                        if av > extra_max {
                            extra_max = av;
                        }
                        if av > tol && first_violation.is_none() {
                            first_violation = Some(TruncationViolation {
                                trunc_date: trunc_iso.to_string(),
                                key: key.to_string(),
                                trade_date: d_str.to_string(),
                                symbol: s_str.to_string(),
                                full_val: v,
                                trunc_val: 0.0,
                                abs_diff: av,
                            });
                        }
                    }
                }
            }
            if found_non_nan && !max_diff.is_nan() && extra_max > max_diff {
                max_diff = extra_max;
            }
        }
    }

    DetailedMatrixCompare {
        max_abs_diff: max_diff,
        n_dates,
        n_symbols,
        first_violation,
    }
}

/// Exact PIT universe membership comparison across `[start_iso, trunc_iso]`
/// returning total mismatch cell count and the first mismatching `(trade_date, symbol)` (`AF-100`).
pub fn compare_universe_matrices_detailed(
    full_u: &RawMatrix,
    trunc_u: &RawMatrix,
    start_iso: &str,
    trunc_iso: &str,
    key: &str,
) -> DetailedUniverseCompare {
    let f_ncols = full_u.symbols.len();
    let t_ncols = trunc_u.symbols.len();

    let mut f_d: HashMap<&str, usize> = HashMap::with_capacity(full_u.dates.len());
    for (i, d) in full_u.dates.iter().enumerate() {
        f_d.insert(d.as_str(), i);
    }
    let mut t_d: HashMap<&str, usize> = HashMap::with_capacity(trunc_u.dates.len());
    for (i, d) in trunc_u.dates.iter().enumerate() {
        t_d.insert(d.as_str(), i);
    }
    let mut f_c: HashMap<&str, usize> = HashMap::with_capacity(full_u.symbols.len());
    for (j, c) in full_u.symbols.iter().enumerate() {
        f_c.insert(c.as_str(), j);
    }
    let mut t_c: HashMap<&str, usize> = HashMap::with_capacity(trunc_u.symbols.len());
    for (j, c) in trunc_u.symbols.iter().enumerate() {
        t_c.insert(c.as_str(), j);
    }

    let mut all_dates_set: BTreeSet<&str> = BTreeSet::new();
    for &d in f_d.keys().chain(t_d.keys()) {
        if d >= start_iso && d <= trunc_iso {
            all_dates_set.insert(d);
        }
    }

    let mut both_dates: Vec<&str> = Vec::with_capacity(all_dates_set.len());
    let mut first_violation: Option<TruncationViolation> = None;
    for &d in &all_dates_set {
        let in_f = f_d.contains_key(d);
        let in_t = t_d.contains_key(d);
        if in_f && in_t {
            both_dates.push(d);
        } else if first_violation.is_none() {
            first_violation = Some(TruncationViolation {
                trunc_date: trunc_iso.to_string(),
                key: key.to_string(),
                trade_date: d.to_string(),
                symbol: "<date_axis_mismatch>".to_string(),
                full_val: if in_f { 1.0 } else { 0.0 },
                trunc_val: if in_t { 1.0 } else { 0.0 },
                abs_diff: 1.0,
            });
        }
    }

    let mut mismatches: usize = 0;
    let missing_dates = all_dates_set.len().saturating_sub(both_dates.len());
    if missing_dates > 0 {
        mismatches += missing_dates * f_ncols.max(t_ncols).max(1);
    }

    let mut common_syms: Vec<&str> = f_c
        .keys()
        .copied()
        .filter(|&s| t_c.contains_key(s))
        .collect();
    common_syms.sort_unstable();

    let n_dates = both_dates.len();
    let n_symbols = common_syms.len();
    if both_dates.is_empty() {
        return DetailedUniverseCompare {
            mismatches,
            n_dates,
            n_symbols,
            max_abs_diff: if mismatches > 0 { 1.0 } else { 0.0 },
            first_violation,
        };
    }

    for &d in &both_dates {
        let (Some(&fr), Some(&tr)) = (f_d.get(d), t_d.get(d)) else {
            continue;
        };
        let f_off = fr * f_ncols;
        let t_off = tr * t_ncols;
        for &s in &common_syms {
            let (Some(&fc), Some(&tc)) = (f_c.get(s), t_c.get(s)) else {
                continue;
            };
            let fa = full_u.values.get(f_off + fc).copied().unwrap_or(f64::NAN);
            let ta = trunc_u.values.get(t_off + tc).copied().unwrap_or(f64::NAN);
            let fb = fa.is_finite() && fa != 0.0;
            let tb = ta.is_finite() && ta != 0.0;
            if fb != tb {
                mismatches += 1;
                if first_violation.is_none() {
                    first_violation = Some(TruncationViolation {
                        trunc_date: trunc_iso.to_string(),
                        key: key.to_string(),
                        trade_date: d.to_string(),
                        symbol: s.to_string(),
                        full_val: if fb { 1.0 } else { 0.0 },
                        trunc_val: if tb { 1.0 } else { 0.0 },
                        abs_diff: 1.0,
                    });
                }
            }
        }
    }

    let mut only_f: Vec<&str> = f_c
        .keys()
        .copied()
        .filter(|s| !t_c.contains_key(s))
        .collect();
    only_f.sort_unstable();
    if !only_f.is_empty() {
        for &d in &both_dates {
            let Some(&fr) = f_d.get(d) else {
                continue;
            };
            let f_off = fr * f_ncols;
            for &s in &only_f {
                let Some(&fc) = f_c.get(s) else {
                    continue;
                };
                let fa = full_u.values.get(f_off + fc).copied().unwrap_or(f64::NAN);
                if fa.is_finite() && fa != 0.0 {
                    mismatches += 1;
                    if first_violation.is_none() {
                        first_violation = Some(TruncationViolation {
                            trunc_date: trunc_iso.to_string(),
                            key: key.to_string(),
                            trade_date: d.to_string(),
                            symbol: s.to_string(),
                            full_val: 1.0,
                            trunc_val: 0.0,
                            abs_diff: 1.0,
                        });
                    }
                }
            }
        }
    }

    let mut only_t: Vec<&str> = t_c
        .keys()
        .copied()
        .filter(|s| !f_c.contains_key(s))
        .collect();
    only_t.sort_unstable();
    if !only_t.is_empty() {
        for &d in &both_dates {
            let Some(&tr) = t_d.get(d) else {
                continue;
            };
            let t_off = tr * t_ncols;
            for &s in &only_t {
                let Some(&tc) = t_c.get(s) else {
                    continue;
                };
                let ta = trunc_u.values.get(t_off + tc).copied().unwrap_or(f64::NAN);
                if ta.is_finite() && ta != 0.0 {
                    mismatches += 1;
                    if first_violation.is_none() {
                        first_violation = Some(TruncationViolation {
                            trunc_date: trunc_iso.to_string(),
                            key: key.to_string(),
                            trade_date: d.to_string(),
                            symbol: s.to_string(),
                            full_val: 0.0,
                            trunc_val: 1.0,
                            abs_diff: 1.0,
                        });
                    }
                }
            }
        }
    }

    DetailedUniverseCompare {
        mismatches,
        n_dates,
        n_symbols,
        max_abs_diff: if mismatches > 0 { 1.0 } else { 0.0 },
        first_violation,
    }
}

/// Strict callback matrix comparison on all dates `<= trunc_iso` (`AF-100`).
pub fn compare_callback_matrices_strict(
    full_mat: &RawMatrix,
    trunc_mat: &RawMatrix,
    start_iso: Option<&str>,
    trunc_iso: &str,
    tol: f64,
    key: &str,
) -> DetailedMatrixCompare {
    if let Some(bad_d) = trunc_mat.dates.iter().find(|d| d.as_str() > trunc_iso) {
        return DetailedMatrixCompare {
            max_abs_diff: f64::INFINITY,
            n_dates: 0,
            n_symbols: 0,
            first_violation: Some(TruncationViolation {
                trunc_date: trunc_iso.to_string(),
                key: key.to_string(),
                trade_date: bad_d.clone(),
                symbol: "<date_beyond_trunc>".to_string(),
                full_val: f64::NAN,
                trunc_val: f64::NAN,
                abs_diff: f64::INFINITY,
            }),
        };
    }

    let mut full_dates_le: Vec<&str> = full_mat
        .dates
        .iter()
        .map(String::as_str)
        .filter(|&d| d <= trunc_iso && start_iso.is_none_or(|s| d >= s))
        .collect();
    full_dates_le.sort_unstable();
    full_dates_le.dedup();

    let mut trunc_dates_le: Vec<&str> = trunc_mat
        .dates
        .iter()
        .map(String::as_str)
        .filter(|&d| d <= trunc_iso && start_iso.is_none_or(|s| d >= s))
        .collect();
    trunc_dates_le.sort_unstable();
    trunc_dates_le.dedup();

    if full_dates_le.is_empty() || trunc_dates_le.is_empty() || full_dates_le != trunc_dates_le {
        return DetailedMatrixCompare {
            max_abs_diff: f64::INFINITY,
            n_dates: 0,
            n_symbols: 0,
            first_violation: Some(TruncationViolation {
                trunc_date: trunc_iso.to_string(),
                key: key.to_string(),
                trade_date: trunc_iso.to_string(),
                symbol: "<date_axis_mismatch>".to_string(),
                full_val: full_dates_le.len() as f64,
                trunc_val: trunc_dates_le.len() as f64,
                abs_diff: f64::INFINITY,
            }),
        };
    }

    if !trunc_dates_le.contains(&trunc_iso) {
        return DetailedMatrixCompare {
            max_abs_diff: f64::INFINITY,
            n_dates: 0,
            n_symbols: 0,
            first_violation: Some(TruncationViolation {
                trunc_date: trunc_iso.to_string(),
                key: key.to_string(),
                trade_date: trunc_iso.to_string(),
                symbol: "<missing_trunc_date>".to_string(),
                full_val: f64::NAN,
                trunc_val: f64::NAN,
                abs_diff: f64::INFINITY,
            }),
        };
    }

    let cmp = compare_aligned_matrices_detailed(
        full_mat, trunc_mat, start_iso, trunc_iso, false, tol, key,
    );
    if !cmp.max_abs_diff.is_finite() || cmp.n_dates == 0 || cmp.n_symbols == 0 {
        return cmp;
    }

    let trunc_sym_set: BTreeSet<&str> = trunc_mat.symbols.iter().map(String::as_str).collect();
    let full_sym_set: BTreeSet<&str> = full_mat.symbols.iter().map(String::as_str).collect();
    let f_ncols = full_mat.symbols.len();
    for (r, d) in full_mat.dates.iter().enumerate() {
        if d.as_str() > trunc_iso || start_iso.is_some_and(|s| d.as_str() < s) {
            continue;
        }
        let off = r * f_ncols;
        for (c, sym) in full_mat.symbols.iter().enumerate() {
            let v = full_mat.values.get(off + c).copied().unwrap_or(f64::NAN);
            if !trunc_sym_set.contains(sym.as_str()) && !v.is_nan() {
                return DetailedMatrixCompare {
                    max_abs_diff: f64::INFINITY,
                    n_dates: cmp.n_dates,
                    n_symbols: cmp.n_symbols,
                    first_violation: Some(TruncationViolation {
                        trunc_date: trunc_iso.to_string(),
                        key: key.to_string(),
                        trade_date: d.clone(),
                        symbol: sym.clone(),
                        full_val: v,
                        trunc_val: f64::NAN,
                        abs_diff: f64::INFINITY,
                    }),
                };
            }
        }
    }
    let t_ncols = trunc_mat.symbols.len();
    for (r, d) in trunc_mat.dates.iter().enumerate() {
        if d.as_str() > trunc_iso || start_iso.is_some_and(|s| d.as_str() < s) {
            continue;
        }
        let off = r * t_ncols;
        for (c, sym) in trunc_mat.symbols.iter().enumerate() {
            let v = trunc_mat.values.get(off + c).copied().unwrap_or(f64::NAN);
            if !full_sym_set.contains(sym.as_str()) && !v.is_nan() {
                return DetailedMatrixCompare {
                    max_abs_diff: f64::INFINITY,
                    n_dates: cmp.n_dates,
                    n_symbols: cmp.n_symbols,
                    first_violation: Some(TruncationViolation {
                        trunc_date: trunc_iso.to_string(),
                        key: key.to_string(),
                        trade_date: d.clone(),
                        symbol: sym.clone(),
                        full_val: f64::NAN,
                        trunc_val: v,
                        abs_diff: f64::INFINITY,
                    }),
                };
            }
        }
    }

    cmp
}
