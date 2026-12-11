//! Lightweight Clarabel-free heuristic single-book weight construction (ADR-013 Stage 2).
//!
//! Provides deterministic rule-based Top-K equal-weight allocation (with `top_hold`
//! hysteresis, `min_score` floor, and defensive `fallback` sleeve) and cross-sectional
//! rank-centered `+1/-1` dollar-neutral allocation (with AF-121 zero-dispersion guard),
//! strictly acyclic (`heuristic -> error`).

use alfars_core::time::{Date, TradingDate};

use crate::error::FeasibilityError;

/// Configuration for lightweight deterministic heuristic single-book allocation.
#[derive(Debug, Clone, PartialEq)]
pub struct SignalAllocation {
    /// `Some(k)` => long-only equal-weight Top-K; `None` => cross-sectional rank-centered `+1/-1`.
    pub top_k: Option<usize>,
    /// Optional hysteresis retention buffer (`top_hold >= top_k`): retain previously held
    /// eligible non-fallback names ranked `<= top_hold` before filling remaining Top-K slots.
    pub top_hold: Option<usize>,
    /// Periodic rebalance cadence in active sessions (`>= 1`; `1` = every active session).
    pub rebalance_every: usize,
    /// Minimum leading zero-weight rows (always clamped to `>= 1` for 1-session execution lag).
    pub warmup: usize,
    /// Optional strict score floor (`value > floor`) for Top-K eligibility.
    pub min_score: Option<f64>,
    /// Optional defensive symbol receiving unfilled Top-K weight mass (`1.0 - sum_selected`).
    pub fallback: Option<String>,
}

/// Borrowed 2D `(n_dates x n_assets)` signal matrix view for heuristic weight construction.
pub struct SignalMatrixView<'a> {
    pub dates: &'a [TradingDate],
    pub values: &'a [f64],
    pub valid_mask: &'a [bool],
    pub symbols: &'a [String],
}

/// Output of heuristic single-book weight construction.
#[derive(Debug, Clone, PartialEq)]
pub struct HeuristicWeights {
    /// Row-major `n_dates x n_assets` target weights (rows `0..warmup.max(1)` exact `0.0`).
    pub weights: Vec<f64>,
    /// Length-`n_dates` off-cadence / no-signal carry-forward skip mask.
    pub skip_rebalance: Vec<bool>,
}

/// Deterministic FNV-1a + splitmix64 hash over `(date_days, symbol)` used to break exact
/// cross-sectional ties without alphabetical ticker-prefix bias (CR-205).
pub fn tie_break_hash(date_days: u32, symbol: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ u64::from(date_days);
    for &b in symbol.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

/// Convert a 1-session-lagged cross-sectional signal matrix into canonical execution weights
/// and off-cadence skip flags, optionally filtering out unpriceable `(close, exec)` cells.
pub fn signal_to_weights(
    input: &SignalMatrixView<'_>,
    alloc: &SignalAllocation,
    price_filter: Option<(&[f64], &[f64])>,
) -> Result<HeuristicWeights, FeasibilityError> {
    let n_dates = input.dates.len();
    let n_assets = input.symbols.len();
    let cells = n_dates
        .checked_mul(n_assets)
        .ok_or_else(|| FeasibilityError::Declaration {
            reason: "signal_to_weights D*N dimension overflow".into(),
        })?;
    if n_dates < 2
        || n_assets == 0
        || input.values.len() != cells
        || input.valid_mask.len() != cells
    {
        return Err(FeasibilityError::Declaration {
            reason: "signal_to_weights requires >= 2 dates and matching D*N values".into(),
        });
    }
    if let Some((close, exec)) = price_filter
        && (close.len() != cells || exec.len() != cells)
    {
        return Err(FeasibilityError::Declaration {
            reason: "signal_to_weights price_filter slices must match D*N values".into(),
        });
    }
    if alloc.rebalance_every == 0 {
        return Err(FeasibilityError::Declaration {
            reason: "rebalance_every must be >= 1".into(),
        });
    }
    if alloc.top_k == Some(0) {
        return Err(FeasibilityError::Declaration {
            reason: "top_k must be >= 1".into(),
        });
    }
    if let Some(top_hold) = alloc.top_hold {
        let Some(top_k) = alloc.top_k else {
            return Err(FeasibilityError::Declaration {
                reason: "top_hold requires top_k to be specified".into(),
            });
        };
        if top_hold < top_k {
            return Err(FeasibilityError::Declaration {
                reason: format!("top_hold ({top_hold}) must be >= top_k ({top_k})"),
            });
        }
    }
    let fallback_idx = match &alloc.fallback {
        Some(code) => Some(
            input
                .symbols
                .iter()
                .position(|s| s == code.trim())
                .ok_or_else(|| FeasibilityError::Declaration {
                    reason: format!(
                        "fallback symbol {code:?} not found in signal instruments {:?}",
                        input.symbols
                    ),
                })?,
        ),
        None => None,
    };

    let price_ok = |idx: usize| -> bool {
        match price_filter {
            Some((close, exec)) => {
                let c = close.get(idx).copied().unwrap_or(f64::NAN);
                let e = exec.get(idx).copied().unwrap_or(f64::NAN);
                c.is_finite() && c > 0.0 && e.is_finite() && e > 0.0
            }
            None => true,
        }
    };

    let mut out = vec![0.0_f64; cells];
    let mut skip_rebalance = vec![false; n_dates];
    let mut prev_target: Option<Vec<f64>> = None;
    let mut active_day = 0usize;
    let start_t = alloc.warmup.max(1);

    // Rows 0..start_t stay exact zero (1-session lag + declared factor warmup).
    for t in start_t..n_dates {
        let row_off = t * n_assets;
        let has_any = (0..n_assets).any(|i| {
            let idx = row_off + i;
            let valid = input.valid_mask.get(idx).copied().unwrap_or(false);
            let val = input.values.get(idx).copied().unwrap_or(f64::NAN);
            valid && val.is_finite() && price_ok(idx)
        });
        if !has_any {
            if let Some(prev) = &prev_target {
                if let Some(dst) = out.get_mut(row_off..row_off + n_assets) {
                    dst.copy_from_slice(prev);
                }
                if let Some(skip) = skip_rebalance.get_mut(t) {
                    *skip = true;
                }
                active_day += 1;
            }
            continue;
        }
        if let Some(prev) = &prev_target
            && !active_day.is_multiple_of(alloc.rebalance_every)
        {
            if let Some(dst) = out.get_mut(row_off..row_off + n_assets) {
                dst.copy_from_slice(prev);
            }
            if let Some(skip) = skip_rebalance.get_mut(t) {
                *skip = true;
            }
            active_day += 1;
            continue;
        }

        let mut target = vec![0.0_f64; n_assets];
        let date_val =
            input
                .dates
                .get(t)
                .copied()
                .ok_or_else(|| FeasibilityError::Declaration {
                    reason: "backtest date index out of bounds".into(),
                })?;
        let day_days = Date::try_from(date_val)
            .map_err(|_| FeasibilityError::Declaration {
                reason: "backtest date out of civil Date range".into(),
            })?
            .days();

        match alloc.top_k {
            Some(top_k) => {
                let mut candidates: Vec<(f64, usize)> = (0..n_assets)
                    .filter_map(|i| {
                        let idx = row_off + i;
                        let valid = input.valid_mask.get(idx).copied().unwrap_or(false);
                        let v = input.values.get(idx).copied().unwrap_or(f64::NAN);
                        if valid
                            && v.is_finite()
                            && price_ok(idx)
                            && !(alloc.min_score.is_some() && fallback_idx == Some(i))
                            && alloc.min_score.is_none_or(|floor| v > floor)
                        {
                            Some((if v == 0.0 { 0.0 } else { v }, i))
                        } else {
                            None
                        }
                    })
                    .collect();
                candidates.sort_by(|a, b| {
                    let sym_a = input.symbols.get(a.1).map_or("", String::as_str);
                    let sym_b = input.symbols.get(b.1).map_or("", String::as_str);
                    b.0.total_cmp(&a.0).then_with(|| {
                        tie_break_hash(day_days, sym_a)
                            .cmp(&tie_break_hash(day_days, sym_b))
                            .then_with(|| sym_a.cmp(sym_b))
                    })
                });

                let selected: Vec<usize> =
                    if let (Some(top_hold), Some(prev)) = (alloc.top_hold, prev_target.as_ref()) {
                        let mut chosen: Vec<usize> = Vec::with_capacity(top_k);
                        let mut chosen_flag = vec![false; n_assets];
                        // 1) Retain previously held eligible non-fallback names whose 1-based rank <= top_hold.
                        for (rank_zero, &(_, idx)) in candidates.iter().enumerate() {
                            if rank_zero + 1 > top_hold {
                                break;
                            }
                            if Some(idx) == fallback_idx {
                                continue;
                            }
                            if prev.get(idx).copied().unwrap_or(0.0) > 0.0 && chosen.len() < top_k {
                                chosen.push(idx);
                                if let Some(flag) = chosen_flag.get_mut(idx) {
                                    *flag = true;
                                }
                            }
                        }
                        // 2) Fill remaining slots up to top_k from highest-ranked eligible names.
                        for &(_, idx) in &candidates {
                            if chosen.len() >= top_k {
                                break;
                            }
                            if !chosen_flag.get(idx).copied().unwrap_or(true) {
                                chosen.push(idx);
                                if let Some(flag) = chosen_flag.get_mut(idx) {
                                    *flag = true;
                                }
                            }
                        }
                        chosen
                    } else {
                        let take = top_k.min(candidates.len());
                        candidates.iter().take(take).map(|&(_, idx)| idx).collect()
                    };

                let take = selected.len();
                if take > 0 {
                    let slot = if fallback_idx.is_some() {
                        1.0 / (top_k as f64)
                    } else {
                        1.0 / (take as f64)
                    };
                    for idx in selected {
                        if let Some(dst) = target.get_mut(idx) {
                            *dst += slot;
                        }
                    }
                }
                let rem = 1.0 - target.iter().sum::<f64>();
                if rem > 1e-12
                    && let Some(fb) = fallback_idx
                    && let Some(dst) = target.get_mut(fb)
                {
                    *dst += rem;
                }
            }
            None => {
                // Cross-sectional rank-centered +1/-1 dollar-neutral sleeves.
                let mut finite: Vec<(f64, usize)> = (0..n_assets)
                    .filter_map(|i| {
                        let idx = row_off + i;
                        let valid = input.valid_mask.get(idx).copied().unwrap_or(false);
                        let v = input.values.get(idx).copied().unwrap_or(f64::NAN);
                        if valid && v.is_finite() && price_ok(idx) {
                            Some((if v == 0.0 { 0.0 } else { v }, i))
                        } else {
                            None
                        }
                    })
                    .collect();
                let has_dispersion = if finite.len() >= 2 {
                    let mut min_v = f64::INFINITY;
                    let mut max_v = f64::NEG_INFINITY;
                    for &(v, _) in &finite {
                        if v < min_v {
                            min_v = v;
                        }
                        if v > max_v {
                            max_v = v;
                        }
                    }
                    max_v > min_v
                } else {
                    false
                };
                if has_dispersion {
                    finite.sort_by(|a, b| {
                        let sym_a = input.symbols.get(a.1).map_or("", String::as_str);
                        let sym_b = input.symbols.get(b.1).map_or("", String::as_str);
                        a.0.total_cmp(&b.0).then_with(|| {
                            tie_break_hash(day_days, sym_a)
                                .cmp(&tie_break_hash(day_days, sym_b))
                                .then_with(|| sym_a.cmp(sym_b))
                        })
                    });
                    let m = finite.len() as f64;
                    let mid = (m - 1.0) / 2.0;
                    let mut raw = vec![0.0_f64; n_assets];
                    let mut pos_sum = 0.0_f64;
                    let mut neg_sum = 0.0_f64;
                    for (rank, &(_, idx)) in finite.iter().enumerate() {
                        let centered = (rank as f64) - mid;
                        if let Some(slot) = raw.get_mut(idx) {
                            *slot = centered;
                        }
                        if centered > 0.0 {
                            pos_sum += centered;
                        } else if centered < 0.0 {
                            neg_sum += -centered;
                        }
                    }
                    if pos_sum > 0.0 && neg_sum > 0.0 {
                        for (dst, &r) in target.iter_mut().zip(&raw) {
                            if r > 0.0 {
                                *dst = r / pos_sum;
                            } else if r < 0.0 {
                                *dst = r / neg_sum;
                            }
                        }
                    }
                }
                // AF-121: When zero cross-sectional dispersion (`min == max` or `n_finite < 2`),
                // `target` remains exact 0.0 so `out[row]` is flat and `prev_target` resets to zeros.
            }
        }

        if let Some(dst) = out.get_mut(row_off..row_off + n_assets) {
            dst.copy_from_slice(&target);
        }
        prev_target = Some(target);
        active_day += 1;
    }

    Ok(HeuristicWeights {
        weights: out,
        skip_rebalance,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_dates(n: usize) -> Vec<TradingDate> {
        (0..n)
            .map(|i| TradingDate::from_days(20_000 + i as u64))
            .collect()
    }

    #[test]
    fn tie_break_hash_is_deterministic_and_avoids_prefix_bias() {
        let h1 = tie_break_hash(20_001, "000001.SZ");
        let h2 = tie_break_hash(20_001, "000001.SZ");
        let h3 = tie_break_hash(20_002, "000001.SZ");
        let h4 = tie_break_hash(20_001, "600000.SH");
        assert_eq!(h1, h2);
        assert_ne!(h1, h3);
        assert_ne!(h1, h4);
    }

    #[test]
    fn top_k_hysteresis_min_score_fallback_and_cadence() {
        let dates = sample_dates(5);
        let symbols: Vec<String> = ["A", "B", "C", "D", "CASH"]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        // 5 dates x 5 assets:
        // t=0: warmup lag (always exact 0)
        // t=1: scores [0.9, 0.8, 0.7, 0.1, 0.5] -> top_k=2 picks A, B (0.5 each)
        // t=2: scores [0.75, 0.70, 0.85, 0.80, 0.5] -> with top_hold=3:
        //      ranking is C(1), D(2), A(3), B(4); A retained (rank 3 <= 3), C fills slot 2!
        // t=3: scores [0.05, 0.02, 0.80, 0.01, 0.99] -> with min_score=0.5, CASH excluded from competing,
        //      only C qualifies (0.5), unfilled 0.5 goes to fallback CASH!
        // t=4: all invalid -> carries forward t=3 with skip_rebalance[4]=true.
        let values = vec![
            1.0,
            2.0,
            3.0,
            4.0,
            5.0, // t=0
            0.9,
            0.8,
            0.7,
            0.1,
            0.5, // t=1
            0.75,
            0.70,
            0.85,
            0.80,
            0.5, // t=2
            0.05,
            0.02,
            0.80,
            0.01,
            0.99, // t=3
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN, // t=4
        ];
        let valid_mask = vec![
            true, true, true, true, true, // t=0
            true, true, true, true, true, // t=1
            true, true, true, true, true, // t=2
            true, true, true, true, true, // t=3
            false, false, false, false, false, // t=4
        ];
        let alloc = SignalAllocation {
            top_k: Some(2),
            top_hold: Some(3),
            rebalance_every: 1,
            warmup: 0, // clamped to 1
            min_score: Some(0.5),
            fallback: Some("CASH".into()),
        };
        let view = SignalMatrixView {
            dates: &dates,
            values: &values,
            valid_mask: &valid_mask,
            symbols: &symbols,
        };
        let res = signal_to_weights(&view, &alloc, None).unwrap();

        // t=0: exact zero
        assert_eq!(&res.weights[0..5], &[0.0; 5]);
        assert!(!res.skip_rebalance[0]);
        // t=1: A=0.5, B=0.5
        assert_eq!(&res.weights[5..10], &[0.5, 0.5, 0.0, 0.0, 0.0]);
        // t=2: A retained (rank 3 <= top_hold=3), C added (rank 1)
        assert_eq!(&res.weights[10..15], &[0.5, 0.0, 0.5, 0.0, 0.0]);
        // t=3: only C > 0.5 -> C=0.5, CASH=0.5
        assert_eq!(&res.weights[15..20], &[0.0, 0.0, 0.5, 0.0, 0.5]);
        // t=4: carried forward from t=3 with skip_rebalance=true
        assert_eq!(&res.weights[20..25], &[0.0, 0.0, 0.5, 0.0, 0.5]);
        assert!(res.skip_rebalance[4]);

        // Cadence rebalance_every=2 carries t=2 forward from t=1.
        let alloc_cad = SignalAllocation {
            rebalance_every: 2,
            top_hold: None,
            min_score: None,
            fallback: None,
            ..alloc
        };
        let res_cad = signal_to_weights(&view, &alloc_cad, None).unwrap();
        assert!(!res_cad.skip_rebalance[1]);
        assert!(res_cad.skip_rebalance[2]);
        assert_eq!(&res_cad.weights[10..15], &res_cad.weights[5..10]);
        assert!(!res_cad.skip_rebalance[3]);
    }

    #[test]
    fn rank_centered_dollar_neutral_af121_zero_dispersion_and_price_filter() {
        let dates = sample_dates(4);
        let symbols: Vec<String> = ["S1", "S2", "S3", "S4"]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let values = vec![
            0.0, 0.0, 0.0, 0.0, // t=0 (lag)
            1.0, 2.0, 3.0, 4.0, // t=1 (4 distinct -> exact [-0.75, -0.25, +0.25, +0.75])
            5.0, 5.0, 5.0, 5.0, // t=2 (AF-121 constant -> exact zeros)
            1.0, 2.0, 3.0,
            4.0, // t=3 (S4 unpriceable via price_filter -> 3 assets [-1, 0, +1])
        ];
        let valid_mask = vec![true; 16];
        let mut close = vec![10.0; 16];
        let exec = vec![10.0; 16];
        close[3 * 4 + 3] = 0.0; // S4 unpriceable on t=3

        let alloc = SignalAllocation {
            top_k: None,
            top_hold: None,
            rebalance_every: 1,
            warmup: 1,
            min_score: None,
            fallback: None,
        };
        let view = SignalMatrixView {
            dates: &dates,
            values: &values,
            valid_mask: &valid_mask,
            symbols: &symbols,
        };
        let res = signal_to_weights(&view, &alloc, Some((&close, &exec))).unwrap();

        // t=1: exact +1/-1 sleeves
        let r1 = &res.weights[4..8];
        assert!((r1[0] - (-0.75)).abs() < 1e-12);
        assert!((r1[1] - (-0.25)).abs() < 1e-12);
        assert!((r1[2] - 0.25).abs() < 1e-12);
        assert!((r1[3] - 0.75).abs() < 1e-12);
        // t=2: AF-121 zero dispersion -> flat
        assert_eq!(&res.weights[8..12], &[0.0; 4]);
        // t=3: S4 filtered out -> S1=-1.0, S2=0.0, S3=+1.0, S4=0.0
        assert_eq!(&res.weights[12..16], &[-1.0, 0.0, 1.0, 0.0]);
    }

    #[test]
    fn signal_to_weights_rejects_invalid_declarations() {
        let dates = sample_dates(3);
        let symbols = vec!["A".to_string(), "B".to_string()];
        let values = vec![1.0; 6];
        let valid = vec![true; 6];
        let view = SignalMatrixView {
            dates: &dates,
            values: &values,
            valid_mask: &valid,
            symbols: &symbols,
        };
        let base = SignalAllocation {
            top_k: Some(1),
            top_hold: None,
            rebalance_every: 1,
            warmup: 1,
            min_score: None,
            fallback: None,
        };

        assert!(matches!(
            signal_to_weights(
                &view,
                &SignalAllocation {
                    rebalance_every: 0,
                    ..base.clone()
                },
                None
            ),
            Err(FeasibilityError::Declaration { .. })
        ));
        assert!(matches!(
            signal_to_weights(
                &view,
                &SignalAllocation {
                    top_k: Some(0),
                    ..base.clone()
                },
                None
            ),
            Err(FeasibilityError::Declaration { .. })
        ));
        assert!(matches!(
            signal_to_weights(
                &view,
                &SignalAllocation {
                    top_k: None,
                    top_hold: Some(2),
                    ..base.clone()
                },
                None
            ),
            Err(FeasibilityError::Declaration { .. })
        ));
        assert!(matches!(
            signal_to_weights(
                &view,
                &SignalAllocation {
                    top_k: Some(2),
                    top_hold: Some(1),
                    ..base.clone()
                },
                None
            ),
            Err(FeasibilityError::Declaration { .. })
        ));
        assert!(matches!(
            signal_to_weights(
                &view,
                &SignalAllocation {
                    fallback: Some("MISSING".into()),
                    ..base.clone()
                },
                None
            ),
            Err(FeasibilityError::Declaration { .. })
        ));
        assert!(matches!(
            signal_to_weights(&view, &base, Some((&[10.0; 2], &[10.0; 6]))),
            Err(FeasibilityError::Declaration { .. })
        ));
    }
}
