//! Exact KKT Dual-Bisection L1-Turnover Capped-Simplex Portfolio Optimizer (AF-022).
//!
//! Solves the strictly convex quadratic program:
//! ```text
//! min_{lb <= h <= ub, sum(h) = target_sum}
//!     (gamma / 2) * ||h||_2^2  -  alpha^T h  +  lam_tc * ||h - h_prev||_1
//! ```
//! plus optional group concentration caps (via projected dual subgradient ascent with
//! smooth multi-day glidepath relaxation when initial holdings violate the cap by more
//! than `max_turnover_1way`), optional hard 1-way turnover cap (via exact 1D bisection
//! on `lam_tc`), and optional dust cleanup (`min_pos_weight`).

use std::collections::BTreeMap;

use crate::error::FeasibilityError;
use crate::numerics::{BOX_BOUND_TOL, safe_clamp};

/// Parameters for single-section KKT portfolio optimization (`solve_kkt_section`).
#[derive(Debug, Clone, PartialEq)]
pub struct KktSolveParams {
    /// L2 concentration aversion (`gamma / 2 * ||h||_2^2`, strictly > 0).
    pub gamma: f64,
    /// L1 turnover penalty (`lam_tc * ||h - h_prev||_1`, >= 0; creates exact no-trade dead-zone).
    pub lam_tc: f64,
    /// Optional per-group weight upper bound (`sum_{i in g} h_i <= cap`).
    pub max_group_weight: Option<f64>,
    /// Optional hard 1-way turnover cap (`0.5 * ||h - h_prev||_1 <= cap`).
    pub max_turnover_1way: Option<f64>,
    /// Optional dust cleanup threshold (`0 < h_i < min_pos_weight` cleared when `lb_i == 0`).
    pub min_pos_weight: f64,
    /// Target sum of portfolio weights (`sum(h) == target_sum`).
    pub target_sum: f64,
}

impl Default for KktSolveParams {
    fn default() -> Self {
        Self {
            gamma: 10.0,
            lam_tc: 0.45,
            max_group_weight: None,
            max_turnover_1way: None,
            min_pos_weight: 0.0,
            target_sum: 1.0,
        }
    }
}

/// Pre-validated inputs for zero-allocation safeguarded exact-Newton / bisection simplex solve.
struct SimplexProblem<'a> {
    alpha: &'a [f64],
    h_prev: &'a [f64],
    lb: &'a [f64],
    ub_safe: &'a [f64],
    sum_lb: f64,
    sum_ub: f64,
    gamma: f64,
    lam_tc: f64,
    target_sum: f64,
}

/// Inner zero-allocation safeguarded exact-Newton / bisection solver on pre-validated bounds.
///
/// Exploits the fact that `S(nu) = sum_i clamp(prox((alpha_i + nu) / gamma), lb_i, ub_i)`
/// is continuous, monotonically non-decreasing, and piecewise linear with exact slope
/// `S'(nu) = (# of strictly free assets) / gamma`.
/// When `nu_hint` is warm-started from a prior dual-ascent iterate, converges to
/// `|S(nu) - target_sum| <= 1e-13` in 1–4 iterations while guaranteeing global convergence.
#[inline]
fn solve_l1_capped_simplex_into(
    prob: &SimplexProblem<'_>,
    nu_hint: Option<f64>,
    out: &mut [f64],
) -> f64 {
    let SimplexProblem {
        alpha,
        h_prev,
        lb,
        ub_safe,
        sum_lb,
        sum_ub,
        gamma,
        lam_tc,
        target_sum,
    } = *prob;
    let n = alpha.len();
    if n == 0 {
        return 0.0;
    }
    if sum_ub <= target_sum + 1e-12 {
        out.copy_from_slice(ub_safe);
        return 0.0;
    }
    if sum_lb >= target_sum - 1e-12 {
        out.copy_from_slice(lb);
        return 0.0;
    }

    let inv_gamma = 1.0 / gamma;
    let band = lam_tc * inv_gamma;

    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for i in 0..n {
        let lo_i = gamma * lb[i] - alpha[i] - lam_tc;
        let hi_i = gamma * ub_safe[i] - alpha[i] + lam_tc;
        if lo_i < lo {
            lo = lo_i;
        }
        if hi_i > hi {
            hi = hi_i;
        }
    }
    lo -= 1.0;
    hi += 1.0;

    let mut mid = match nu_hint {
        Some(h) if h.is_finite() && h > lo && h < hi => h,
        _ => 0.5 * (lo + hi),
    };
    let mut nu = mid;

    for it in 0..60 {
        let mut s = 0.0_f64;
        let mut active_cnt = 0usize;
        for i in 0..n {
            let x = (alpha[i] + mid) * inv_gamma;
            let hp = h_prev[i];
            let diff = x - hp;
            let (h_raw, is_moving) = if diff > band {
                (x - band, true)
            } else if diff < -band {
                (x + band, true)
            } else {
                (hp, false)
            };
            let l = lb[i];
            let u = ub_safe[i];
            if h_raw <= l {
                s += l;
            } else if h_raw >= u {
                s += u;
            } else {
                s += h_raw;
                if is_moving {
                    active_cnt += 1;
                }
            }
        }

        let err = target_sum - s;
        if err.abs() <= 1e-13 {
            nu = mid;
            break;
        }
        if err > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
        let span = hi - lo;
        if span <= 1e-14 * (1.0 + lo.abs().max(hi.abs())) {
            nu = 0.5 * (lo + hi);
            break;
        }

        // Exact piecewise-linear Newton step whenever slope > 0 and candidate stays strictly inside bracket;
        // periodic bisection guard prevents any pathological flat-zone cycling.
        let mut next_mid = 0.5 * (lo + hi);
        if active_cnt > 0 && (it & 7) != 7 {
            let slope = (active_cnt as f64) * inv_gamma;
            let cand = mid + err / slope;
            let margin = 1e-12 * span;
            if cand > lo + margin && cand < hi - margin {
                next_mid = cand;
            }
        }
        mid = next_mid;
        nu = mid;
    }

    for i in 0..n {
        let x = (alpha[i] + nu) * inv_gamma;
        let hp = h_prev[i];
        let diff = x - hp;
        let h_raw = if diff > band {
            x - band
        } else if diff < -band {
            x + band
        } else {
            hp
        };
        out[i] = safe_clamp(h_raw, lb[i], ub_safe[i]);
    }
    nu
}

/// Exact global optimum of the L1-turnover-penalized box-constrained simplex QP.
///
/// Uses closed-form proximal soft-thresholding around `h_prev` inside safeguarded
/// secant/bisection on the simplex Lagrange multiplier `nu` (O(N), zero inner allocations).
pub fn solve_l1_capped_simplex(
    alpha: &[f64],
    h_prev: &[f64],
    lb: &[f64],
    ub: &[f64],
    gamma: f64,
    lam_tc: f64,
    target_sum: f64,
) -> Result<Vec<f64>, FeasibilityError> {
    let n = alpha.len();
    if h_prev.len() != n || lb.len() != n || ub.len() != n {
        return Err(FeasibilityError::Declaration {
            reason: "solve_l1_capped_simplex: input vector lengths must match".into(),
        });
    }
    if !gamma.is_finite() || gamma <= 0.0 {
        return Err(FeasibilityError::Declaration {
            reason: format!("gamma must be finite > 0, got {gamma}"),
        });
    }
    if !lam_tc.is_finite() || lam_tc < 0.0 {
        return Err(FeasibilityError::Declaration {
            reason: format!("lam_tc must be finite >= 0, got {lam_tc}"),
        });
    }
    if !target_sum.is_finite() {
        return Err(FeasibilityError::Declaration {
            reason: format!("target_sum must be finite, got {target_sum}"),
        });
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut ub_safe = Vec::with_capacity(n);
    let mut sum_lb = 0.0_f64;
    let mut sum_ub = 0.0_f64;
    for i in 0..n {
        if !alpha[i].is_finite()
            || !h_prev[i].is_finite()
            || !lb[i].is_finite()
            || !ub[i].is_finite()
        {
            return Err(FeasibilityError::Declaration {
                reason: format!("solve_l1_capped_simplex: non-finite input at index {i}"),
            });
        }
        if lb[i] > ub[i] + BOX_BOUND_TOL {
            return Err(FeasibilityError::Declaration {
                reason: format!(
                    "Infeasible box bounds: found lb > ub at index {i} (lb={}, ub={})",
                    lb[i], ub[i]
                ),
            });
        }
        let u = ub[i].max(lb[i]);
        ub_safe.push(u);
        sum_lb += lb[i];
        sum_ub += u;
    }

    let mut out = vec![0.0_f64; n];
    let prob = SimplexProblem {
        alpha,
        h_prev,
        lb,
        ub_safe: &ub_safe,
        sum_lb,
        sum_ub,
        gamma,
        lam_tc,
        target_sum,
    };
    solve_l1_capped_simplex_into(&prob, None, &mut out);
    Ok(out)
}

/// Exact KKT L1-turnover + capped-simplex + optional group cap (with smooth glidepath)
/// + optional hard 1-way turnover cap + optional dust cleanup.
///
/// Mirrors `infra.portfolio.kkt_optimizer.solve_opt_v2`.
pub fn solve_kkt_section(
    alpha: &[f64],
    h_prev: &[f64],
    lb: &[f64],
    ub: &[f64],
    group_ids: Option<&[i64]>,
    params: &KktSolveParams,
) -> Result<Vec<f64>, FeasibilityError> {
    let n = alpha.len();
    if h_prev.len() != n || lb.len() != n || ub.len() != n {
        return Err(FeasibilityError::Declaration {
            reason: "solve_kkt_section: input vector lengths must match".into(),
        });
    }
    if let Some(g) = group_ids
        && g.len() != n
    {
        return Err(FeasibilityError::Declaration {
            reason: "solve_kkt_section: group_ids length must match alpha".into(),
        });
    }
    if !params.gamma.is_finite() || params.gamma <= 0.0 {
        return Err(FeasibilityError::Declaration {
            reason: format!("gamma must be finite > 0, got {}", params.gamma),
        });
    }
    if !params.lam_tc.is_finite() || params.lam_tc < 0.0 {
        return Err(FeasibilityError::Declaration {
            reason: format!("lam_tc must be finite >= 0, got {}", params.lam_tc),
        });
    }
    if let Some(cap) = params.max_group_weight
        && (!cap.is_finite() || cap <= 0.0)
    {
        return Err(FeasibilityError::Declaration {
            reason: format!("max_group_weight must be finite > 0, got {cap}"),
        });
    }
    if let Some(to) = params.max_turnover_1way
        && (!to.is_finite() || to < 0.0)
    {
        return Err(FeasibilityError::Declaration {
            reason: format!("max_turnover_1way must be finite >= 0, got {to}"),
        });
    }
    if !params.min_pos_weight.is_finite() || params.min_pos_weight < 0.0 {
        return Err(FeasibilityError::Declaration {
            reason: format!(
                "min_pos_weight must be finite >= 0, got {}",
                params.min_pos_weight
            ),
        });
    }
    if !params.target_sum.is_finite() {
        return Err(FeasibilityError::Declaration {
            reason: format!("target_sum must be finite, got {}", params.target_sum),
        });
    }
    if n == 0 {
        return Ok(Vec::new());
    }

    let mut ub_orig_safe = Vec::with_capacity(n);
    let mut sum_lb_orig = 0.0_f64;
    let mut sum_ub_orig = 0.0_f64;
    let mut all_lb_zero = true;
    let mut all_ub_nonneg = true;
    for i in 0..n {
        if !alpha[i].is_finite()
            || !h_prev[i].is_finite()
            || !lb[i].is_finite()
            || !ub[i].is_finite()
        {
            return Err(FeasibilityError::Declaration {
                reason: format!("solve_kkt_section: non-finite input at index {i}"),
            });
        }
        if lb[i] > ub[i] + BOX_BOUND_TOL {
            return Err(FeasibilityError::Declaration {
                reason: format!(
                    "Infeasible box bounds: found lb > ub at index {i} (lb={}, ub={})",
                    lb[i], ub[i]
                ),
            });
        }
        let u = ub[i].max(lb[i]);
        ub_orig_safe.push(u);
        sum_lb_orig += lb[i];
        sum_ub_orig += u;
        if lb[i].abs() > 1e-12 {
            all_lb_zero = false;
        }
        if u < -1e-12 {
            all_ub_nonneg = false;
        }
    }

    // AF-042: handle long-only all-cash vol-overlay days (`0 <= w_i <= ub_i` and `target_sum == 0`)
    // cleanly without tripping market-neutral solves where `lb[i] < 0` and `target_sum == 0`.
    if params.target_sum.abs() <= 1e-12
        && sum_lb_orig <= 1e-12
        && sum_ub_orig >= -1e-12
        && all_lb_zero
        && all_ub_nonneg
    {
        return Ok(vec![0.0_f64; n]);
    }

    // Compact group indices 0..n_groups
    let (g_pos, n_groups): (Vec<usize>, usize) = if let Some(gids) = group_ids {
        let mut map: BTreeMap<i64, usize> = BTreeMap::new();
        let mut pos = Vec::with_capacity(n);
        for &gid in gids {
            let next_id = map.len();
            let idx = *map.entry(gid).or_insert(next_id);
            pos.push(idx);
        }
        (pos, map.len())
    } else {
        (vec![0usize; n], 1)
    };

    let has_group_cap = group_ids.is_some()
        && params
            .max_group_weight
            .is_some_and(|cap| cap < params.target_sum.max(1.0) - 1e-3);
    let max_ind_weight = params.max_group_weight.unwrap_or(1.0);

    // Deterministic constraint priority glidepath when initial holdings violate
    // `max_group_weight` by more than `max_turnover_1way`.
    let mut eff_ind_cap = vec![max_ind_weight; n_groups];
    if has_group_cap && let Some(max_to) = params.max_turnover_1way {
        let mut init_sums = vec![0.0_f64; n_groups];
        for i in 0..n {
            init_sums[g_pos[i]] += h_prev[i];
        }
        let mut init_excess = vec![0.0_f64; n_groups];
        let mut min_req_ind_to = 0.0_f64;
        for g in 0..n_groups {
            let ex = (init_sums[g] - max_ind_weight).max(0.0);
            init_excess[g] = ex;
            min_req_ind_to += ex;
        }
        if min_req_ind_to > max_to + 1e-6 {
            let mut forced_sum = 0.0_f64;
            for i in 0..n {
                forced_sum += (h_prev[i] - ub_orig_safe[i]).max(0.0) + (lb[i] - h_prev[i]).max(0.0);
            }
            let forced_to = 0.5 * forced_sum;
            let avail_to = (max_to - forced_to).max(0.0);
            let frac_reduce = (avail_to / min_req_ind_to.max(1e-12)).min(1.0);
            for g in 0..n_groups {
                eff_ind_cap[g] = max_ind_weight + (1.0 - frac_reduce) * init_excess[g];
            }
        }
    }

    let solve_with_ind_cap =
        |eff_lam_tc: f64, cur_lb: &[f64], cur_ub: &[f64]| -> Result<Vec<f64>, FeasibilityError> {
            let mut ub_safe = Vec::with_capacity(n);
            let mut sum_lb = 0.0_f64;
            let mut sum_ub = 0.0_f64;
            for i in 0..n {
                if !cur_lb[i].is_finite() || !cur_ub[i].is_finite() {
                    return Err(FeasibilityError::Declaration {
                        reason: format!("solve_kkt_section: non-finite bound at index {i}"),
                    });
                }
                if cur_lb[i] > cur_ub[i] + BOX_BOUND_TOL {
                    return Err(FeasibilityError::Declaration {
                        reason: format!(
                            "Infeasible box bounds: found lb > ub at index {i} (lb={}, ub={})",
                            cur_lb[i], cur_ub[i]
                        ),
                    });
                }
                let u = cur_ub[i].max(cur_lb[i]);
                ub_safe.push(u);
                sum_lb += cur_lb[i];
                sum_ub += u;
            }

            let mut h = vec![0.0_f64; n];
            let base_prob = SimplexProblem {
                alpha,
                h_prev,
                lb: cur_lb,
                ub_safe: &ub_safe,
                sum_lb,
                sum_ub,
                gamma: params.gamma,
                lam_tc: eff_lam_tc,
                target_sum: params.target_sum,
            };
            let mut nu_hint = Some(solve_l1_capped_simplex_into(&base_prob, None, &mut h));
            if !has_group_cap {
                return Ok(h);
            }
            let mut lb_sums = vec![0.0_f64; n_groups];
            let mut ub_sums = vec![0.0_f64; n_groups];
            for i in 0..n {
                lb_sums[g_pos[i]] += cur_lb[i];
                ub_sums[g_pos[i]] += ub_safe[i];
            }
            let cap_total: f64 = (0..n_groups)
                .map(|g| eff_ind_cap[g].max(lb_sums[g]).min(ub_sums[g]))
                .sum();
            if cap_total <= params.target_sum - 1e-6 {
                return Ok(h);
            }

            let mut mu = vec![0.0_f64; n_groups];
            let mut step = (params.gamma * 0.6).max(eff_lam_tc * 0.5);
            let mut best_h = h.clone();
            let mut best_viol = f64::INFINITY;
            let mut prev_viol = f64::INFINITY;
            let mut stall_cnt = 0usize;
            let mut ind_sums = vec![0.0_f64; n_groups];
            let mut adj_alpha = vec![0.0_f64; n];

            for it in 0..60 {
                ind_sums.fill(0.0);
                for i in 0..n {
                    ind_sums[g_pos[i]] += h[i];
                }
                let mut max_viol = f64::NEG_INFINITY;
                for g in 0..n_groups {
                    let v = if lb_sums[g] >= eff_ind_cap[g] - 1e-6 {
                        0.0
                    } else {
                        ind_sums[g] - eff_ind_cap[g]
                    };
                    if v > max_viol {
                        max_viol = v;
                    }
                }
                if max_viol < best_viol {
                    best_viol = max_viol;
                    best_h.clone_from(&h);
                }
                if max_viol <= 1e-4 {
                    return Ok(h);
                }

                if max_viol >= prev_viol - 1e-7 && it > 0 {
                    stall_cnt += 1;
                    if eff_lam_tc > 0.0 && stall_cnt <= 4 && (max_viol - prev_viol).abs() < 1e-9 {
                        step = (step * 1.5).min(params.gamma.max(eff_lam_tc) * 4.0);
                    } else {
                        step *= 0.85;
                    }
                } else {
                    stall_cnt = 0;
                    step *= 0.96;
                }
                prev_viol = max_viol;

                for g in 0..n_groups {
                    let eff_ex = if lb_sums[g] >= eff_ind_cap[g] - 1e-6 {
                        0.0
                    } else {
                        ind_sums[g] - eff_ind_cap[g]
                    };
                    mu[g] = (mu[g] + step * eff_ex).max(0.0);
                }
                for i in 0..n {
                    adj_alpha[i] = alpha[i] - mu[g_pos[i]];
                }
                let adj_prob = SimplexProblem {
                    alpha: &adj_alpha,
                    h_prev,
                    lb: cur_lb,
                    ub_safe: &ub_safe,
                    sum_lb,
                    sum_ub,
                    gamma: params.gamma,
                    lam_tc: eff_lam_tc,
                    target_sum: params.target_sum,
                };
                nu_hint = Some(solve_l1_capped_simplex_into(&adj_prob, nu_hint, &mut h));
            }

            ind_sums.fill(0.0);
            for i in 0..n {
                ind_sums[g_pos[i]] += h[i];
            }
            let final_viol = (0..n_groups)
                .map(|g| {
                    if lb_sums[g] >= eff_ind_cap[g] - 1e-6 {
                        0.0
                    } else {
                        ind_sums[g] - eff_ind_cap[g]
                    }
                })
                .fold(f64::NEG_INFINITY, f64::max);
            Ok(if final_viol < best_viol { h } else { best_h })
        };

    let turnover_1way = |h: &[f64]| -> f64 {
        0.5 * h
            .iter()
            .zip(h_prev)
            .map(|(a, b)| (a - b).abs())
            .sum::<f64>()
    };

    let solve_with_caps_bounds =
        |cur_lb: &[f64], cur_ub: &[f64]| -> Result<Vec<f64>, FeasibilityError> {
            let h_sol = solve_with_ind_cap(params.lam_tc, cur_lb, cur_ub)?;
            let Some(max_to) = params.max_turnover_1way else {
                return Ok(h_sol);
            };
            if turnover_1way(&h_sol) <= max_to + 1e-4 {
                return Ok(h_sol);
            }

            let mut lo_lam = params.lam_tc;
            let alpha_min = alpha.iter().copied().fold(f64::INFINITY, f64::min);
            let alpha_max = alpha.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let alpha_span = (alpha_max - alpha_min).max(0.0);
            let mut hi_lam = (params.lam_tc * 2.0)
                .max(0.05 * params.gamma.max(alpha_span).max(1.0))
                .max(1e-2);
            let mut h_hi = h_sol;
            let mut bracketed = false;
            for _ in 0..30 {
                h_hi = solve_with_ind_cap(hi_lam, cur_lb, cur_ub)?;
                if turnover_1way(&h_hi) <= max_to {
                    bracketed = true;
                    break;
                }
                lo_lam = hi_lam;
                hi_lam *= 2.0;
                if hi_lam > 1e8 {
                    break;
                }
            }
            if !bracketed {
                return Ok(h_hi);
            }

            for _ in 0..20 {
                let mid_lam = 0.5 * (lo_lam + hi_lam);
                let h_mid = solve_with_ind_cap(mid_lam, cur_lb, cur_ub)?;
                if turnover_1way(&h_mid) > max_to {
                    lo_lam = mid_lam;
                } else {
                    hi_lam = mid_lam;
                    h_hi = h_mid;
                }
            }
            Ok(h_hi)
        };

    let mut h = solve_with_caps_bounds(lb, &ub_orig_safe)?;

    // AF-059: Iterative active-set fixed-point dust elimination + discrete turnover-budgeted fallback.
    if params.min_pos_weight > 0.0 && params.target_sum > 1e-9 {
        let group_ctx = if has_group_cap {
            Some((g_pos.as_slice(), eff_ind_cap.as_slice()))
        } else {
            None
        };
        let eff_max_to = params
            .max_turnover_1way
            .map(|cap| cap.max(turnover_1way(&h)));
        let dust_ctx = DustEnforcementContext {
            alpha,
            h_prev,
            orig_lb: lb,
            orig_ub: &ub_orig_safe,
            group_ctx,
            gamma: params.gamma,
            lam_tc: params.lam_tc,
            min_pos_weight: params.min_pos_weight,
            target_sum: params.target_sum,
            max_turnover_1way: eff_max_to,
        };
        h = enforce_min_pos_weight_active_set(h, &dust_ctx, &mut |cur_lb, cur_ub| {
            solve_with_caps_bounds(cur_lb, cur_ub)
        });
    }

    Ok(h)
}

const DUST_ZERO_EPS: f64 = 1e-9;

/// Shared context for iterative active-set minimum-position dust elimination and discrete fallback.
pub(crate) struct DustEnforcementContext<'a> {
    pub(crate) alpha: &'a [f64],
    pub(crate) h_prev: &'a [f64],
    pub(crate) orig_lb: &'a [f64],
    pub(crate) orig_ub: &'a [f64],
    pub(crate) group_ctx: Option<(&'a [usize], &'a [f64])>,
    pub(crate) gamma: f64,
    pub(crate) lam_tc: f64,
    pub(crate) min_pos_weight: f64,
    pub(crate) target_sum: f64,
    pub(crate) max_turnover_1way: Option<f64>,
}

/// Returns true if any non-lower-bound-locked asset has weight in `(1e-9, min_pos_weight - 1e-9)`.
fn has_dust_entries(h: &[f64], orig_lb: &[f64], min_pos_weight: f64) -> bool {
    h.iter().zip(orig_lb).any(|(&w, &l)| {
        w > DUST_ZERO_EPS && w < min_pos_weight - DUST_ZERO_EPS && l < DUST_ZERO_EPS
    })
}

/// Zero out sub-`1e-9` numerical noise on non-locked assets without creating dust.
fn clean_numerical_zero_specks(h: &mut [f64], orig_lb: &[f64], orig_ub: &[f64], target_sum: f64) {
    let mut dropped = 0.0_f64;
    for (hi, &lb_i) in h.iter_mut().zip(orig_lb) {
        if lb_i <= DUST_ZERO_EPS && *hi <= DUST_ZERO_EPS {
            dropped += *hi;
            *hi = 0.0;
        }
    }
    if dropped.abs() > 1e-12 && (h.iter().sum::<f64>() - target_sum).abs() > 1e-12 {
        let diff = target_sum - h.iter().sum::<f64>();
        // Absorb tiny numerical drift into the largest free position.
        let mut best_idx = None;
        let mut best_w = 0.0_f64;
        for (i, (&hi, (&lb_i, &ub_i))) in h.iter().zip(orig_lb.iter().zip(orig_ub)).enumerate() {
            let u_safe = ub_i.max(lb_i);
            if hi > best_w && hi + diff >= lb_i - 1e-12 && hi + diff <= u_safe + 1e-12 {
                best_w = hi;
                best_idx = Some(i);
            }
        }
        if let Some(idx) = best_idx
            && let (Some(h_slot), Some(&lb_i), Some(&ub_i)) =
                (h.get_mut(idx), orig_lb.get(idx), orig_ub.get(idx))
        {
            let u_safe = ub_i.max(lb_i);
            *h_slot = safe_clamp(*h_slot + diff, lb_i, u_safe);
        }
    }
}

/// Iterative active-set fixed-point dust elimination (up to 16 rounds) followed by
/// deterministic discrete worst-alpha turnover-budgeted fallback when needed (AF-059).
pub(crate) fn enforce_min_pos_weight_active_set<F>(
    initial_h: Vec<f64>,
    ctx: &DustEnforcementContext<'_>,
    solve_bounds: &mut F,
) -> Vec<f64>
where
    F: FnMut(&[f64], &[f64]) -> Result<Vec<f64>, FeasibilityError>,
{
    let DustEnforcementContext {
        alpha,
        h_prev,
        orig_lb,
        orig_ub,
        group_ctx,
        min_pos_weight,
        target_sum,
        max_turnover_1way,
        ..
    } = *ctx;
    let n = alpha.len();
    let turnover_1way = |w: &[f64]| -> f64 {
        0.5 * w
            .iter()
            .zip(h_prev)
            .map(|(a, b)| (a - b).abs())
            .sum::<f64>()
    };
    let is_feasible_clean = |w: &[f64]| -> bool {
        if has_dust_entries(w, orig_lb, min_pos_weight) {
            return false;
        }
        if (w.iter().sum::<f64>() - target_sum).abs() > 1e-6 {
            return false;
        }
        if let Some(max_to) = max_turnover_1way
            && turnover_1way(w) > max_to + 1e-4
        {
            return false;
        }
        true
    };

    let mut h = initial_h;
    if is_feasible_clean(&h) {
        clean_numerical_zero_specks(&mut h, orig_lb, orig_ub, target_sum);
        return h;
    }

    let mut lb_cur = orig_lb.to_vec();
    let mut ub_cur: Vec<f64> = orig_lb
        .iter()
        .zip(orig_ub)
        .map(|(&l, &u)| u.max(l))
        .collect();
    let mut sum_lb: f64 = lb_cur.iter().sum();
    let mut sum_ub: f64 = ub_cur.iter().sum();

    let n_groups = group_ctx.map_or(0, |(_, caps)| caps.len());
    let mut group_lb_sums = vec![0.0_f64; n_groups];
    if let Some((g_pos, _)) = group_ctx {
        for i in 0..n {
            group_lb_sums[g_pos[i]] += lb_cur[i];
        }
    }

    for _round in 0..16 {
        if is_feasible_clean(&h) {
            clean_numerical_zero_specks(&mut h, orig_lb, orig_ub, target_sum);
            return h;
        }

        let mut fresh_dust: Vec<usize> = Vec::new();
        let mut incumbent_dust: Vec<usize> = Vec::new();
        let mut changed = false;

        for i in 0..n {
            if h[i] > DUST_ZERO_EPS
                && h[i] < min_pos_weight - DUST_ZERO_EPS
                && orig_lb[i] < DUST_ZERO_EPS
                && lb_cur[i] < DUST_ZERO_EPS
            {
                if ub_cur[i] < min_pos_weight - DUST_ZERO_EPS {
                    // Asset upper bound cannot reach min_pos_weight; must zero if sum_ub permits.
                    let drop = ub_cur[i] - lb_cur[i];
                    if drop > 0.0 && sum_ub - drop >= target_sum - 1e-6 {
                        sum_ub -= drop;
                        ub_cur[i] = lb_cur[i];
                        changed = true;
                    }
                } else if h_prev[i] <= DUST_ZERO_EPS {
                    fresh_dust.push(i);
                } else {
                    incumbent_dust.push(i);
                }
            }
        }

        // 1) Fresh dust entries: block lowest-alpha entries first while preserving enough
        //    top candidates to absorb the existing fresh dust mass in full lots.
        if !fresh_dust.is_empty() {
            fresh_dust.sort_by(|&a, &b| alpha[a].total_cmp(&alpha[b]).then(a.cmp(&b)));
            let fresh_mass: f64 = fresh_dust.iter().map(|&i| h[i]).sum();
            let max_keep = (fresh_mass / min_pos_weight).floor() as usize;
            let n_block = fresh_dust.len().saturating_sub(max_keep).max(1);
            for &i in fresh_dust.iter().take(n_block) {
                let drop = ub_cur[i] - lb_cur[i];
                if drop > 0.0 && sum_ub - drop >= target_sum - 1e-6 {
                    sum_ub -= drop;
                    ub_cur[i] = lb_cur[i];
                    changed = true;
                }
            }
        }

        // 2) Trimmed incumbents: full-exit lowest-alpha dust incumbents when feasible within
        //    sum(ub) and max_turnover_1way; pin higher-alpha dust incumbents at min_pos_weight.
        if !incumbent_dust.is_empty() {
            incumbent_dust.sort_by(|&a, &b| alpha[a].total_cmp(&alpha[b]).then(a.cmp(&b)));
            let mut forced_exit_sell: f64 = (0..n)
                .filter(|&j| ub_cur[j] <= DUST_ZERO_EPS)
                .map(|j| h_prev[j])
                .sum();

            for &i in &incumbent_dust {
                let drop = ub_cur[i] - lb_cur[i];
                let can_exit_sum = sum_ub - drop >= target_sum - 1e-6;
                let can_exit_to = match max_turnover_1way {
                    Some(max_to) => forced_exit_sell + h_prev[i] <= max_to + 1e-6,
                    None => true,
                };
                if drop > 0.0 && can_exit_sum && can_exit_to {
                    sum_ub -= drop;
                    ub_cur[i] = lb_cur[i];
                    forced_exit_sell += h_prev[i];
                    changed = true;
                } else {
                    let pin = min_pos_weight.min(ub_cur[i]).max(lb_cur[i]);
                    let delta_lb = pin - lb_cur[i];
                    let group_ok = match group_ctx {
                        Some((g_pos, caps)) => {
                            group_lb_sums[g_pos[i]] + delta_lb <= caps[g_pos[i]] + 1e-6
                        }
                        None => true,
                    };
                    if delta_lb > DUST_ZERO_EPS
                        && sum_lb + delta_lb <= target_sum + 1e-6
                        && group_ok
                    {
                        lb_cur[i] = pin;
                        sum_lb += delta_lb;
                        if let Some((g_pos, _)) = group_ctx {
                            group_lb_sums[g_pos[i]] += delta_lb;
                        }
                        changed = true;
                    }
                }
            }
        }

        if !changed {
            break;
        }

        match solve_bounds(&lb_cur, &ub_cur) {
            Ok(h_next) => {
                h = h_next;
                if let Some(max_to) = max_turnover_1way
                    && turnover_1way(&h) > max_to + 1e-4
                {
                    break;
                }
            }
            Err(_) => break,
        }
    }

    if is_feasible_clean(&h) {
        clean_numerical_zero_specks(&mut h, orig_lb, orig_ub, target_sum);
        return h;
    }

    // Deterministic discrete worst-alpha turnover-budgeted fallback (anti-cash-death-spiral).
    let mut w = discrete_dust_free_fallback(ctx);
    clean_numerical_zero_specks(&mut w, orig_lb, orig_ub, target_sum);
    w
}

/// Deterministic discrete worst-alpha turnover-budgeted allocator that guarantees
/// zero dust (`w[i] == 0 || w[i] >= min_pos_weight` for non-locked assets),
/// `sum(w) == target_sum` whenever feasible, and `turnover_1way(w) <= max_to + 1e-6`.
pub(crate) fn discrete_dust_free_fallback(ctx: &DustEnforcementContext<'_>) -> Vec<f64> {
    let DustEnforcementContext {
        alpha,
        h_prev,
        orig_lb: lb,
        orig_ub: ub,
        group_ctx,
        gamma,
        lam_tc,
        min_pos_weight: min_w,
        target_sum,
        max_turnover_1way,
    } = *ctx;
    let n = alpha.len();
    let eps = DUST_ZERO_EPS;
    let new_lot_eps = 0.5 * eps;
    // Defensively relax any tiny floating-point box-bound inversion (`lb[i] > ub[i]`)
    // so every bound operation maintains `lb[i] <= ub[i]`.
    let ub_safe: Vec<f64> = lb.iter().zip(ub).map(|(&l, &u)| u.max(l)).collect();
    let ub = ub_safe.as_slice();

    // Step 0: Start from h_prev clamped to [lb, ub] (forced exits ub == 0 applied immediately).
    let mut w = vec![0.0_f64; n];
    for i in 0..n {
        let mut wi = safe_clamp(h_prev[i], lb[i], ub[i]);
        if wi <= eps && lb[i] <= eps {
            wi = 0.0;
        }
        w[i] = wi;
    }

    let n_groups = group_ctx.map_or(0, |(_, caps)| caps.len());
    let mut group_sums = vec![0.0_f64; n_groups];
    if let Some((g_pos, _)) = group_ctx {
        for i in 0..n {
            group_sums[g_pos[i]] += w[i];
        }
    }

    let mut cur_sum: f64 = w.iter().sum();
    let mut cur_l1: f64 = (0..n).map(|i| (w[i] - h_prev[i]).abs()).sum();

    let set_w = |idx: usize,
                 new_val: f64,
                 w: &mut [f64],
                 cur_sum: &mut f64,
                 cur_l1: &mut f64,
                 group_sums: &mut [f64]| {
        let old = w[idx];
        let nv = if new_val <= eps && lb[idx] <= eps {
            0.0
        } else {
            safe_clamp(new_val, lb[idx], ub[idx])
        };
        *cur_sum += nv - old;
        *cur_l1 += (nv - h_prev[idx]).abs() - (old - h_prev[idx]).abs();
        if let Some((g_pos, _)) = group_ctx {
            group_sums[g_pos[idx]] += nv - old;
        }
        w[idx] = nv;
    };

    let max_add_for = |idx: usize, w: &[f64], group_sums: &[f64]| -> f64 {
        let box_cap = (ub[idx] - w[idx]).max(0.0);
        match group_ctx {
            Some((g_pos, caps)) => {
                let g = g_pos[idx];
                box_cap.min((caps[g] - group_sums[g]).max(0.0))
            }
            None => box_cap,
        }
    };

    // Step 1: Clean pre-existing incumbent dust (0 < w[i] < min_w with lb[i] == 0).
    let mut dust_idxs: Vec<usize> = (0..n)
        .filter(|&i| w[i] > eps && w[i] < min_w - eps && lb[i] <= eps)
        .collect();
    // First clear any dust whose ub cannot even reach min_w.
    for &i in &dust_idxs {
        if ub[i] < min_w - eps {
            set_w(i, 0.0, &mut w, &mut cur_sum, &mut cur_l1, &mut group_sums);
        }
    }
    dust_idxs.retain(|&i| w[i] > eps && w[i] < min_w - eps && lb[i] <= eps);
    // Sort highest alpha first for top-up if in deficit; lowest alpha first for exit otherwise.
    dust_idxs.sort_by(|&a, &b| alpha[b].total_cmp(&alpha[a]).then(a.cmp(&b)));
    for &i in &dust_idxs {
        let need = min_w - w[i];
        let headroom = max_add_for(i, &w, &group_sums);
        if cur_sum < target_sum - eps && headroom >= need - eps {
            set_w(i, min_w, &mut w, &mut cur_sum, &mut cur_l1, &mut group_sums);
        } else {
            set_w(i, 0.0, &mut w, &mut cur_sum, &mut cur_l1, &mut group_sums);
        }
    }

    // Step 2a & 2b: Reconcile sum(w) == target_sum without creating dust.
    for _reconcile in 0..(4 * n + 32) {
        let deficit = target_sum - cur_sum;
        if deficit > eps {
            // Find highest-alpha eligible buyer.
            let mut best_buy: Option<(usize, f64)> = None;
            for i in 0..n {
                let add_cap = max_add_for(i, &w, &group_sums);
                if add_cap <= eps {
                    continue;
                }
                let is_active = w[i] >= min_w - eps || lb[i] > eps;
                let eligible = if is_active {
                    true
                } else {
                    add_cap >= min_w - eps && deficit >= min_w - eps
                };
                if !eligible {
                    continue;
                }
                let take = if is_active {
                    deficit.min(add_cap)
                } else {
                    let mut t = deficit.min(add_cap);
                    // Avoid leaving a sub-min_w remainder when splitting across two new lots is possible.
                    let rem = deficit - t;
                    if rem > eps && rem < min_w - eps && deficit >= 2.0 * min_w - eps {
                        t = (deficit - min_w).min(add_cap);
                    }
                    t
                };
                if take <= eps {
                    continue;
                }
                if best_buy
                    .is_none_or(|(bi, _)| alpha[i].total_cmp(&alpha[bi]).then(bi.cmp(&i)).is_gt())
                {
                    best_buy = Some((i, take));
                }
            }

            if let Some((bi, take)) = best_buy {
                set_w(
                    bi,
                    w[bi] + take,
                    &mut w,
                    &mut cur_sum,
                    &mut cur_l1,
                    &mut group_sums,
                );
                continue;
            }

            // Sub-min_w deficit when all existing holdings are capped: borrow (min_w - deficit)
            // from lowest-alpha existing holdings with headroom above min_w to open a full lot.
            if deficit < min_w - eps {
                let mut best_new: Option<usize> = None;
                for i in 0..n {
                    if w[i] <= eps
                        && lb[i] <= eps
                        && max_add_for(i, &w, &group_sums) >= min_w - eps
                        && best_new.is_none_or(|bi| {
                            alpha[i].total_cmp(&alpha[bi]).then(bi.cmp(&i)).is_gt()
                        })
                    {
                        best_new = Some(i);
                    }
                }
                if let Some(bi) = best_new {
                    let mut donors: Vec<usize> = (0..n)
                        .filter(|&d| d != bi && w[d] > min_w.max(lb[d]) + eps)
                        .collect();
                    donors.sort_by(|&a, &b| alpha[a].total_cmp(&alpha[b]).then(a.cmp(&b)));
                    let need = min_w - deficit;
                    let avail: f64 = donors.iter().map(|&d| w[d] - min_w.max(lb[d])).sum();
                    if avail >= need - eps {
                        let mut rem = need;
                        for d in donors {
                            if rem <= eps {
                                break;
                            }
                            let give = rem.min(w[d] - min_w.max(lb[d]));
                            set_w(
                                d,
                                w[d] - give,
                                &mut w,
                                &mut cur_sum,
                                &mut cur_l1,
                                &mut group_sums,
                            );
                            rem -= give;
                        }
                        set_w(
                            bi,
                            min_w,
                            &mut w,
                            &mut cur_sum,
                            &mut cur_l1,
                            &mut group_sums,
                        );
                        continue;
                    }
                }
            }
            break;
        }

        let excess = cur_sum - target_sum;
        if excess > eps {
            // Trim or exit lowest-alpha reducible holding.
            let mut reducible: Vec<usize> = (0..n).filter(|&i| w[i] > lb[i] + eps).collect();
            if reducible.is_empty() {
                break;
            }
            reducible.sort_by(|&a, &b| alpha[a].total_cmp(&alpha[b]).then(a.cmp(&b)));
            let s = reducible[0];
            let new_w = if lb[s] > eps {
                (w[s] - excess).max(lb[s])
            } else if w[s] - excess >= min_w - eps {
                w[s] - excess
            } else if w[s] <= excess + eps {
                0.0
            } else if w[s] > min_w + eps {
                min_w
            } else {
                // Holding sits at min_w and excess < min_w: exit fully so deficit is redeployed cleanly.
                0.0
            };
            set_w(s, new_w, &mut w, &mut cur_sum, &mut cur_l1, &mut group_sums);
            continue;
        }

        break;
    }

    // Step 2c: Turnover-budgeted alpha-improving discrete swaps while preserving sum(w) == target_sum.
    let max_l1 = max_turnover_1way.map_or(f64::INFINITY, |m| 2.0 * m);
    let max_swaps = 4 * n + 64;

    for _swap_iter in 0..max_swaps {
        if (cur_sum - target_sum).abs() > 1e-5 {
            break;
        }
        let budget_l1 = (max_l1 - cur_l1).max(0.0);

        // Candidate sellers: holdings with w[s] > lb[s] + eps, ordered by lowest marginal utility.
        let mut sellers: Vec<usize> = (0..n).filter(|&i| w[i] > lb[i] + eps).collect();
        if sellers.is_empty() {
            break;
        }
        sellers.sort_by(|&a, &b| {
            let ma = alpha[a] - gamma * w[a];
            let mb = alpha[b] - gamma * w[b];
            ma.total_cmp(&mb).then(a.cmp(&b))
        });
        if sellers.len() > 64 {
            sellers.truncate(64);
        }

        // Candidate buyers: assets with headroom, ordered by highest marginal utility.
        let mut buyers: Vec<usize> = (0..n)
            .filter(|&i| {
                let cap = (ub[i] - w[i]).max(0.0);
                cap > eps && (w[i] >= min_w - eps || lb[i] > eps || cap >= min_w - eps)
            })
            .collect();
        if buyers.is_empty() {
            break;
        }
        buyers.sort_by(|&a, &b| {
            let ma = alpha[a] - gamma * w[a];
            let mb = alpha[b] - gamma * w[b];
            mb.total_cmp(&ma).then(a.cmp(&b))
        });
        if buyers.len() > 64 {
            buyers.truncate(64);
        }

        // Evaluate pairwise swaps (partial trim or full exit).
        let mut best_delta_obj = -1e-9_f64;
        let mut best_move: Option<(usize, usize, f64)> = None;

        let eval_pair_obj = |s: usize, b: usize, amt: f64, w: &[f64]| -> f64 {
            let ws_new = w[s] - amt;
            let wb_new = w[b] + amt;
            let dq =
                0.5 * gamma * ((ws_new * ws_new - w[s] * w[s]) + (wb_new * wb_new - w[b] * w[b]));
            let da = -(alpha[b] - alpha[s]) * amt;
            let dl1 = ((ws_new - h_prev[s]).abs() - (w[s] - h_prev[s]).abs())
                + ((wb_new - h_prev[b]).abs() - (w[b] - h_prev[b]).abs());
            dq + da + lam_tc * dl1
        };

        for &s in &sellers {
            let a_s = (w[s] - h_prev[s]).max(0.0);
            let trim_max = (w[s] - min_w.max(lb[s])).max(0.0);
            let can_full_exit = lb[s] <= eps && w[s] > eps;

            for &b in &buyers {
                if s == b {
                    continue;
                }
                let same_group = group_ctx.is_some_and(|(g_pos, _)| g_pos[s] == g_pos[b]);
                let b_cap = if same_group {
                    (ub[b] - w[b]).max(0.0)
                } else {
                    max_add_for(b, &w, &group_sums)
                };
                if b_cap <= eps {
                    continue;
                }
                let b_is_new = w[b] <= eps && lb[b] <= eps;
                if b_is_new && b_cap < min_w - new_lot_eps {
                    continue;
                }
                let a_b = (h_prev[b] - w[b]).max(0.0);
                let amt_to_cap = if max_l1.is_finite() {
                    0.5 * budget_l1 + a_s + a_b
                } else {
                    f64::INFINITY
                };

                // Option A: Partial trim of s (stays >= min_w.max(lb[s])).
                if trim_max > eps {
                    let amt_hi = trim_max.min(b_cap).min(amt_to_cap);
                    let amt_lo = if b_is_new { min_w } else { 0.0 };
                    let amt_tol = if b_is_new { new_lot_eps } else { eps };
                    if amt_hi >= amt_lo - amt_tol && amt_hi > 1e-7 {
                        let eff_lo = amt_lo.min(amt_hi);
                        let cand_amt = if gamma > 1e-12 {
                            // Exact unconstrained optimum along the move direction.
                            let eff_tc = if a_s > 0.0 && a_b > 0.0 {
                                -2.0 * lam_tc
                            } else if a_s > 0.0 || a_b > 0.0 {
                                0.0
                            } else {
                                2.0 * lam_tc
                            };
                            let opt =
                                ((alpha[b] - alpha[s] - eff_tc) / gamma - (w[b] - w[s])) * 0.5;
                            safe_clamp(opt, eff_lo, amt_hi)
                        } else {
                            amt_hi
                        };
                        for amt in [cand_amt, amt_hi] {
                            if amt >= amt_lo - amt_tol && amt > 1e-7 && amt <= amt_hi + eps {
                                let d_obj = eval_pair_obj(s, b, amt, &w);
                                if d_obj < best_delta_obj {
                                    best_delta_obj = d_obj;
                                    best_move = Some((s, b, amt));
                                }
                            }
                        }
                    }
                }

                // Option B: Full exit of s into b.
                if can_full_exit {
                    let amt = w[s];
                    if amt <= b_cap + eps
                        && amt <= amt_to_cap + 1e-9
                        && (!b_is_new || amt >= min_w - new_lot_eps)
                    {
                        let d_obj = eval_pair_obj(s, b, amt, &w);
                        if d_obj < best_delta_obj {
                            best_delta_obj = d_obj;
                            best_move = Some((s, b, amt));
                        }
                    }
                }
            }
        }

        if let Some((s, b, amt)) = best_move {
            let new_ws = if (w[s] - amt).abs() <= eps && lb[s] <= eps {
                0.0
            } else {
                w[s] - amt
            };
            let actual_sold = w[s] - new_ws;
            set_w(
                s,
                new_ws,
                &mut w,
                &mut cur_sum,
                &mut cur_l1,
                &mut group_sums,
            );
            set_w(
                b,
                w[b] + actual_sold,
                &mut w,
                &mut cur_sum,
                &mut cur_l1,
                &mut group_sums,
            );
            continue;
        }

        // Option C: 1-seller full exit split across multiple top buyers (e.g. w[s] > single b_cap).
        let mut applied_multi = false;
        for &s in sellers.iter().take(16) {
            if lb[s] > eps || w[s] <= eps {
                continue;
            }
            let sell_amt = w[s];
            let dl1_s = (0.0 - h_prev[s]).abs() - (w[s] - h_prev[s]).abs();
            // Simulate greedy allocation of sell_amt across buyers.
            let mut rem = sell_amt;
            let mut allocs: Vec<(usize, f64)> = Vec::new();
            let mut dl1_buys = 0.0_f64;
            let mut d_obj =
                0.5 * gamma * (0.0 - w[s] * w[s]) + alpha[s] * sell_amt + lam_tc * dl1_s;
            let mut g_tmp = group_sums.clone();
            if let Some((g_pos, _)) = group_ctx {
                g_tmp[g_pos[s]] -= sell_amt;
            }
            for &b in &buyers {
                if rem <= eps {
                    break;
                }
                if b == s {
                    continue;
                }
                let cap = max_add_for(b, &w, &g_tmp);
                let b_is_new = w[b] <= eps && lb[b] <= eps;
                if cap <= eps
                    || (b_is_new && (cap < min_w - new_lot_eps || rem < min_w - new_lot_eps))
                {
                    continue;
                }
                let mut take = rem.min(cap);
                let left = rem - take;
                if left > eps && left < min_w - eps && rem >= 2.0 * min_w - eps && !b_is_new {
                    take = (rem - min_w).max(0.0).min(cap);
                } else if b_is_new && left > eps && left < min_w - eps {
                    if rem - min_w >= min_w - new_lot_eps {
                        take = (rem - min_w).min(cap);
                    } else if cap < rem - eps {
                        continue;
                    }
                }
                if take <= eps || (b_is_new && take < min_w - new_lot_eps) {
                    continue;
                }
                let wb_new = w[b] + take;
                let dl1_b = (wb_new - h_prev[b]).abs() - (w[b] - h_prev[b]).abs();
                dl1_buys += dl1_b;
                d_obj += 0.5 * gamma * (wb_new * wb_new - w[b] * w[b]) - alpha[b] * take
                    + lam_tc * dl1_b;
                if let Some((g_pos, _)) = group_ctx {
                    g_tmp[g_pos[b]] += take;
                }
                allocs.push((b, take));
                rem -= take;
            }
            if rem <= 1e-7 && dl1_s + dl1_buys <= budget_l1 + 1e-6 && d_obj < -1e-9 {
                set_w(s, 0.0, &mut w, &mut cur_sum, &mut cur_l1, &mut group_sums);
                for (b, take) in allocs {
                    set_w(
                        b,
                        w[b] + take,
                        &mut w,
                        &mut cur_sum,
                        &mut cur_l1,
                        &mut group_sums,
                    );
                }
                applied_multi = true;
                break;
            }
        }

        if !applied_multi {
            break;
        }
    }

    w
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kkt_stationarity_and_complementarity() {
        let n = 60;
        let mut state = 2026u64;
        let mut next_f = || -> f64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64)
        };
        let alpha: Vec<f64> = (0..n).map(|_| (next_f() - 0.5) * 4.0).collect();
        let raw_hp: Vec<f64> = (0..n).map(|_| next_f() + 0.1).collect();
        let hp_sum: f64 = raw_hp.iter().sum();
        let h_prev: Vec<f64> = raw_hp.iter().map(|v| v / hp_sum).collect();
        let lb = vec![0.0; n];
        let ub = vec![0.05; n];
        let gamma = 10.0;
        let lam_tc = 0.45;

        let h = solve_l1_capped_simplex(&alpha, &h_prev, &lb, &ub, gamma, lam_tc, 1.0).unwrap();
        assert!((h.iter().sum::<f64>() - 1.0).abs() < 1e-11);
        for i in 0..n {
            assert!(h[i] >= lb[i] - 1e-12 && h[i] <= ub[i] + 1e-12);
        }

        let mut nus = Vec::new();
        for i in 0..n {
            if h[i] > lb[i] + 1e-8 && h[i] < ub[i] - 1e-8 {
                if h[i] > h_prev[i] + 1e-8 {
                    nus.push(gamma * h[i] - alpha[i] + lam_tc);
                } else if h[i] < h_prev[i] - 1e-8 {
                    nus.push(gamma * h[i] - alpha[i] - lam_tc);
                }
            }
        }
        assert!(!nus.is_empty());
        let nu = nus[0];
        for v in &nus {
            assert!((v - nu).abs() < 1e-7);
        }
        for i in 0..n {
            let grad = gamma * h[i] - alpha[i] - nu;
            if (h[i] - h_prev[i]).abs() <= 1e-8 && h[i] > lb[i] + 1e-8 && h[i] < ub[i] - 1e-8 {
                assert!(grad.abs() <= lam_tc + 1e-7);
            }
            if h[i] <= lb[i] + 1e-8 {
                let g_max = if h[i] < h_prev[i] - 1e-8 { -1.0 } else { 1.0 };
                assert!(grad + lam_tc * g_max >= -1e-7);
            }
            if h[i] >= ub[i] - 1e-8 {
                let g_min = if h[i] > h_prev[i] + 1e-8 { 1.0 } else { -1.0 };
                assert!(grad + lam_tc * g_min <= 1e-7);
            }
        }
    }

    #[test]
    fn kkt_l1_dead_zone_and_edge_cases() {
        let n = 25;
        let h_prev = vec![1.0 / n as f64; n];
        let lb = vec![0.0; n];
        let ub = vec![0.10; n];
        let tiny_alpha: Vec<f64> = (0..n)
            .map(|i| -0.15 + 0.30 * (i as f64 / n as f64))
            .collect();
        let h = solve_l1_capped_simplex(&tiny_alpha, &h_prev, &lb, &ub, 10.0, 0.50, 1.0).unwrap();
        for i in 0..n {
            assert!((h[i] - h_prev[i]).abs() < 1e-12);
        }

        // Box infeasible edge cases
        let h_ub = solve_l1_capped_simplex(
            &[1.0, 2.0, 3.0],
            &[0.2, 0.2, 0.2],
            &[0.0, 0.0, 0.0],
            &[0.2, 0.2, 0.2],
            10.0,
            0.3,
            1.0,
        )
        .unwrap();
        assert_eq!(h_ub, vec![0.2, 0.2, 0.2]);

        let h_lb = solve_l1_capped_simplex(
            &[1.0, 2.0, 3.0],
            &[0.2, 0.2, 0.2],
            &[0.4, 0.4, 0.4],
            &[1.0, 1.0, 1.0],
            10.0,
            0.3,
            1.0,
        )
        .unwrap();
        assert_eq!(h_lb, vec![0.4, 0.4, 0.4]);
    }

    #[test]
    fn kkt_section_joint_group_turnover_glidepath_and_lam0() {
        let n = 50;
        let group_ids: Vec<i64> = (0..n).map(|i| (i / 10) as i64).collect();
        let h_prev = vec![1.0 / n as f64; n];
        let lb = vec![0.0; n];
        let ub = vec![0.05; n];
        let mut alpha: Vec<f64> = (0..n).map(|i| ((i * 7) % 13) as f64 * 0.1 - 0.6).collect();
        for v in &mut alpha[..10] {
            *v += 8.0;
        }
        for v in &mut alpha[10..20] {
            *v += 4.0;
        }

        // 1) lam_tc == 0 with tight turnover cap
        let h0 = solve_kkt_section(
            &alpha,
            &h_prev,
            &lb,
            &ub,
            Some(&group_ids),
            &KktSolveParams {
                gamma: 10.0,
                lam_tc: 0.0,
                max_group_weight: Some(0.20),
                max_turnover_1way: Some(0.05),
                min_pos_weight: 0.0,
                target_sum: 1.0,
            },
        )
        .unwrap();
        let to0: f64 = 0.5
            * h0.iter()
                .zip(&h_prev)
                .map(|(a, b)| (a - b).abs())
                .sum::<f64>();
        assert!(to0 <= 0.05 + 1e-4, "to0={to0}");
        for g in 0..5 {
            let gsum: f64 = (g * 10..(g + 1) * 10).map(|i| h0[i]).sum();
            assert!(gsum <= 0.20 + 5e-4, "group {g} sum={gsum}");
        }

        // 2) Initial h_prev violates group cap by > max_turnover_1way -> smooth glidepath
        let ind_g: Vec<i64> = (0..20).map(|i| (i / 4) as i64).collect();
        let mut hp_g = vec![0.0; 20];
        hp_g[..8].fill(0.125);
        let h_g = solve_kkt_section(
            &[0.0; 20],
            &hp_g,
            &[0.0; 20],
            &[0.20; 20],
            Some(&ind_g),
            &KktSolveParams {
                gamma: 10.0,
                lam_tc: 0.45,
                max_group_weight: Some(0.20),
                max_turnover_1way: Some(0.15),
                min_pos_weight: 0.0,
                target_sum: 1.0,
            },
        )
        .unwrap();
        let to_g: f64 = 0.5
            * h_g
                .iter()
                .zip(&hp_g)
                .map(|(a, b)| (a - b).abs())
                .sum::<f64>();
        assert!(to_g <= 0.15 + 1e-4, "to_g={to_g}");
        assert!(h_g[0..4].iter().sum::<f64>() <= 0.425 + 1e-3);
        assert!(h_g[4..8].iter().sum::<f64>() <= 0.425 + 1e-3);
    }

    #[test]
    fn kkt_af059_25_asset_10_day_signal_flip_zero_dust_and_turnover_bound() {
        let n = 25;
        let lb = vec![0.0; n];
        let ub = vec![0.08; n];
        let mut h_prev = vec![1.0 / (n as f64); n];

        let mut state = 0xAF059u64;
        let mut next_f = || -> f64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64)
        };

        for day in 0..10 {
            // Alternating strong signal flips across days to stress turnover bisection + dust cleanup.
            let alpha: Vec<f64> = (0..n)
                .map(|i| {
                    let base = if (i + day) % 2 == 0 { 1.8 } else { -1.5 };
                    let ramp = ((i as f64) - 12.0) * if day % 2 == 0 { 0.18 } else { -0.18 };
                    base + ramp + (next_f() - 0.5) * 0.4
                })
                .collect();

            let h = solve_kkt_section(
                &alpha,
                &h_prev,
                &lb,
                &ub,
                None,
                &KktSolveParams {
                    gamma: 4.0,
                    lam_tc: 0.2,
                    max_group_weight: None,
                    max_turnover_1way: Some(0.20),
                    min_pos_weight: 0.04,
                    target_sum: 1.0,
                },
            )
            .unwrap();

            let sum_w: f64 = h.iter().sum();
            assert!(
                (sum_w - 1.0).abs() <= 1e-4,
                "day {day}: sum_w={sum_w} drifted from 1.0"
            );
            let to_1way: f64 = 0.5
                * h.iter()
                    .zip(&h_prev)
                    .map(|(a, b)| (a - b).abs())
                    .sum::<f64>();
            assert!(
                to_1way <= 0.20 + 1e-4,
                "day {day}: to_1way={to_1way} exceeded 0.20"
            );
            let mut min_nz = f64::INFINITY;
            for (i, &w) in h.iter().enumerate() {
                assert!(
                    (-1e-9..=0.08 + 1e-6).contains(&w),
                    "day {day} asset {i}: w={w}"
                );
                if w > 1e-9 {
                    min_nz = min_nz.min(w);
                }
            }
            assert!(
                min_nz >= 0.04 - 1e-6,
                "day {day}: dust detected! min_nz={min_nz}, weights={h:?}"
            );
            h_prev = h;
        }
    }

    #[test]
    fn kkt_af042_target_sum_zero_and_half_vol_overlay() {
        let n = 25;
        let alpha: Vec<f64> = (0..n).map(|i| (i as f64 - 12.0) * 0.2).collect();
        let h_prev = vec![1.0 / (n as f64); n];
        let lb = vec![0.0; n];
        let ub = vec![0.08; n];

        // All-cash day (target_sum == 0.0) must cleanly return all zeros.
        let h_cash = solve_kkt_section(
            &alpha,
            &h_prev,
            &lb,
            &ub,
            None,
            &KktSolveParams {
                gamma: 4.0,
                lam_tc: 0.2,
                max_group_weight: None,
                max_turnover_1way: Some(0.20),
                min_pos_weight: 0.04,
                target_sum: 0.0,
            },
        )
        .unwrap();
        assert_eq!(h_cash, vec![0.0; n]);

        // Partial exposure day (target_sum == 0.5) with min_pos_weight = 0.04.
        let h_half = solve_kkt_section(
            &alpha,
            &h_prev,
            &lb,
            &ub,
            None,
            &KktSolveParams {
                gamma: 4.0,
                lam_tc: 0.2,
                max_group_weight: None,
                max_turnover_1way: Some(0.30),
                min_pos_weight: 0.04,
                target_sum: 0.5,
            },
        )
        .unwrap();
        let sum_half: f64 = h_half.iter().sum();
        assert!((sum_half - 0.5).abs() <= 1e-4, "sum_half={sum_half}");
        let min_nz = h_half
            .iter()
            .copied()
            .filter(|&w| w > 1e-9)
            .fold(f64::INFINITY, f64::min);
        assert!(min_nz >= 0.04 - 1e-6, "min_nz={min_nz}");
    }

    #[test]
    fn discrete_fallback_af091_boundary_ub_trim_and_inverted_bounds_no_panic() {
        let n = 50;
        let min_w = 0.025;
        let target_sum = 1.0;

        // Case A: Option A hits `amt_lo = 0.025 > amt_hi = 0.02499999999999966` via `ub[b]`.
        let lb_a = vec![0.0; n];
        let mut ub_a = vec![0.08; n];
        for u in ub_a.iter_mut().take(35).skip(20) {
            *u = min_w - 3.4e-16;
        }
        for u in ub_a.iter_mut().take(50).skip(35) {
            *u = min_w - 1e-15;
        }
        let mut h_prev_a = vec![0.0; n];
        for w in h_prev_a.iter_mut().take(20) {
            *w = 0.05;
        }
        let alpha_a: Vec<f64> = (0..n)
            .map(|i| {
                if i < 20 {
                    -2.0 - 0.01 * (i as f64)
                } else {
                    3.0 + 0.01 * ((n - i) as f64)
                }
            })
            .collect();

        let ctx_a = DustEnforcementContext {
            alpha: &alpha_a,
            h_prev: &h_prev_a,
            orig_lb: &lb_a,
            orig_ub: &ub_a,
            group_ctx: None,
            gamma: 12.0,
            lam_tc: 0.05,
            min_pos_weight: min_w,
            target_sum,
            max_turnover_1way: Some(0.35),
        };
        let w_a1 = discrete_dust_free_fallback(&ctx_a);
        let w_a2 = discrete_dust_free_fallback(&ctx_a);
        assert_eq!(w_a1, w_a2, "fallback Case A must be deterministic");
        let sum_a: f64 = w_a1.iter().sum();
        assert!((sum_a - target_sum).abs() <= 1e-6, "Case A sum={sum_a}");
        let to_a: f64 = 0.5
            * w_a1
                .iter()
                .zip(&h_prev_a)
                .map(|(a, b)| (a - b).abs())
                .sum::<f64>();
        assert!(to_a <= 0.35 + 1e-6, "Case A to={to_a}");
        for (i, &w) in w_a1.iter().enumerate() {
            assert!(
                w <= 1e-9 || w >= min_w - 1e-9,
                "Case A asset {i} dust w={w}"
            );
        }

        // Case B: Option A hits `amt_lo = 0.025 > amt_hi = 0.025 - 3.4e-16` via `trim_max`.
        let ub_b = vec![0.08; n];
        let mut h_prev_b = vec![0.0; n];
        for w in h_prev_b.iter_mut().take(19) {
            *w = 0.05 - 3.4e-16;
        }
        h_prev_b[19] = 1.0 - 19.0 * (0.05 - 3.4e-16);
        let ctx_b = DustEnforcementContext {
            alpha: &alpha_a,
            h_prev: &h_prev_b,
            orig_lb: &lb_a,
            orig_ub: &ub_b,
            group_ctx: None,
            gamma: 12.0,
            lam_tc: 0.05,
            min_pos_weight: min_w,
            target_sum,
            max_turnover_1way: Some(0.35),
        };
        let w_b = discrete_dust_free_fallback(&ctx_b);
        let sum_b: f64 = w_b.iter().sum();
        assert!((sum_b - target_sum).abs() <= 1e-6, "Case B sum={sum_b}");
        for (i, &w) in w_b.iter().enumerate() {
            assert!(
                w <= 1e-9 || w >= min_w - 1e-9,
                "Case B asset {i} dust w={w}"
            );
        }

        // Case C: Direct inverted `lb[i] = 0.025 > ub[i] = 0.025 - 3.4e-16`.
        let mut lb_c = vec![0.0; n];
        let mut ub_c = vec![0.08; n];
        lb_c[0] = min_w;
        ub_c[0] = min_w - 3.4e-16;
        lb_c[1] = min_w;
        ub_c[1] = min_w - 1e-15;
        let ctx_c = DustEnforcementContext {
            alpha: &alpha_a,
            h_prev: &h_prev_a,
            orig_lb: &lb_c,
            orig_ub: &ub_c,
            group_ctx: None,
            gamma: 12.0,
            lam_tc: 0.05,
            min_pos_weight: min_w,
            target_sum,
            max_turnover_1way: Some(0.35),
        };
        let w_c = discrete_dust_free_fallback(&ctx_c);
        let sum_c: f64 = w_c.iter().sum();
        assert!((sum_c - target_sum).abs() <= 1e-6, "Case C sum={sum_c}");
        for (i, &w) in w_c.iter().enumerate() {
            if lb_c[i] <= 1e-9 {
                assert!(
                    w <= 1e-9 || w >= min_w - 1e-9,
                    "Case C asset {i} dust w={w}"
                );
            }
        }
    }
}
