//! Model output ecological role classification (`Feature` / `AlphaScore` / `DirectWeights`)
//! and fail-closed direct-weight portfolio guardrails (`L2b`).

use serde::{Deserialize, Serialize};

use crate::error::StratError;

const FEAS_TOL: f64 = 1e-11;

fn invalid(detail: impl Into<String>) -> StratError {
    StratError::InvalidRequest {
        detail: detail.into(),
    }
}

/// Ecological slot declaring how a causal model's outputs participate in a quantitative pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelOutputRole {
    /// Causal learned feature fed into downstream factor expressions or models.
    Feature,
    /// Cross-sectional alpha score fed into blending and portfolio optimization (`BookSpec`).
    #[default]
    AlphaScore,
    /// End-to-end portfolio weights bypassing QP optimization after passing [`DirectWeightsGuardrail`].
    DirectWeights,
}

impl ModelOutputRole {
    pub fn parse(raw: &str) -> Result<Self, StratError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "feature" => Ok(Self::Feature),
            "alpha_score" | "alpha" => Ok(Self::AlphaScore),
            "direct_weights" | "weights" => Ok(Self::DirectWeights),
            _ => Err(invalid(format!(
                "unknown ModelOutputRole {raw:?}; expected 'feature', 'alpha_score', or 'direct_weights'"
            ))),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Feature => "feature",
            Self::AlphaScore => "alpha_score",
            Self::DirectWeights => "direct_weights",
        }
    }
}

/// Risk and tradability guardrails enforced on `ModelOutputRole::DirectWeights` predictions
/// before execution (`|w_i| <= max_abs_weight`, `sum |w_i| <= max_gross_exposure`,
/// `lo <= sum w_i <= hi`, optional `long_only`, and PIT `tradable_mask` zeroing).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DirectWeightsGuardrail {
    /// Per-asset absolute weight cap `|w_i| <= c` (`>= 0`).
    pub max_abs_weight: f64,
    /// Portfolio gross exposure cap `sum_i |w_i| <= G` (`>= 0`).
    pub max_gross_exposure: f64,
    /// Inclusive portfolio net exposure bounds `(lo, hi)` requiring `lo <= sum_i w_i <= hi`.
    pub net_exposure_bounds: (f64, f64),
    /// Enforce non-negative weights `w_i >= 0` when `true`.
    pub long_only: bool,
    /// Zero weights wherever `tradable_mask[t, i] == false`.
    pub zero_non_tradable: bool,
    /// Rescale surviving active weights to preserve pre-mask gross exposure before projection.
    pub renormalize_after_mask: bool,
}

impl Default for DirectWeightsGuardrail {
    fn default() -> Self {
        Self {
            max_abs_weight: 0.10,
            max_gross_exposure: 1.0,
            net_exposure_bounds: (-1.0, 1.0),
            long_only: false,
            zero_non_tradable: true,
            renormalize_after_mask: false,
        }
    }
}

impl DirectWeightsGuardrail {
    pub fn validate(&self) -> Result<(), StratError> {
        if !self.max_abs_weight.is_finite() || self.max_abs_weight < 0.0 {
            return Err(invalid(format!(
                "DirectWeightsGuardrail.max_abs_weight must be finite and >= 0 (got {})",
                self.max_abs_weight
            )));
        }
        if !self.max_gross_exposure.is_finite() || self.max_gross_exposure < 0.0 {
            return Err(invalid(format!(
                "DirectWeightsGuardrail.max_gross_exposure must be finite and >= 0 (got {})",
                self.max_gross_exposure
            )));
        }
        let (lo, hi) = self.net_exposure_bounds;
        if !lo.is_finite() || !hi.is_finite() || lo > hi + FEAS_TOL {
            return Err(invalid(format!(
                "DirectWeightsGuardrail.net_exposure_bounds ({lo}, {hi}) must be finite with lo <= hi"
            )));
        }
        if lo > self.max_gross_exposure + FEAS_TOL || hi < -self.max_gross_exposure - FEAS_TOL {
            return Err(invalid(
                "DirectWeightsGuardrail.net_exposure_bounds cannot exceed max_gross_exposure",
            ));
        }
        if self.long_only && hi < -FEAS_TOL {
            return Err(invalid(
                "DirectWeightsGuardrail.long_only=true conflicts with negative net_exposure_bounds upper bound",
            ));
        }
        Ok(())
    }
}

/// Exact Euclidean projection onto `{v in [lo, hi]^k : sum_i v_i = target}` via monotone bisection.
fn project_box_sum(v: &[f64], lo: f64, hi: f64, target: f64) -> Vec<f64> {
    let k = v.len();
    if k == 0 {
        return Vec::new();
    }
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    for &x in v {
        v_min = v_min.min(x);
        v_max = v_max.max(x);
    }
    let mut tau_lo = v_min - hi - 1.0;
    let mut tau_hi = v_max - lo + 1.0;
    let mut tau = 0.5 * (tau_lo + tau_hi);
    for _ in 0..80 {
        let mid = 0.5 * (tau_lo + tau_hi);
        let s: f64 = v.iter().map(|&x| (x - mid).clamp(lo, hi)).sum();
        let err = s - target;
        tau = mid;
        if err.abs() <= 1e-13 {
            break;
        }
        if err > 0.0 {
            tau_lo = mid;
        } else {
            tau_hi = mid;
        }
    }
    v.iter().map(|&x| (x - tau).clamp(lo, hi)).collect()
}

/// Exact Euclidean projection onto `{v in [lo, hi]^k : sum_i |v_i| <= gross}`.
fn project_box_l1(v: &[f64], lo: f64, hi: f64, gross: f64) -> Vec<f64> {
    let clamped: Vec<f64> = v.iter().map(|&x| x.clamp(lo, hi)).collect();
    let cur_gross: f64 = clamped.iter().map(|x| x.abs()).sum();
    if cur_gross <= gross + 1e-13 {
        return clamped;
    }
    if gross <= 0.0 {
        return vec![0.0; v.len()];
    }
    let max_abs = clamped.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    let mut tau_lo = 0.0_f64;
    let mut tau_hi = max_abs;
    let mut tau = 0.5 * max_abs;
    for _ in 0..80 {
        let mid = 0.5 * (tau_lo + tau_hi);
        let g: f64 = clamped
            .iter()
            .map(|&x| {
                let shrunk = x.signum() * (x.abs() - mid).max(0.0);
                shrunk.clamp(lo, hi).abs()
            })
            .sum();
        tau = mid;
        if (g - gross).abs() <= 1e-13 {
            break;
        }
        if g > gross {
            tau_lo = mid;
        } else {
            tau_hi = mid;
        }
    }
    clamped
        .iter()
        .map(|&x| {
            let shrunk = x.signum() * (x.abs() - tau).max(0.0);
            shrunk.clamp(lo, hi)
        })
        .collect()
}

/// Exact Euclidean projection onto `{v in [lo, hi]^k : net_lo <= sum_i v_i <= net_hi}`.
fn project_box_net_slab(v: &[f64], lo: f64, hi: f64, net_lo: f64, net_hi: f64) -> Vec<f64> {
    let clamped: Vec<f64> = v.iter().map(|&x| x.clamp(lo, hi)).collect();
    let s: f64 = clamped.iter().sum();
    if s < net_lo - 1e-13 {
        project_box_sum(v, lo, hi, net_lo)
    } else if s > net_hi + 1e-13 {
        project_box_sum(v, lo, hi, net_hi)
    } else {
        clamped
    }
}

/// Exact coordinate response `w_i(lam, mu) = clamp(S_lam(v_i - mu), lo, hi)`.
#[inline]
fn soft_thresh_clamped(val: f64, lam: f64, mu: f64, lo: f64, hi: f64) -> f64 {
    let shifted = val - mu;
    let shrunk = shifted.signum() * (shifted.abs() - lam).max(0.0);
    shrunk.clamp(lo, hi)
}

/// For fixed `lam >= 0`, solve `sum_i clamp(S_lam(v_i - mu), lo, hi) = target` via monotone bisection.
fn solve_mu_for_lambda(v: &[f64], lam: f64, lo: f64, hi: f64, target: f64) -> Vec<f64> {
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    for &x in v {
        v_min = v_min.min(x);
        v_max = v_max.max(x);
    }
    let mut mu_lo = v_min - hi - lam - 1.0;
    let mut mu_hi = v_max - lo + lam + 1.0;
    let mut mu = 0.5 * (mu_lo + mu_hi);
    for _ in 0..80 {
        let mid = 0.5 * (mu_lo + mu_hi);
        let s: f64 = v
            .iter()
            .map(|&x| soft_thresh_clamped(x, lam, mid, lo, hi))
            .sum();
        let err = s - target;
        mu = mid;
        if err.abs() <= 1e-13 {
            break;
        }
        if err > 0.0 {
            mu_lo = mid;
        } else {
            mu_hi = mid;
        }
    }
    v.iter()
        .map(|&x| soft_thresh_clamped(x, lam, mu, lo, hi))
        .collect()
}

/// Exact Euclidean projection onto `{w in [lo, hi]^k : sum |w_i| <= gross, net_lo <= sum w_i <= net_hi}`
/// via 2-multiplier KKT optimality (`w_i(lam, mu) = clamp(S_lam(v_i - mu), lo, hi)`).
fn project_box_gross_net_exact(
    v: &[f64],
    lo: f64,
    hi: f64,
    gross: f64,
    net_lo: f64,
    net_hi: f64,
) -> Vec<f64> {
    // Case 1: gross constraint inactive at box+net optimum
    let w1 = project_box_net_slab(v, lo, hi, net_lo, net_hi);
    let g1: f64 = w1.iter().map(|x| x.abs()).sum();
    if g1 <= gross + 1e-12 {
        return w1;
    }

    // Case 2: net constraint inactive at box+gross optimum
    let w2 = project_box_l1(v, lo, hi, gross);
    let n2: f64 = w2.iter().sum();
    if n2 >= net_lo - 1e-12 && n2 <= net_hi + 1e-12 {
        return w2;
    }

    // Case 3: both gross == G and net == N* bind simultaneously.
    // Outer monotone bisection on lam >= 0: G(0) = ||w(0)||_1 > G, and for lam > 0.5*(max v - min v)
    // all nonzero coords share the sign of N*, giving G(lam) = |N*| <= G.
    let target_net = if n2 < net_lo { net_lo } else { net_hi };
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    for &x in v {
        v_min = v_min.min(x);
        v_max = v_max.max(x);
    }
    let mut lam_lo = 0.0_f64;
    let mut lam_hi = 0.5 * (v_max - v_min) + (hi - lo) + 1.0;
    for _ in 0..32 {
        let w_hi = solve_mu_for_lambda(v, lam_hi, lo, hi, target_net);
        let g_hi: f64 = w_hi.iter().map(|x| x.abs()).sum();
        if g_hi <= gross + 1e-12 {
            break;
        }
        lam_hi *= 2.0;
    }
    let mut best = solve_mu_for_lambda(v, lam_hi, lo, hi, target_net);
    for _ in 0..80 {
        let mid = 0.5 * (lam_lo + lam_hi);
        let w_mid = solve_mu_for_lambda(v, mid, lo, hi, target_net);
        let g_mid: f64 = w_mid.iter().map(|x| x.abs()).sum();
        best = w_mid;
        if (g_mid - gross).abs() <= 1e-13 {
            break;
        }
        if g_mid > gross {
            lam_lo = mid;
        } else {
            lam_hi = mid;
        }
    }
    best
}

/// Validate and project raw `(n_dates, n_assets)` direct model weights against PIT
/// `tradable_mask` and [`DirectWeightsGuardrail`] constraints.
///
/// Fails closed on shape mismatches, invalid guardrails, non-finite active weights, or
/// infeasible exposure bounds on any date row.
pub fn validate_and_project_direct_weights(
    raw_weights: &[f64],
    tradable_mask: &[bool],
    n_dates: usize,
    n_assets: usize,
    guard: &DirectWeightsGuardrail,
) -> Result<Vec<f64>, StratError> {
    guard.validate()?;
    let cells = n_dates
        .checked_mul(n_assets)
        .ok_or_else(|| invalid("validate_and_project_direct_weights dimensions overflow"))?;
    if raw_weights.len() != cells || tradable_mask.len() != cells {
        return Err(invalid(format!(
            "direct weights/mask length mismatch: weights={}, mask={}, expected={cells}",
            raw_weights.len(),
            tradable_mask.len()
        )));
    }
    let mut out = vec![0.0_f64; cells];
    let lo = if guard.long_only {
        0.0
    } else {
        -guard.max_abs_weight
    };
    let hi = guard.max_abs_weight;
    let (net_lo, net_hi) = guard.net_exposure_bounds;

    for t in 0..n_dates {
        let base = t * n_assets;
        let w_row = &raw_weights[base..base + n_assets];
        let m_row = &tradable_mask[base..base + n_assets];

        let mut active_idx = Vec::with_capacity(n_assets);
        let mut active_vals = Vec::with_capacity(n_assets);
        let mut raw_gross = 0.0_f64;

        for a in 0..n_assets {
            let v = w_row[a];
            if v.is_infinite() {
                return Err(invalid(format!(
                    "direct weight at date {t} asset {a} is infinite ({v})"
                )));
            }
            let is_active = !guard.zero_non_tradable || m_row[a];
            if is_active {
                if !v.is_finite() {
                    return Err(invalid(format!(
                        "active direct weight at date {t} asset {a} is non-finite ({v})"
                    )));
                }
                active_idx.push(a);
                active_vals.push(v);
                raw_gross += v.abs();
            } else if v.is_finite() {
                raw_gross += v.abs();
            }
        }

        let k = active_idx.len();
        let max_achievable_net = ((k as f64) * hi).min(guard.max_gross_exposure);
        let min_achievable_net = ((k as f64) * lo).max(-guard.max_gross_exposure);
        if net_lo > max_achievable_net + 1e-10 || net_hi < min_achievable_net - 1e-10 {
            return Err(invalid(format!(
                "direct weights infeasible on date {t}: active={k} yields net range [{min_achievable_net:.6}, {max_achievable_net:.6}], outside requested [{net_lo:.6}, {net_hi:.6}]"
            )));
        }
        if k == 0 {
            continue;
        }

        if guard.renormalize_after_mask && guard.zero_non_tradable {
            let act_gross: f64 = active_vals.iter().map(|v| v.abs()).sum();
            if act_gross > 1e-12 && raw_gross > 1e-12 {
                let scale = raw_gross / act_gross;
                for v in &mut active_vals {
                    *v *= scale;
                }
            }
        }

        let projected = if guard.long_only {
            // For w >= 0, sum |w_i| == sum w_i, so box + gross + net collapse to one slab.
            let eff_lo = net_lo.max(0.0);
            let eff_hi = net_hi.min(guard.max_gross_exposure);
            project_box_net_slab(&active_vals, 0.0, hi, eff_lo, eff_hi)
        } else {
            project_box_gross_net_exact(
                &active_vals,
                lo,
                hi,
                guard.max_gross_exposure,
                net_lo,
                net_hi,
            )
        };

        let gross: f64 = projected.iter().map(|v| v.abs()).sum();
        let net: f64 = projected.iter().sum();
        if gross > guard.max_gross_exposure + 1e-7
            || net < net_lo - 1e-7
            || net > net_hi + 1e-7
            || projected
                .iter()
                .any(|&v| !v.is_finite() || v < lo - 1e-7 || v > hi + 1e-7)
        {
            return Err(StratError::Internal {
                detail: format!(
                    "direct weights projection failed to satisfy guardrails on date {t} (gross={gross:.6}, net={net:.6})"
                ),
            });
        }

        for (&a, &w) in active_idx.iter().zip(&projected) {
            out[base + a] = if w == 0.0 { 0.0 } else { w };
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_output_role_parse_and_format() {
        assert_eq!(ModelOutputRole::default(), ModelOutputRole::AlphaScore);
        assert_eq!(
            ModelOutputRole::parse("feature").unwrap(),
            ModelOutputRole::Feature
        );
        assert_eq!(
            ModelOutputRole::parse("alpha_score").unwrap(),
            ModelOutputRole::AlphaScore
        );
        assert_eq!(
            ModelOutputRole::parse("direct_weights").unwrap(),
            ModelOutputRole::DirectWeights
        );
        assert_eq!(ModelOutputRole::Feature.as_str(), "feature");
        assert_eq!(ModelOutputRole::AlphaScore.as_str(), "alpha_score");
        assert_eq!(ModelOutputRole::DirectWeights.as_str(), "direct_weights");
        assert!(ModelOutputRole::parse("bogus").is_err());
    }

    #[test]
    fn direct_weights_guardrail_enforces_long_only_and_signed_constraints() {
        // Long-only fully invested with box cap & non-tradable zeroing
        let guard_lo = DirectWeightsGuardrail {
            max_abs_weight: 0.40,
            max_gross_exposure: 1.0,
            net_exposure_bounds: (1.0, 1.0),
            long_only: true,
            zero_non_tradable: true,
            renormalize_after_mask: true,
        };
        let raw = [0.80, -0.20, 0.30, 0.50];
        let mask = [true, true, true, false];
        let w = validate_and_project_direct_weights(&raw, &mask, 1, 4, &guard_lo).unwrap();
        assert_eq!(w[3], 0.0);
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-10);
        assert!(w.iter().all(|&v| (-1e-10..=0.40 + 1e-10).contains(&v)));

        // Dollar-neutral signed weights with tight box and gross caps
        let guard_dn = DirectWeightsGuardrail {
            max_abs_weight: 0.35,
            max_gross_exposure: 1.0,
            net_exposure_bounds: (0.0, 0.0),
            long_only: false,
            zero_non_tradable: true,
            renormalize_after_mask: false,
        };
        let raw_dn = [0.90, 0.50, -0.30, -0.10, 0.40];
        let mask_dn = [true, true, true, true, false];
        let w_dn = validate_and_project_direct_weights(&raw_dn, &mask_dn, 1, 5, &guard_dn).unwrap();
        assert_eq!(w_dn[4], 0.0);
        assert!(w_dn.iter().sum::<f64>().abs() < 1e-9);
        assert!(w_dn.iter().map(|v| v.abs()).sum::<f64>() <= 1.0 + 1e-9);
        assert!(w_dn.iter().all(|&v| v.abs() <= 0.35 + 1e-9));

        // Tight simultaneous gross + net corner (200-asset adversarial counterexample from #43)
        let n_corner = 200usize;
        let corner_raw: Vec<f64> = (0..n_corner)
            .map(|i| -6.0 + 10.0 * (i as f64) / ((n_corner - 1) as f64))
            .collect();
        let corner_mask = vec![true; n_corner];
        let corner_guard = DirectWeightsGuardrail {
            max_abs_weight: 0.02,
            max_gross_exposure: 1.0,
            net_exposure_bounds: (0.99, 0.99),
            long_only: false,
            zero_non_tradable: true,
            renormalize_after_mask: false,
        };
        let w_corner = validate_and_project_direct_weights(
            &corner_raw,
            &corner_mask,
            1,
            n_corner,
            &corner_guard,
        )
        .unwrap();
        let corner_gross: f64 = w_corner.iter().map(|v| v.abs()).sum();
        let corner_net: f64 = w_corner.iter().sum();
        assert!(
            corner_gross <= 1.0 + 1e-11,
            "tight corner gross={corner_gross}"
        );
        assert!(
            (corner_net - 0.99).abs() < 1e-11,
            "tight corner net={corner_net}"
        );
        assert!(w_corner.iter().all(|&v| v.abs() <= 0.02 + 1e-11));
        // Positive part must sum to 0.995 and negative part to -0.005 (exact corner allocation)
        let pos_sum: f64 = w_corner.iter().filter(|&&v| v > 0.0).sum();
        let neg_sum: f64 = w_corner.iter().filter(|&&v| v < 0.0).sum();
        assert!((pos_sum - 0.995).abs() < 1e-10, "pos_sum={pos_sum}");
        assert!((neg_sum + 0.005).abs() < 1e-10, "neg_sum={neg_sum}");

        // Fail closed on non-finite active weights or infeasible net bounds
        let bad_nan = [f64::NAN, 0.2, 0.3, 0.5];
        assert!(validate_and_project_direct_weights(&bad_nan, &mask, 1, 4, &guard_lo).is_err());

        let too_few = [true, false, false, false];
        assert!(validate_and_project_direct_weights(&raw, &too_few, 1, 4, &guard_lo).is_err());
    }
}
