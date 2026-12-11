//! Single-section pre-solve alpha preprocessing, ADV box caps, disqualified-asset
//! pinning, active/pinned partitioning, turnover feasibility floor, causal weight
//! drift, off-rebalance hard exits, and rebalance hysteresis (ADR-013 Stage 2).
//!
//! Pure-compute, zero-I/O, strictly acyclic (`prep -> {error, numerics}`).

use serde::{Deserialize, Serialize};

use crate::error::FeasibilityError;
use crate::numerics::safe_clamp;

/// Single-book portfolio exposure mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PortfolioMode {
    #[default]
    LongOnly,
    MarketNeutral,
    Signed,
}

impl PortfolioMode {
    pub fn parse(s: &str) -> Result<Self, FeasibilityError> {
        match s {
            "long_only" => Ok(Self::LongOnly),
            "market_neutral" => Ok(Self::MarketNeutral),
            "signed" => Ok(Self::Signed),
            other => Err(FeasibilityError::Declaration {
                reason: format!(
                    "unknown optimizer mode {other:?} (expected 'long_only', 'market_neutral', or 'signed')"
                ),
            }),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LongOnly => "long_only",
            Self::MarketNeutral => "market_neutral",
            Self::Signed => "signed",
        }
    }
}

/// Cross-sectional alpha preprocessing transform before single-section optimization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlphaTransform {
    #[default]
    None,
    Zscore,
    ZscoreClip,
    Rank,
}

impl AlphaTransform {
    pub fn parse(s: &str) -> Result<Self, FeasibilityError> {
        match s {
            "none" => Ok(Self::None),
            "zscore" => Ok(Self::Zscore),
            "zscore_clip" => Ok(Self::ZscoreClip),
            "rank" => Ok(Self::Rank),
            other => Err(FeasibilityError::Declaration {
                reason: format!(
                    "unknown alpha_transform {other:?} (expected 'none', 'zscore', 'zscore_clip', or 'rank')"
                ),
            }),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Zscore => "zscore",
            Self::ZscoreClip => "zscore_clip",
            Self::Rank => "rank",
        }
    }
}

/// Handling policy for currently held assets that become disqualified on a rebalance date.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DisqualifiedPolicy {
    #[default]
    ForceExit,
    Hold,
}

impl DisqualifiedPolicy {
    pub fn parse(s: &str) -> Result<Self, FeasibilityError> {
        match s {
            "force_exit" => Ok(Self::ForceExit),
            "hold" => Ok(Self::Hold),
            other => Err(FeasibilityError::Declaration {
                reason: format!(
                    "unknown disqualified_policy {other:?} (expected 'force_exit' or 'hold')"
                ),
            }),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ForceExit => "force_exit",
            Self::Hold => "hold",
        }
    }
}

/// Transform raw cross-sectional alpha scores over eligible finite assets.
///
/// - Default fill for ineligible or non-finite entries: `-3.0` for `ZscoreClip`, `0.0` otherwise.
/// - `None`: preserves raw finite eligible values.
/// - `Zscore` / `ZscoreClip`: population mean & `ddof = 0` std (`sd = var.sqrt() + 1e-8`)
///   over eligible finite entries; `ZscoreClip` clamps each z-score to `[-3.0, 3.0]`.
/// - `Rank`: ascending `f64::total_cmp` with average ranks for exact ties, mapped to
///   centered percentile `avg_rank / (k - 1) - 0.5` in `[-0.5, +0.5]` (`0.0` when `k == 1`).
pub fn transform_alpha(raw_sig: &[f64], eligible: &[bool], transform: AlphaTransform) -> Vec<f64> {
    let n = raw_sig.len();
    let mut out = match transform {
        AlphaTransform::ZscoreClip => vec![-3.0; n],
        _ => vec![0.0; n],
    };
    let elig_idx: Vec<usize> = raw_sig
        .iter()
        .zip(eligible)
        .enumerate()
        .filter_map(|(i, (&s, &is_el))| (is_el && s.is_finite()).then_some(i))
        .collect();
    if elig_idx.is_empty() {
        return out;
    }
    match transform {
        AlphaTransform::None => {
            for &i in &elig_idx {
                if let (Some(dst), Some(&src)) = (out.get_mut(i), raw_sig.get(i)) {
                    *dst = src;
                }
            }
        }
        AlphaTransform::Zscore | AlphaTransform::ZscoreClip => {
            let m = elig_idx.len() as f64;
            let mean: f64 = elig_idx
                .iter()
                .filter_map(|&i| raw_sig.get(i).copied())
                .sum::<f64>()
                / m;
            let var: f64 = elig_idx
                .iter()
                .filter_map(|&i| raw_sig.get(i).copied())
                .map(|v| {
                    let d = v - mean;
                    d * d
                })
                .sum::<f64>()
                / m;
            let sd = var.sqrt() + 1e-8;
            let clip = transform == AlphaTransform::ZscoreClip;
            for &i in &elig_idx {
                if let (Some(dst), Some(&src)) = (out.get_mut(i), raw_sig.get(i)) {
                    let z = (src - mean) / sd;
                    *dst = if clip { safe_clamp(z, -3.0, 3.0) } else { z };
                }
            }
        }
        AlphaTransform::Rank => {
            let mut pairs: Vec<(f64, usize)> = elig_idx
                .iter()
                .filter_map(|&i| raw_sig.get(i).copied().map(|v| (v, i)))
                .collect();
            pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let k = pairs.len();
            let mut pos = 0usize;
            while pos < k {
                let mut end = pos + 1;
                while end < k
                    && let (Some(cur), Some(base)) = (pairs.get(end), pairs.get(pos))
                    && cur.0 == base.0
                {
                    end += 1;
                }
                let avg_rank = 0.5 * ((pos + end - 1) as f64);
                let pct = if k > 1 {
                    avg_rank / ((k - 1) as f64) - 0.5
                } else {
                    0.0
                };
                if let Some(slice) = pairs.get(pos..end) {
                    for &(_, idx) in slice {
                        if let Some(dst) = out.get_mut(idx) {
                            *dst = pct;
                        }
                    }
                }
                pos = end;
            }
        }
    }
    out
}

/// Compute per-asset effective upper weight bounds incorporating optional per-asset
/// `max_w_row` overrides and ADV liquidity caps `(adv_cap_frac * adv_eff) / aum.max(1.0)`
/// (using defensive fallback `adv_eff = 500.0` when ADV is non-finite or `<= 0.0`).
pub fn effective_max_weights(
    n: usize,
    default_max_weight: f64,
    max_w_row: Option<&[f64]>,
    adv_row: Option<&[f64]>,
    aum: Option<f64>,
    adv_cap_frac: f64,
) -> Vec<f64> {
    let mut caps = Vec::with_capacity(n);
    for i in 0..n {
        let max_w_i = max_w_row
            .and_then(|r| {
                let v = r.get(i).copied()?;
                (v.is_finite() && v >= 0.0).then_some(v)
            })
            .unwrap_or(default_max_weight);
        let vol_ub = if let (Some(adv_r), Some(aum_val)) = (adv_row, aum) {
            let adv_v = adv_r.get(i).copied().unwrap_or(f64::NAN);
            let adv_eff = if adv_v.is_finite() && adv_v > 0.0 {
                adv_v
            } else {
                500.0
            };
            max_w_i.min((adv_cap_frac * adv_eff) / aum_val.max(1.0))
        } else {
            max_w_i
        };
        caps.push(vol_ub);
    }
    caps
}

/// Per-asset previous weight, box bounds, and tradability flags for disqualified pinning.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AssetBoxInputs {
    pub h_prev: f64,
    pub min_weight: f64,
    pub max_weight: f64,
    pub can_buy: bool,
    pub can_sell: bool,
}

/// Compute the pinned target weight for a disqualified already-held asset outside the
/// active solver subproblem, respecting `DisqualifiedPolicy`, `can_sell`, `can_buy`,
/// and `max_weight` via panic-free `numerics::safe_clamp`.
pub fn pinned_disqualified_weight(
    mode: PortfolioMode,
    policy: DisqualifiedPolicy,
    asset: AssetBoxInputs,
) -> f64 {
    let hp = asset.h_prev;
    let min_w_i = asset.min_weight;
    let vol_ub = asset.max_weight;
    let cb = asset.can_buy;
    let cs = asset.can_sell;
    match mode {
        PortfolioMode::LongOnly => match policy {
            DisqualifiedPolicy::ForceExit => {
                if cs {
                    0.0
                } else {
                    hp
                }
            }
            DisqualifiedPolicy::Hold => {
                if !cs {
                    hp
                } else if vol_ub <= 1e-12 {
                    0.0
                } else if !cb {
                    hp
                } else {
                    hp.min(vol_ub).max(0.0)
                }
            }
        },
        PortfolioMode::MarketNeutral | PortfolioMode::Signed => {
            let target = match policy {
                DisqualifiedPolicy::ForceExit => 0.0,
                DisqualifiedPolicy::Hold => safe_clamp(hp, min_w_i, vol_ub),
            };
            if !cs && hp > 0.0 {
                target.max(hp)
            } else if !cb && hp >= 0.0 {
                target.min(hp)
            } else {
                target
            }
        }
    }
}

/// Inputs to single-section active/pinned subproblem partitioning and box-bound construction.
pub struct SectionPrepInput<'a> {
    pub mode: PortfolioMode,
    pub disqualified_policy: DisqualifiedPolicy,
    /// Pre-transformed cross-sectional alpha vector (length `n`, typically from `transform_alpha`).
    pub alpha: &'a [f64],
    pub eligible: &'a [bool],
    pub h_prev: &'a [f64],
    pub min_weights: &'a [f64],
    pub max_weights: &'a [f64],
    pub can_buy: Option<&'a [bool]>,
    pub can_sell: Option<&'a [bool]>,
    /// Optional per-asset finite trailing return counts; when `Some`, disqualified held
    /// assets with `obs_counts[i] < min_cov_obs` are pinned outside the covariance subproblem.
    pub obs_counts: Option<&'a [usize]>,
    pub min_cov_obs: usize,
    /// When `true` (ERC / RiskBudget), all disqualified held assets are pinned;
    /// when `false` (KKT / QP), disqualified held assets with sufficient covariance history
    /// enter `act_idx` with disqualified box bounds.
    pub eligible_only_active: bool,
}

/// Prepared active-set solver arrays and pinned-asset accounting totals.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedSection {
    pub act_idx: Vec<usize>,
    pub alpha_act: Vec<f64>,
    pub hp_act: Vec<f64>,
    pub lb_act: Vec<f64>,
    pub ub_act: Vec<f64>,
    pub pinned_weights: Vec<f64>,
    pub pinned_sum: f64,
    pub pinned_gross: f64,
    pub pinned_l1_delta: f64,
}

/// Partition assets into active vs. pinned subsets and construct exact per-asset active
/// box bounds `[lb_act, ub_act]` respecting tradability and `DisqualifiedPolicy` rules.
pub fn prepare_section(input: &SectionPrepInput<'_>) -> Result<PreparedSection, FeasibilityError> {
    let n = input.eligible.len();
    if input.alpha.len() != n
        || input.h_prev.len() != n
        || input.min_weights.len() != n
        || input.max_weights.len() != n
    {
        return Err(FeasibilityError::Declaration {
            reason: format!(
                "prepare_section length mismatch: eligible={n}, alpha={}, h_prev={}, min_weights={}, max_weights={}",
                input.alpha.len(),
                input.h_prev.len(),
                input.min_weights.len(),
                input.max_weights.len()
            ),
        });
    }
    if let Some(cb) = input.can_buy
        && cb.len() != n
    {
        return Err(FeasibilityError::Declaration {
            reason: format!("prepare_section can_buy length {} != {n}", cb.len()),
        });
    }
    if let Some(cs) = input.can_sell
        && cs.len() != n
    {
        return Err(FeasibilityError::Declaration {
            reason: format!("prepare_section can_sell length {} != {n}", cs.len()),
        });
    }
    if let Some(obs) = input.obs_counts
        && obs.len() != n
    {
        return Err(FeasibilityError::Declaration {
            reason: format!("prepare_section obs_counts length {} != {n}", obs.len()),
        });
    }

    let mut pinned_weights = vec![0.0_f64; n];
    let mut pinned_sum = 0.0_f64;
    let mut pinned_gross = 0.0_f64;
    let mut pinned_l1_delta = 0.0_f64;
    let mut act_idx = Vec::with_capacity(n);

    for i in 0..n {
        let is_elig = input.eligible.get(i).copied().unwrap_or(false);
        let hp_i = input.h_prev.get(i).copied().unwrap_or(0.0);
        if is_elig {
            act_idx.push(i);
        } else if hp_i.abs() > 1e-9 {
            let has_cov_obs = !input.eligible_only_active
                && input
                    .obs_counts
                    .is_none_or(|counts| counts.get(i).copied().unwrap_or(0) >= input.min_cov_obs);
            if has_cov_obs {
                act_idx.push(i);
            } else {
                let w_pin = pinned_disqualified_weight(
                    input.mode,
                    input.disqualified_policy,
                    AssetBoxInputs {
                        h_prev: hp_i,
                        min_weight: input.min_weights.get(i).copied().unwrap_or(0.0),
                        max_weight: input.max_weights.get(i).copied().unwrap_or(0.0),
                        can_buy: input
                            .can_buy
                            .is_none_or(|v| v.get(i).copied().unwrap_or(true)),
                        can_sell: input
                            .can_sell
                            .is_none_or(|v| v.get(i).copied().unwrap_or(true)),
                    },
                );
                if let Some(slot) = pinned_weights.get_mut(i) {
                    *slot = w_pin;
                }
                pinned_sum += w_pin;
                pinned_gross += w_pin.abs();
                pinned_l1_delta += (w_pin - hp_i).abs();
            }
        }
    }

    let m = act_idx.len();
    let mut alpha_act = Vec::with_capacity(m);
    let mut hp_act = Vec::with_capacity(m);
    let mut lb_act = Vec::with_capacity(m);
    let mut ub_act = Vec::with_capacity(m);

    for &i in &act_idx {
        let hp = input.h_prev.get(i).copied().unwrap_or(0.0);
        let is_el = input.eligible.get(i).copied().unwrap_or(false);
        let min_w_i = input.min_weights.get(i).copied().unwrap_or(0.0);
        let vol_ub = input.max_weights.get(i).copied().unwrap_or(0.0);
        let cb = input
            .can_buy
            .is_none_or(|v| v.get(i).copied().unwrap_or(true));
        let cs = input
            .can_sell
            .is_none_or(|v| v.get(i).copied().unwrap_or(true));

        let (lo, hi) = match input.mode {
            PortfolioMode::LongOnly => {
                if !is_el {
                    match input.disqualified_policy {
                        DisqualifiedPolicy::ForceExit => {
                            if cs {
                                (0.0, 0.0)
                            } else {
                                (hp, hp)
                            }
                        }
                        // AF-049: Hold strictly obeys per-asset vol_ub (max_weight), so
                        // max_weight == 0.0 forces immediate exit even if min_weight > 0,
                        // while assets inside the hysteresis band stay hold/trim-only.
                        DisqualifiedPolicy::Hold => {
                            if !cs {
                                (hp, hp)
                            } else if vol_ub <= 1e-12 {
                                (0.0, 0.0)
                            } else {
                                let hi_i = if !cb { hp } else { hp.min(vol_ub).max(0.0) };
                                let lo_i = min_w_i.max(0.0).min(hi_i);
                                (lo_i, hi_i)
                            }
                        }
                    }
                } else {
                    let lo_i = if !cs { hp } else { min_w_i.max(0.0) };
                    let hi_i = if !cb { hp } else { vol_ub.max(lo_i) };
                    (lo_i, hi_i.max(lo_i))
                }
            }
            PortfolioMode::MarketNeutral | PortfolioMode::Signed => {
                let (lo_i, hi_i) = if is_el {
                    (min_w_i, vol_ub)
                } else {
                    match input.disqualified_policy {
                        DisqualifiedPolicy::ForceExit => (0.0, 0.0),
                        DisqualifiedPolicy::Hold => {
                            let clamped = safe_clamp(hp, min_w_i, vol_ub);
                            if clamped >= 0.0 {
                                (0.0_f64.max(min_w_i).min(clamped), clamped)
                            } else {
                                (clamped, 0.0_f64.min(vol_ub).max(clamped))
                            }
                        }
                    }
                };
                let lo_c = if !cs && hp > 0.0 { lo_i.max(hp) } else { lo_i };
                let hi_c = if !cb && hp >= 0.0 { hi_i.min(hp) } else { hi_i };
                (lo_c.min(hi_c), hi_c.max(lo_c))
            }
        };

        alpha_act.push(input.alpha.get(i).copied().unwrap_or(0.0));
        hp_act.push(hp);
        lb_act.push(lo);
        ub_act.push(hi);
    }

    Ok(PreparedSection {
        act_idx,
        alpha_act,
        hp_act,
        lb_act,
        ub_act,
        pinned_weights,
        pinned_sum,
        pinned_gross,
        pinned_l1_delta,
    })
}

/// Minimum mathematically achievable 1-way turnover required to satisfy the active box
/// bounds `[lb_act, ub_act]` and net exposure target (`target_sum_sub` or `net_bounds_sub`).
///
/// Formula: `0.5 * (sum_k |safe_clamp(hp_act[k], lb_act[k], ub_act[k]) - hp_act[k]| + net_shift)`.
pub fn min_feasible_turnover(
    hp_act: &[f64],
    lb_act: &[f64],
    ub_act: &[f64],
    target_sum_sub: Option<f64>,
    net_bounds_sub: Option<(f64, f64)>,
) -> f64 {
    let mut l1_clamp = 0.0_f64;
    let mut sum_clamped = 0.0_f64;
    for ((&hp_k, &lb_k), &ub_k) in hp_act.iter().zip(lb_act).zip(ub_act) {
        let clamped = safe_clamp(hp_k, lb_k, ub_k);
        l1_clamp += (clamped - hp_k).abs();
        sum_clamped += clamped;
    }
    let net_shift = if let Some(target_sum) = target_sum_sub {
        (target_sum - sum_clamped).abs()
    } else if let Some((lo, hi)) = net_bounds_sub {
        if sum_clamped < lo {
            lo - sum_clamped
        } else if sum_clamped > hi {
            sum_clamped - hi
        } else {
            0.0
        }
    } else {
        0.0
    };
    0.5 * (l1_clamp + net_shift)
}

/// Adjust `max_turnover_1way` for cold-start long-only deployment
/// (`cur_invested <= 1e-9 && eff_target_sum > 1e-9` => `None`) or unavoidable
/// box-clamp/exposure shifts (`min_feasible_to > cap` => `Some(min_feasible_to + 1e-4)`).
pub fn adjust_turnover_cap_for_feasibility(
    mode: PortfolioMode,
    cur_invested: f64,
    eff_target_sum: f64,
    base_cap: Option<f64>,
    min_feasible_to: f64,
) -> Option<f64> {
    if mode == PortfolioMode::LongOnly && cur_invested <= 1e-9 && eff_target_sum > 1e-9 {
        None
    } else if let Some(cap) = base_cap {
        if min_feasible_to > cap {
            Some(min_feasible_to + 1e-4)
        } else {
            Some(cap)
        }
    } else {
        None
    }
}

/// Strictly causal single-session portfolio weight drift using prior-session realized returns.
///
/// For `PortfolioMode::LongOnly` with `Some(prev_returns)` of matching length:
/// `w_drift[i] = h_prev[i] * (1 + r_eff[i]) / (1 + sum_j h_prev[j] * r_eff[j])`
/// where non-finite returns default to `0.0` and denominator `<= 1e-6` or non-finite leaves
/// `h_prev` unchanged. For `MarketNeutral | Signed` or `None`, returns `h_prev.to_vec()`.
pub fn drift_weights_causal(
    h_prev: &[f64],
    prev_returns: Option<&[f64]>,
    mode: PortfolioMode,
) -> Vec<f64> {
    let mut drifted = h_prev.to_vec();
    let Some(ret_row) = prev_returns else {
        return drifted;
    };
    if ret_row.len() != h_prev.len() || mode != PortfolioMode::LongOnly {
        return drifted;
    }
    let mut port_ret = 0.0_f64;
    for (&hp, &r) in h_prev.iter().zip(ret_row) {
        let r_eff = if r.is_finite() { r } else { 0.0 };
        port_ret += hp * r_eff;
    }
    let denom = 1.0 + port_ret;
    if denom.is_finite() && denom > 1e-6 {
        for ((dst, &hp), &r) in drifted.iter_mut().zip(h_prev).zip(ret_row) {
            let r_eff = if r.is_finite() { r } else { 0.0 };
            *dst = hp * (1.0 + r_eff) / denom;
        }
    }
    drifted
}

/// Apply mandatory off-rebalance hard exits to carried weights:
/// zeros any position `|w[i]| > 1e-12` that is sellable (`can_sell[i] == true` or `None`)
/// whenever `max_weights[i] <= 1e-12` OR (`mask_row[i] == false && policy == DisqualifiedPolicy::ForceExit`).
/// Returns `(updated_weights, any_changed)`.
pub fn apply_off_rebalance_hard_exits(
    h_prev: &[f64],
    max_weights: &[f64],
    mask_row: Option<&[bool]>,
    policy: DisqualifiedPolicy,
    can_sell: Option<&[bool]>,
) -> (Vec<f64>, bool) {
    let mut out = h_prev.to_vec();
    let mut changed = false;
    for (i, out_slot) in out.iter_mut().enumerate() {
        if out_slot.abs() <= 1e-12 {
            continue;
        }
        if !can_sell.is_none_or(|v| v.get(i).copied().unwrap_or(true)) {
            continue;
        }
        let hard_cap_zero = max_weights
            .get(i)
            .copied()
            .is_some_and(|vol_ub| vol_ub <= 1e-12);
        let mask_ok = mask_row.is_none_or(|m| m.get(i).copied().unwrap_or(false));
        let force_exit_mask = !mask_ok && policy == DisqualifiedPolicy::ForceExit;
        if hard_cap_zero || force_exit_mask {
            *out_slot = 0.0;
            changed = true;
        }
    }
    (out, changed)
}

/// Inputs to drift-band / eligibility-change / max-hold-days rebalance hysteresis check.
pub struct RebalanceHysteresisInput<'a> {
    pub candidate_weights: &'a [f64],
    pub reference_weights: &'a [f64],
    pub has_rebalanced: bool,
    pub prev_eligible: &'a [bool],
    pub cur_eligible: &'a [bool],
    pub drift_band: Option<f64>,
    pub max_hold_days: Option<usize>,
    pub days_since_rebalance: usize,
}

/// Decide whether a cadence day triggers an actual rebalance:
/// returns `true` iff `!has_rebalanced || (prev_eligible != cur_eligible) || (max_abs_diff >= drift_band) || (days_since_rebalance >= max_hold_days)`.
pub fn should_rebalance_hysteresis(input: &RebalanceHysteresisInput<'_>) -> bool {
    let max_diff = input
        .candidate_weights
        .iter()
        .zip(input.reference_weights)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let eligible_changed = input.has_rebalanced && input.prev_eligible != input.cur_eligible;
    let drift_exceeded = input
        .drift_band
        .is_some_and(|db| db > 0.0 && max_diff >= db);
    let hold_cap_hit = input
        .max_hold_days
        .is_some_and(|mhd| input.days_since_rebalance >= mhd);
    !input.has_rebalanced || eligible_changed || drift_exceeded || hold_cap_hit
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enum_parse_and_as_str_roundtrip() {
        for (s, v) in [
            ("long_only", PortfolioMode::LongOnly),
            ("market_neutral", PortfolioMode::MarketNeutral),
            ("signed", PortfolioMode::Signed),
        ] {
            assert_eq!(PortfolioMode::parse(s).unwrap(), v);
            assert_eq!(v.as_str(), s);
        }
        assert!(matches!(
            PortfolioMode::parse("invalid"),
            Err(FeasibilityError::Declaration { .. })
        ));

        for (s, v) in [
            ("none", AlphaTransform::None),
            ("zscore", AlphaTransform::Zscore),
            ("zscore_clip", AlphaTransform::ZscoreClip),
            ("rank", AlphaTransform::Rank),
        ] {
            assert_eq!(AlphaTransform::parse(s).unwrap(), v);
            assert_eq!(v.as_str(), s);
        }
        assert!(matches!(
            AlphaTransform::parse("bad"),
            Err(FeasibilityError::Declaration { .. })
        ));

        for (s, v) in [
            ("force_exit", DisqualifiedPolicy::ForceExit),
            ("hold", DisqualifiedPolicy::Hold),
        ] {
            assert_eq!(DisqualifiedPolicy::parse(s).unwrap(), v);
            assert_eq!(v.as_str(), s);
        }
        assert!(matches!(
            DisqualifiedPolicy::parse("bad"),
            Err(FeasibilityError::Declaration { .. })
        ));
    }

    #[test]
    fn transform_alpha_covers_none_zscore_clip_and_rank_with_ties() {
        let raw = [10.0, 20.0, 20.0, 100.0, f64::NAN, 5.0];
        let elig = [true, true, true, true, true, false];

        let none = transform_alpha(&raw, &elig, AlphaTransform::None);
        assert_eq!(none, vec![10.0, 20.0, 20.0, 100.0, 0.0, 0.0]);

        let zs = transform_alpha(&raw, &elig, AlphaTransform::Zscore);
        assert_eq!(zs[4], 0.0);
        assert_eq!(zs[5], 0.0);
        assert!((zs[0..4].iter().sum::<f64>()).abs() < 1e-10);
        assert!((zs[1] - zs[2]).abs() < 1e-12);

        // Extreme outlier (m = 12 => unclipped z ≈ sqrt(11) ≈ 3.316) clipped to +3.0,
        // ineligible / NaN filled with -3.0.
        let extreme = [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1000.0, 1.0,
        ];
        let extreme_el = [
            true, true, true, true, true, true, true, true, true, true, true, true, false,
        ];
        let zc = transform_alpha(&extreme, &extreme_el, AlphaTransform::ZscoreClip);
        assert_eq!(zc[11], 3.0);
        assert_eq!(zc[12], -3.0);

        // Rank with exact tie: sorted indices [0 (10), 1 (20), 2 (20), 3 (100)]
        // ranks 0, avg(1,2)=1.5, 3 => pct = r/3 - 0.5 => [-0.5, 0.0, 0.0, +0.5]
        let rk = transform_alpha(&raw, &elig, AlphaTransform::Rank);
        assert!((rk[0] - (-0.5)).abs() < 1e-12);
        assert!((rk[1] - 0.0).abs() < 1e-12);
        assert!((rk[2] - 0.0).abs() < 1e-12);
        assert!((rk[3] - 0.5).abs() < 1e-12);
        assert_eq!(rk[4], 0.0);
        assert_eq!(rk[5], 0.0);

        // Single eligible asset rank -> 0.0
        let single = transform_alpha(&[42.0, 1.0], &[true, false], AlphaTransform::Rank);
        assert_eq!(single, vec![0.0, 0.0]);
    }

    #[test]
    fn effective_max_weights_and_adv_fallback() {
        let max_w = [0.10, f64::NAN, -0.05, 0.20];
        let adv = [1_000.0, 0.0, f64::NAN, 100_000.0];
        let caps = effective_max_weights(4, 0.08, Some(&max_w), Some(&adv), Some(2000.0), 0.10);
        // i=0: min(0.10, 0.10 * 1000 / 2000 = 0.05) = 0.05
        // i=1: default 0.08, adv fallback 500 -> min(0.08, 0.10 * 500 / 2000 = 0.025) = 0.025
        // i=2: neg max_w ignored -> default 0.08, fallback adv 500 -> 0.025
        // i=3: min(0.20, 0.10 * 100000 / 2000 = 5.0) = 0.20
        assert!((caps[0] - 0.05).abs() < 1e-12);
        assert!((caps[1] - 0.025).abs() < 1e-12);
        assert!((caps[2] - 0.025).abs() < 1e-12);
        assert!((caps[3] - 0.20).abs() < 1e-12);
    }

    #[test]
    fn prepare_section_active_pinned_tradability_and_disqualified_policies() {
        // 5 assets:
        // 0: eligible, normal
        // 1: disqualified, held (0.15), insufficient cov obs (obs=5 < 20) -> pinned
        // 2: disqualified, held (0.12), sufficient cov obs (obs=25 >= 20) -> active trim-only under Hold
        // 3: disqualified, not held (0.0) -> omitted (pinned at 0.0)
        // 4: eligible, cannot buy (limit-up) with h_prev=0.10 -> active ub clamped to h_prev
        let alpha = [0.8, -0.2, -0.1, 0.0, 0.9];
        let elig = [true, false, false, false, true];
        let h_prev = [0.20, 0.15, 0.12, 0.0, 0.10];
        let min_w = [0.0; 5];
        let max_w = [0.30, 0.10, 0.08, 0.30, 0.30];
        let can_buy = [true, true, true, true, false];
        let can_sell = [true, true, true, true, true];
        let obs = [30, 5, 25, 30, 30];

        let prep = prepare_section(&SectionPrepInput {
            mode: PortfolioMode::LongOnly,
            disqualified_policy: DisqualifiedPolicy::Hold,
            alpha: &alpha,
            eligible: &elig,
            h_prev: &h_prev,
            min_weights: &min_w,
            max_weights: &max_w,
            can_buy: Some(&can_buy),
            can_sell: Some(&can_sell),
            obs_counts: Some(&obs),
            min_cov_obs: 20,
            eligible_only_active: false,
        })
        .unwrap();

        assert_eq!(prep.act_idx, vec![0, 2, 4]);
        // Asset 1 pinned at min(0.15, 0.10) = 0.10
        assert!((prep.pinned_weights[1] - 0.10).abs() < 1e-12);
        assert!((prep.pinned_sum - 0.10).abs() < 1e-12);
        assert!((prep.pinned_gross - 0.10).abs() < 1e-12);
        assert!((prep.pinned_l1_delta - 0.05).abs() < 1e-12);
        // Active bounds:
        // k=0 (asset 0): [0.0, 0.30]
        // k=1 (asset 2, disq Hold): [0.0, min(0.12, 0.08)=0.08]
        // k=2 (asset 4, !can_buy): [0.0, 0.10]
        assert_eq!(prep.lb_act, vec![0.0, 0.0, 0.0]);
        assert!((prep.ub_act[0] - 0.30).abs() < 1e-12);
        assert!((prep.ub_act[1] - 0.08).abs() < 1e-12);
        assert!((prep.ub_act[2] - 0.10).abs() < 1e-12);

        // With eligible_only_active=true (ERC mode), asset 2 is also pinned.
        let prep_erc = prepare_section(&SectionPrepInput {
            mode: PortfolioMode::LongOnly,
            disqualified_policy: DisqualifiedPolicy::ForceExit,
            alpha: &alpha,
            eligible: &elig,
            h_prev: &h_prev,
            min_weights: &min_w,
            max_weights: &max_w,
            can_buy: Some(&can_buy),
            can_sell: Some(&[true, false, true, true, true]), // asset 1 halted (!can_sell)
            obs_counts: Some(&obs),
            min_cov_obs: 20,
            eligible_only_active: true,
        })
        .unwrap();
        assert_eq!(prep_erc.act_idx, vec![0, 4]);
        assert!((prep_erc.pinned_weights[1] - 0.15).abs() < 1e-12); // halted ForceExit stays at h_prev
        assert_eq!(prep_erc.pinned_weights[2], 0.0); // sellable ForceExit exits to 0.0
        assert!((prep_erc.pinned_l1_delta - 0.12).abs() < 1e-12);

        // MarketNeutral Hold with short position clamped toward zero.
        let prep_mn = prepare_section(&SectionPrepInput {
            mode: PortfolioMode::MarketNeutral,
            disqualified_policy: DisqualifiedPolicy::Hold,
            alpha: &[0.5, -0.3],
            eligible: &[true, false],
            h_prev: &[0.10, -0.15],
            min_weights: &[-0.20, -0.10],
            max_weights: &[0.20, 0.10],
            can_buy: None,
            can_sell: None,
            obs_counts: None,
            min_cov_obs: 2,
            eligible_only_active: false,
        })
        .unwrap();
        assert_eq!(prep_mn.act_idx, vec![0, 1]);
        // Asset 1 short -0.15 clamped to -0.10 -> cover-only band [-0.10, 0.0]
        assert!((prep_mn.lb_act[1] - (-0.10)).abs() < 1e-12);
        assert!((prep_mn.ub_act[1] - 0.0).abs() < 1e-12);
    }

    #[test]
    fn min_feasible_turnover_and_cap_adjustment() {
        // h_prev = [0.6, 0.4], forced box [0.0, 0.3] and [0.0, 0.4], target_sum = 1.0
        // clamped = [0.3, 0.4] -> l1_clamp = 0.3, sum_clamped = 0.7 -> net_shift = 0.3
        // min_feasible_to = 0.5 * (0.3 + 0.3) = 0.3
        let min_to = min_feasible_turnover(&[0.6, 0.4], &[0.0, 0.0], &[0.3, 0.4], Some(1.0), None);
        assert!((min_to - 0.3).abs() < 1e-12);

        // Cold-start long-only lifts turnover cap completely.
        assert_eq!(
            adjust_turnover_cap_for_feasibility(
                PortfolioMode::LongOnly,
                0.0,
                1.0,
                Some(0.10),
                0.50
            ),
            None
        );
        // Steady-state relaxes only up to min_feasible + 1e-4 when infeasible.
        let relaxed = adjust_turnover_cap_for_feasibility(
            PortfolioMode::LongOnly,
            1.0,
            1.0,
            Some(0.10),
            min_to,
        )
        .unwrap();
        assert!((relaxed - (min_to + 1e-4)).abs() < 1e-12);
        // Already feasible cap stays untouched.
        assert_eq!(
            adjust_turnover_cap_for_feasibility(
                PortfolioMode::LongOnly,
                1.0,
                1.0,
                Some(0.50),
                min_to
            ),
            Some(0.50)
        );
        // Signed net_bounds floor check.
        let net_to = min_feasible_turnover(
            &[0.4, -0.4],
            &[-0.5, -0.5],
            &[0.5, 0.5],
            None,
            Some((0.2, 0.5)),
        );
        assert!((net_to - 0.1).abs() < 1e-12);
    }

    #[test]
    fn causal_drift_hard_exits_and_hysteresis() {
        // Long-only causal drift: [0.5, 0.5] with returns [+0.20, -0.10] -> denom = 1.05
        let drifted =
            drift_weights_causal(&[0.5, 0.5], Some(&[0.20, -0.10]), PortfolioMode::LongOnly);
        assert!((drifted[0] - (0.60 / 1.05)).abs() < 1e-12);
        assert!((drifted[1] - (0.45 / 1.05)).abs() < 1e-12);
        assert!((drifted.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        // MarketNeutral does not renormalize.
        let mn = drift_weights_causal(
            &[0.5, -0.5],
            Some(&[0.20, -0.10]),
            PortfolioMode::MarketNeutral,
        );
        assert_eq!(mn, vec![0.5, -0.5]);

        // Hard exits: asset 0 zero cap (sellable) -> exited; asset 1 ForceExit disqualified
        // (halted !can_sell) -> kept; asset 2 ForceExit disqualified (sellable) -> exited.
        let (exited, changed) = apply_off_rebalance_hard_exits(
            &[0.3, 0.4, 0.3],
            &[0.0, 0.5, 0.5],
            Some(&[true, false, false]),
            DisqualifiedPolicy::ForceExit,
            Some(&[true, false, true]),
        );
        assert!(changed);
        assert_eq!(exited, vec![0.0, 0.4, 0.0]);

        // Hysteresis trigger cases:
        let base = RebalanceHysteresisInput {
            candidate_weights: &[0.52, 0.48],
            reference_weights: &[0.50, 0.50],
            has_rebalanced: true,
            prev_eligible: &[true, true],
            cur_eligible: &[true, true],
            drift_band: Some(0.05),
            max_hold_days: Some(10),
            days_since_rebalance: 3,
        };
        assert!(!should_rebalance_hysteresis(&base));
        // First rebalance always triggers.
        assert!(should_rebalance_hysteresis(&RebalanceHysteresisInput {
            has_rebalanced: false,
            ..base
        }));
        // Eligibility change triggers.
        assert!(should_rebalance_hysteresis(&RebalanceHysteresisInput {
            cur_eligible: &[true, false],
            ..base
        }));
        // Drift band hit triggers.
        assert!(should_rebalance_hysteresis(&RebalanceHysteresisInput {
            candidate_weights: &[0.56, 0.44],
            ..base
        }));
        // Max hold days hit triggers.
        assert!(should_rebalance_hysteresis(&RebalanceHysteresisInput {
            days_since_rebalance: 10,
            ..base
        }));
    }
}
