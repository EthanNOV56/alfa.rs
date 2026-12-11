//! Multiple-testing governance primitives (AF-048 / ADR-016):
//! - Two-sided & directional normal p-values (`two_sided_normal_p`, `normal_p_value`)
//! - NaN-safe Benjamini-Hochberg & Benjamini-Yekutieli step-up FDR q-values
//!   (`bh_fdr_nan_safe`, `by_fdr_nan_safe`)
//! - High-precision inverse standard normal CDF (`inv_norm_cdf`)
//! - Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio
//!   (`deflated_sharpe_from_moments`, `deflated_sharpe_ratio`)
//! - Bailey et al. (2015) CSCV Probability of Backtest Overfitting
//!   (`probability_of_backtest_overfitting`)
//! - Two-sided normal statistical power (`statistical_power`)

use alfars_finmath::{norm_cdf, norm_inv_scalar};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::f64::consts::{E, EULER_GAMMA};

use crate::stats::return_moments;

/// Two-sided normal p-value `2 * (1 - Phi(|t_stat|)) = erfc(|t_stat| / sqrt(2))`.
///
/// Returns `f64::NAN` if `t_stat` is non-finite.
#[must_use]
pub fn two_sided_normal_p(t_stat: f64) -> f64 {
    if !t_stat.is_finite() {
        return f64::NAN;
    }
    2.0 * norm_cdf(-t_stat.abs())
}

/// Upper-tail one-sided standard normal p-value for `H1: mu > 0`: `Phi(-t_stat)`.
///
/// Uses the direct tail complement `norm_cdf(-t_stat)` to avoid cancellation near `1.0`
/// for large positive `t_stat`. Returns `f64::NAN` if `t_stat` is non-finite.
fn one_sided_normal_p(t_stat: f64) -> f64 {
    if !t_stat.is_finite() {
        return f64::NAN;
    }
    norm_cdf(-t_stat)
}

/// Directional standard normal p-value dispatching on `alternative`:
/// - `"two-sided"` => [`two_sided_normal_p`]`(t_stat)`
/// - `"greater"`   => `Phi(-t_stat)`
/// - `"less"`      => `Phi(t_stat)`
/// - any other string or non-finite `t_stat` => `f64::NAN` (fail-closed).
#[must_use]
pub fn normal_p_value(t_stat: f64, alternative: &str) -> f64 {
    if !t_stat.is_finite() {
        return f64::NAN;
    }
    match alternative {
        "two-sided" => two_sided_normal_p(t_stat),
        "greater" => one_sided_normal_p(t_stat),
        "less" => one_sided_normal_p(-t_stat),
        _ => f64::NAN,
    }
}

fn step_up_fdr_nan_safe(pvalues: &[f64], benjamini_yekutieli: bool) -> Vec<f64> {
    let n = pvalues.len();
    let mut out = vec![f64::NAN; n];
    let mut valid: Vec<(usize, f64)> = pvalues
        .iter()
        .enumerate()
        .filter_map(|(idx, &p)| if p.is_finite() { Some((idx, p)) } else { None })
        .collect();
    let m = valid.len();
    if m == 0 {
        return out;
    }

    valid.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

    let m_f = m as f64;
    let c_m: f64 = if benjamini_yekutieli {
        (1..=m).map(|k| 1.0 / (k as f64)).sum()
    } else {
        1.0
    };
    let mut running_min = f64::INFINITY;
    for k in (0..m).rev() {
        let rank = (k + 1) as f64;
        let q_raw = valid[k].1 * m_f * c_m / rank;
        if q_raw < running_min {
            running_min = q_raw;
        }
        out[valid[k].0] = running_min.clamp(0.0, 1.0);
    }
    out
}

/// NaN-safe Benjamini-Hochberg (1995) step-up FDR adjusted q-values.
///
/// Non-finite (`NaN` / `±Inf`) entries are excluded from the family size `m` and
/// remain `f64::NAN` at their original indices. Valid entries are sorted ascending,
/// scaled by `m / rank`, adjusted via backward cumulative minimum to guarantee
/// monotonicity in sorted p-values, and clamped to `[0.0, 1.0]`.
#[must_use]
pub fn bh_fdr_nan_safe(pvalues: &[f64]) -> Vec<f64> {
    step_up_fdr_nan_safe(pvalues, false)
}

/// NaN-safe Benjamini-Yekutieli (2001) step-up FDR adjusted q-values valid under
/// arbitrary dependence across hypotheses.
///
/// Identical to [`bh_fdr_nan_safe`] except each rank-scaled p-value is multiplied by
/// the harmonic factor `c(m) = sum_{k=1..=m} (1 / k)`: `q_raw = p_(k) * m * c(m) / k`,
/// followed by backward cumulative minimum and clamping to `[0.0, 1.0]`.
#[must_use]
pub fn by_fdr_nan_safe(pvalues: &[f64]) -> Vec<f64> {
    step_up_fdr_nan_safe(pvalues, true)
}

/// High-precision inverse standard normal CDF `Phi^{-1}(p)`.
///
/// Exact boundary contract:
/// - non-finite or `p < 0.0` or `p > 1.0` => `f64::NAN`
/// - `p == 0.0` => `f64::NEG_INFINITY`
/// - `p == 1.0` => `f64::INFINITY`
/// - `p == 0.5` => `0.0`
/// - `p in (0.0, 1.0)` => delegates directly to L0 [`alfars_finmath::norm_inv_scalar`]
///   (`< 1e-14` absolute error across `(1e-15, 1 - 1e-15)`).
#[must_use]
pub fn inv_norm_cdf(p: f64) -> f64 {
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    if p == 0.5 {
        return 0.0;
    }
    norm_inv_scalar(p)
}

/// Output of Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DsrResult {
    pub dsr: f64,
    pub sr_ann: f64,
    pub sr_benchmark_ann: f64,
    pub skew: f64,
    pub excess_kurtosis: f64,
    pub n_obs: usize,
    pub n_trials: usize,
}

fn nan_dsr(n_obs: usize, n_trials: usize) -> DsrResult {
    DsrResult {
        dsr: f64::NAN,
        sr_ann: f64::NAN,
        sr_benchmark_ann: f64::NAN,
        skew: f64::NAN,
        excess_kurtosis: f64::NAN,
        n_obs,
        n_trials,
    }
}

/// Collect finite excess returns `r_t - rf_t`.
///
/// `rf_per_period`: empty => `0.0`, length 1 => broadcast `rf_per_period[0]`,
/// else pairwise aligned over `0..min(returns.len(), rf_per_period.len())`.
fn collect_excess_returns(returns: &[f64], rf_per_period: &[f64]) -> Vec<f64> {
    if rf_per_period.is_empty() {
        returns.iter().copied().filter(|r| r.is_finite()).collect()
    } else if rf_per_period.len() == 1 {
        let rf = rf_per_period[0];
        if !rf.is_finite() {
            return Vec::new();
        }
        returns
            .iter()
            .copied()
            .filter_map(|r| {
                let x = r - rf;
                if x.is_finite() { Some(x) } else { None }
            })
            .collect()
    } else {
        returns
            .iter()
            .zip(rf_per_period.iter())
            .filter_map(|(&r, &rf)| {
                let x = r - rf;
                if x.is_finite() { Some(x) } else { None }
            })
            .collect()
    }
}

/// Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio computed directly from precomputed
/// summary moments `(sr_ann, skew, excess_kurtosis, n_obs)` without raw return series.
///
/// Returns an all-`NaN` [`DsrResult`] (preserving `n_obs` and `n_trials.max(1)`) when
/// `n_obs < 3`, any moment or `sr_ann` is non-finite, `periods_per_year` is non-finite or
/// `<= 0.0`, or `sr_trials_std_ann` is `Some(s)` with `!s.is_finite() || s < 0.0`.
#[must_use]
pub fn deflated_sharpe_from_moments(
    sr_ann: f64,
    skew: f64,
    excess_kurtosis: f64,
    n_obs: usize,
    n_trials: usize,
    periods_per_year: f64,
    sr_trials_std_ann: Option<f64>,
) -> DsrResult {
    let eff_trials = n_trials.max(1);
    if n_obs < 3
        || !sr_ann.is_finite()
        || !skew.is_finite()
        || !excess_kurtosis.is_finite()
        || !periods_per_year.is_finite()
        || periods_per_year <= 0.0
    {
        return nan_dsr(n_obs, eff_trials);
    }
    if let Some(std_ann) = sr_trials_std_ann
        && (!std_ann.is_finite() || std_ann < 0.0)
    {
        return nan_dsr(n_obs, eff_trials);
    }

    let sqrt_p = periods_per_year.sqrt();
    let sr = sr_ann / sqrt_p;
    let k = excess_kurtosis + 3.0;

    let sr_star = if eff_trials <= 1 {
        0.0
    } else {
        let std_sr_per_period = sr_trials_std_ann.unwrap_or(1.0) / sqrt_p;
        let n_f = eff_trials as f64;
        let z1 = inv_norm_cdf(1.0 - 1.0 / n_f);
        let z2 = inv_norm_cdf(1.0 - 1.0 / (n_f * E));
        if !z1.is_finite() || !z2.is_finite() {
            return nan_dsr(n_obs, eff_trials);
        }
        std_sr_per_period * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)
    };
    let sr_benchmark_ann = sr_star * sqrt_p;

    let denom_sq = (1.0 - skew * sr + ((k - 1.0) / 4.0) * sr * sr).max(1e-12);
    let z = (sr - sr_star) * ((n_obs - 1) as f64).sqrt() / denom_sq.sqrt();
    let dsr = norm_cdf(z).clamp(0.0, 1.0);

    DsrResult {
        dsr,
        sr_ann,
        sr_benchmark_ann,
        skew,
        excess_kurtosis,
        n_obs,
        n_trials: eff_trials,
    }
}

/// Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR).
///
/// Adjusts the observed Sharpe ratio for non-normal skewness/kurtosis and for
/// multiple-testing selection bias across `n_trials` strategy trials. Delegates
/// moment estimation to [`crate::stats::return_moments`] and final scoring to
/// [`deflated_sharpe_from_moments`].
#[must_use]
pub fn deflated_sharpe_ratio(
    returns: &[f64],
    n_trials: usize,
    rf_per_period: &[f64],
    periods_per_year: f64,
    sr_trials_std_ann: Option<f64>,
) -> DsrResult {
    let eff_trials = n_trials.max(1);
    if !periods_per_year.is_finite() || periods_per_year <= 0.0 {
        return nan_dsr(0, eff_trials);
    }
    if let Some(std_ann) = sr_trials_std_ann
        && (!std_ann.is_finite() || std_ann < 0.0)
    {
        return nan_dsr(0, eff_trials);
    }

    let ex = collect_excess_returns(returns, rf_per_period);
    let t_len = ex.len();
    if t_len < 3 {
        return nan_dsr(t_len, eff_trials);
    }

    let t_f = t_len as f64;
    let mean = ex.iter().sum::<f64>() / t_f;

    let s2: f64 = ex.iter().map(|&x| (x - mean) * (x - mean)).sum();
    let sample_var = s2 / ((t_len - 1) as f64);
    let sample_std = sample_var.sqrt();
    if !sample_std.is_finite() || sample_std <= 1e-15 {
        return nan_dsr(t_len, eff_trials);
    }

    let sr_ann = (mean / sample_std) * periods_per_year.sqrt();
    let (g3, excess_kurtosis) = return_moments(&ex);
    deflated_sharpe_from_moments(
        sr_ann,
        g3,
        excess_kurtosis,
        t_len,
        eff_trials,
        periods_per_year,
        sr_trials_std_ann,
    )
}

/// Output of Bailey et al. (2015) CSCV Probability of Backtest Overfitting (PBO).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PboResult {
    pub pbo: f64,
    pub logit_median: f64,
    pub logit_mean: f64,
    pub n_combos: usize,
    pub n_subperiods: usize,
    pub n_strategies: usize,
}

fn nan_pbo(n_subperiods: usize, n_strategies: usize) -> PboResult {
    PboResult {
        pbo: f64::NAN,
        logit_median: f64::NAN,
        logit_mean: f64::NAN,
        n_combos: 0,
        n_subperiods,
        n_strategies,
    }
}

/// Deterministic SplitMix64 PRNG for reproducible CSCV split sampling.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        debug_assert!(upper > 0);
        (self.next_u64() % (upper as u64)) as usize
    }
}

/// Overflow-safe binomial coefficient `C(n, k)` in `u128`, saturating at `u128::MAX`.
fn binom_saturating(n: usize, k: usize) -> u128 {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    let mut acc: u128 = 1;
    for i in 1..=k {
        let num = (n - k + i) as u128;
        let den = i as u128;
        let g = gcd_u128(acc, den);
        let acc_div = acc / g;
        let den_div = den / g;
        let num_div = num / den_div;
        acc = acc_div.saturating_mul(num_div);
        if acc == u128::MAX {
            return u128::MAX;
        }
    }
    acc
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Deterministically enumerate all `C(n, k)` combinations in lexicographic order.
fn enumerate_combinations(n: usize, k: usize) -> Vec<Vec<usize>> {
    let mut combos = Vec::new();
    if k == 0 || k > n {
        return combos;
    }
    let mut cur: Vec<usize> = (0..k).collect();
    loop {
        combos.push(cur.clone());
        let mut i = k;
        while i > 0 {
            i -= 1;
            if cur[i] != i + n - k {
                break;
            }
            if i == 0 {
                return combos;
            }
        }
        cur[i] += 1;
        for j in (i + 1)..k {
            cur[j] = cur[j - 1] + 1;
        }
    }
}

/// Sample `max_combos` distinct `k`-subsets of `0..n` using SplitMix64.
fn sample_combinations(n: usize, k: usize, max_combos: usize, seed: u64) -> Vec<Vec<usize>> {
    let mut rng = SplitMix64(seed);
    let mut seen: HashSet<Vec<usize>> = HashSet::with_capacity(max_combos);
    let mut combos: Vec<Vec<usize>> = Vec::with_capacity(max_combos);
    let mut pool: Vec<usize> = (0..n).collect();

    while combos.len() < max_combos {
        // Partial Fisher-Yates to draw k distinct elements without replacement.
        for i in 0..k {
            let j = i + rng.gen_range(n - i);
            pool.swap(i, j);
        }
        let mut choice = pool[..k].to_vec();
        choice.sort_unstable();
        if seen.insert(choice.clone()) {
            combos.push(choice);
        }
    }
    combos
}

#[inline]
fn sharpe_from_sufficient_stats(sum_x: f64, sum_x2: f64, count: usize, sqrt_p: f64) -> f64 {
    if count < 2 {
        return 0.0;
    }
    let c = count as f64;
    let mean = sum_x / c;
    let var = ((sum_x2 - sum_x * mean) / (c - 1.0)).max(0.0);
    let sd = var.sqrt();
    if sd > 1e-15 {
        (mean / sd) * sqrt_p
    } else {
        0.0
    }
}

/// Bailey et al. (2015) Combinatorially Symmetric Cross-Validation (CSCV)
/// Probability of Backtest Overfitting (PBO).
///
/// `returns_matrix`: `N` strategies × `T` aligned periodic returns.
/// Requires `N >= 2`, `n_subperiods >= 2` and even, `T >= n_subperiods * 2`,
/// `max_combos >= 1`, and finite positive `periods_per_year`.
pub fn probability_of_backtest_overfitting(
    returns_matrix: &[Vec<f64>],
    n_subperiods: usize,
    max_combos: usize,
    seed: u64,
    rf_per_period: &[f64],
    periods_per_year: f64,
) -> PboResult {
    let n_strategies = returns_matrix.len();
    if n_strategies < 2
        || n_subperiods < 2
        || !n_subperiods.is_multiple_of(2)
        || max_combos == 0
        || !periods_per_year.is_finite()
        || periods_per_year <= 0.0
    {
        return nan_pbo(n_subperiods, n_strategies);
    }

    let t_len = returns_matrix[0].len();
    if t_len < n_subperiods * 2 || returns_matrix.iter().any(|row| row.len() != t_len) {
        return nan_pbo(n_subperiods, n_strategies);
    }
    if rf_per_period.len() > 1 && rf_per_period.len() < t_len {
        return nan_pbo(n_subperiods, n_strategies);
    }
    if rf_per_period.len() == 1 && !rf_per_period[0].is_finite() {
        return nan_pbo(n_subperiods, n_strategies);
    }

    let s = n_subperiods;
    let block_len = t_len / s;
    // Keep the most recent `block_len * s` observations so all S blocks have equal length.
    let offset = t_len - block_len * s;

    // Precompute per-block sufficient statistics: block_stats[n][b] = (sum_x, sum_x2, count).
    let mut block_stats: Vec<Vec<(f64, f64, usize)>> = vec![vec![(0.0, 0.0, 0); s]; n_strategies];
    let mut total_stats: Vec<(f64, f64, usize)> = vec![(0.0, 0.0, 0); n_strategies];

    for (n_idx, strat_rets) in returns_matrix.iter().enumerate() {
        let mut tot_s1 = 0.0_f64;
        let mut tot_s2 = 0.0_f64;
        let mut tot_cnt = 0_usize;
        for (b, slot) in block_stats[n_idx].iter_mut().enumerate().take(s) {
            let start = offset + b * block_len;
            let end = start + block_len;
            let mut b_s1 = 0.0_f64;
            let mut b_s2 = 0.0_f64;
            let mut b_cnt = 0_usize;
            for (t, &r) in strat_rets.iter().enumerate().take(end).skip(start) {
                let rf = if rf_per_period.is_empty() {
                    0.0
                } else if rf_per_period.len() == 1 {
                    rf_per_period[0]
                } else {
                    rf_per_period[t]
                };
                let x = r - rf;
                if x.is_finite() {
                    b_s1 += x;
                    b_s2 += x * x;
                    b_cnt += 1;
                }
            }
            *slot = (b_s1, b_s2, b_cnt);
            tot_s1 += b_s1;
            tot_s2 += b_s2;
            tot_cnt += b_cnt;
        }
        total_stats[n_idx] = (tot_s1, tot_s2, tot_cnt);
    }

    let half = s / 2;
    let total_combos = binom_saturating(s, half);
    let combos = if total_combos <= (max_combos as u128) {
        enumerate_combinations(s, half)
    } else {
        sample_combinations(s, half, max_combos, seed)
    };

    let n_combos = combos.len();
    if n_combos == 0 {
        return nan_pbo(n_subperiods, n_strategies);
    }

    let sqrt_p = periods_per_year.sqrt();
    let mut logits = Vec::with_capacity(n_combos);
    let mut sr_is = vec![0.0_f64; n_strategies];
    let mut sr_oos = vec![0.0_f64; n_strategies];

    for combo in &combos {
        let mut best_idx = 0_usize;
        let mut best_sr = f64::NEG_INFINITY;

        for n_idx in 0..n_strategies {
            let mut is_s1 = 0.0_f64;
            let mut is_s2 = 0.0_f64;
            let mut is_cnt = 0_usize;
            for &b in combo {
                let (bs1, bs2, bcnt) = block_stats[n_idx][b];
                is_s1 += bs1;
                is_s2 += bs2;
                is_cnt += bcnt;
            }
            let (tot_s1, tot_s2, tot_cnt) = total_stats[n_idx];
            let oos_s1 = tot_s1 - is_s1;
            let oos_s2 = tot_s2 - is_s2;
            let oos_cnt = tot_cnt - is_cnt;

            let s_is = sharpe_from_sufficient_stats(is_s1, is_s2, is_cnt, sqrt_p);
            let s_oos = sharpe_from_sufficient_stats(oos_s1, oos_s2, oos_cnt, sqrt_p);
            sr_is[n_idx] = s_is;
            sr_oos[n_idx] = s_oos;

            // Deterministic lowest-index tie-break via strict `>`.
            if s_is > best_sr {
                best_sr = s_is;
                best_idx = n_idx;
            }
        }

        // 1-based OOS midrank for ties: average of positions (less + 1)..=(less + equal).
        let target = sr_oos[best_idx];
        let mut less = 0_usize;
        let mut equal = 0_usize;
        for &val in &sr_oos {
            if val < target {
                less += 1;
            } else if val == target {
                equal += 1;
            }
        }
        let midrank = (less as f64) + 0.5 * ((equal + 1) as f64);
        let w_bar = (midrank / ((n_strategies + 1) as f64)).clamp(1e-12, 1.0 - 1e-12);
        logits.push((w_bar / (1.0 - w_bar)).ln());
    }

    let n_le_zero = logits.iter().filter(|&&l| l <= 0.0).count();
    let pbo = (n_le_zero as f64) / (n_combos as f64);
    let logit_mean = logits.iter().sum::<f64>() / (n_combos as f64);

    logits.sort_by(f64::total_cmp);
    let logit_median = if n_combos % 2 == 1 {
        logits[n_combos / 2]
    } else {
        0.5 * (logits[n_combos / 2 - 1] + logits[n_combos / 2])
    };

    PboResult {
        pbo,
        logit_median,
        logit_mean,
        n_combos,
        n_subperiods: s,
        n_strategies,
    }
}

/// Two-sided normal-approximation statistical power at significance level `alpha`:
/// `Phi(|effect| / standard_error - Phi^{-1}(1 - alpha / 2))`.
///
/// Returns `f64::NAN` if `effect` is non-finite, `standard_error` is non-finite or
/// `<= 0.0`, or `alpha` is non-finite or not in `(0.0, 1.0)`.
#[must_use]
pub fn statistical_power(effect: f64, standard_error: f64, alpha: f64) -> f64 {
    if !effect.is_finite()
        || !standard_error.is_finite()
        || standard_error <= 0.0
        || !alpha.is_finite()
        || alpha <= 0.0
        || alpha >= 1.0
    {
        return f64::NAN;
    }
    let z_crit = inv_norm_cdf(1.0 - alpha / 2.0);
    if !z_crit.is_finite() {
        return f64::NAN;
    }
    norm_cdf(effect.abs() / standard_error - z_crit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_sided_normal_p_matches_known_quantiles_and_handles_non_finite() {
        assert!((two_sided_normal_p(0.0) - 1.0).abs() < 1e-15);
        assert!((two_sided_normal_p(1.959_963_984_540_054) - 0.05).abs() < 1e-12);
        assert!((two_sided_normal_p(-1.959_963_984_540_054) - 0.05).abs() < 1e-12);
        assert!((two_sided_normal_p(2.575_829_303_548_900_4) - 0.01).abs() < 1e-12);
        assert!(two_sided_normal_p(f64::NAN).is_nan());
        assert!(two_sided_normal_p(f64::INFINITY).is_nan());
        assert!(two_sided_normal_p(f64::NEG_INFINITY).is_nan());
    }

    #[test]
    fn inv_norm_cdf_matches_erfc_roundtrip_and_nist_quantiles_across_full_domain() {
        let grid = [
            1e-15,
            1e-12,
            1e-9,
            1e-6,
            1e-3,
            0.01,
            0.02425,
            0.05,
            0.25,
            0.5,
            0.75,
            0.95,
            0.97575,
            0.99,
            1.0 - 1e-3,
            1.0 - 1e-6,
            1.0 - 1e-9,
            1.0 - 1e-12,
            1.0 - 1e-15,
        ];
        for &p in &grid {
            let z = inv_norm_cdf(p);
            assert!(z.is_finite(), "z must be finite for p={p}");
            // Verify round-trip via exact erfc tail formula.
            let p_rt = if p <= 0.5 {
                norm_cdf(z)
            } else {
                1.0 - norm_cdf(-z)
            };
            let rel_err = if p <= 0.5 {
                (p_rt - p).abs() / p
            } else {
                (p_rt - p).abs() / (1.0 - p)
            };
            assert!(
                rel_err < 1e-13,
                "round-trip tail error too large for p={p}: z={z}, p_rt={p_rt}, rel_err={rel_err}"
            );
        }
        // High-precision analytical / NIST standard-normal quantile anchors.
        let nist_refs = [
            (0.001, -3.090_232_306_167_813_6),
            (0.01, -2.326_347_874_040_840_8),
            (0.025, -1.959_963_984_540_054),
            (0.05, -1.644_853_626_951_472_2),
            (0.10, -1.281_551_565_544_600_4),
            (0.25, -0.674_489_750_196_081_7),
            (0.75, 0.674_489_750_196_081_7),
            (0.90, 1.281_551_565_544_600_4),
            (0.95, 1.644_853_626_951_472_2),
            (0.975, 1.959_963_984_540_054),
            (0.99, 2.326_347_874_040_840_8),
            (0.999, 3.090_232_306_167_813_6),
        ];
        for &(p, z_ref) in &nist_refs {
            let z = inv_norm_cdf(p);
            assert!(
                (z - z_ref).abs() < 1e-14,
                "NIST quantile mismatch for p={p}: got {z}, ref {z_ref}"
            );
        }
        // Symmetry: inv_norm_cdf(p_exact) == -inv_norm_cdf(1 - p_exact) for exact
        // IEEE-754 complementary pairs `(p_exact, q)` satisfying `p_exact + q == 1.0`.
        for &p in &[1e-12, 1e-6, 0.01, 0.1, 0.3] {
            let q = 1.0 - p;
            let p_exact = 1.0 - q;
            assert!(
                (inv_norm_cdf(p_exact) + inv_norm_cdf(q)).abs() < 1e-14,
                "symmetry mismatch for p_exact={p_exact}, q={q}: sum={}",
                inv_norm_cdf(p_exact) + inv_norm_cdf(q)
            );
        }
        // Boundary cases.
        assert_eq!(inv_norm_cdf(0.5), 0.0);
        assert_eq!(inv_norm_cdf(0.0), f64::NEG_INFINITY);
        assert_eq!(inv_norm_cdf(1.0), f64::INFINITY);
        assert!(inv_norm_cdf(-0.1).is_nan());
        assert!(inv_norm_cdf(1.1).is_nan());
        assert!(inv_norm_cdf(f64::NAN).is_nan());
    }

    #[test]
    fn bh_fdr_nan_safe_permutation_invariance_and_step_up_equivalence() {
        let mut rng = SplitMix64(0x0123_4567_89ab_cdef);
        for _ in 0..500 {
            let m = (rng.next_u64() % 10) as usize;
            let p: Vec<f64> = (0..m)
                .map(|_| (rng.next_u64() >> 11) as f64 / ((1u64 << 53) as f64))
                .collect();
            let q = bh_fdr_nan_safe(&p);
            assert_eq!(q.len(), m);

            // Reverse permutation must match reversed q-values bitwise.
            let p_rev: Vec<f64> = p.iter().copied().rev().collect();
            let q_rev = bh_fdr_nan_safe(&p_rev);
            for i in 0..m {
                assert_eq!(q[i].to_bits(), q_rev[m - 1 - i].to_bits());
            }

            // Step-up rejection equivalence at alpha = 0.05 and 0.25:
            // q_i <= alpha iff i belongs to the BH step-up rejection set {p_(1..=k_max)}.
            for &alpha in &[0.05, 0.25] {
                let mut sorted: Vec<(usize, f64)> = p.iter().copied().enumerate().collect();
                sorted.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
                let mut k_max = 0_usize;
                for (rank, &(_, pv)) in sorted.iter().enumerate() {
                    if pv <= alpha * ((rank + 1) as f64) / (m as f64) {
                        k_max = rank + 1;
                    }
                }
                let expected: HashSet<usize> =
                    sorted.iter().take(k_max).map(|(idx, _)| *idx).collect();
                for (i, &qi) in q.iter().enumerate() {
                    assert!((0.0..=1.0).contains(&qi));
                    assert!(qi + 1e-15 >= p[i]);
                    assert_eq!(qi <= alpha + 1e-15, expected.contains(&i));
                }
            }
        }
    }

    #[test]
    fn bh_fdr_nan_safe_step_up_exact_monotone_and_nan_preserving() {
        // Textbook example: p = [0.001, NaN, 0.04, 0.03, 0.5, NaN] -> m = 4
        // Sorted valid: (0, 0.001), (3, 0.03), (2, 0.04), (4, 0.5)
        // q_raw: 0.001*4/1=0.004, 0.03*4/2=0.06, 0.04*4/3=0.053333..., 0.5*4/4=0.5
        // Backward cummin: [0.004, 0.053333..., 0.053333..., 0.5]
        let p = [0.001, f64::NAN, 0.04, 0.03, 0.5, f64::INFINITY];
        let q = bh_fdr_nan_safe(&p);
        assert_eq!(q.len(), p.len());
        assert!((q[0] - 0.004).abs() < 1e-15);
        assert!(q[1].is_nan());
        assert!((q[2] - (0.04 * 4.0 / 3.0)).abs() < 1e-15);
        assert!((q[3] - (0.04 * 4.0 / 3.0)).abs() < 1e-15);
        assert!((q[4] - 0.5).abs() < 1e-15);
        assert!(q[5].is_nan());

        // Check monotonicity in sorted p-values and bounds [0, 1].
        let t_stats = [7.8, 3.0, 1.5, 0.2];
        let pvals: Vec<f64> = t_stats.iter().map(|&t| two_sided_normal_p(t)).collect();
        let qvals = bh_fdr_nan_safe(&pvals);
        for (&qv, &pv) in qvals.iter().zip(pvals.iter()) {
            assert!((0.0..=1.0).contains(&qv));
            assert!(qv + 1e-15 >= pv);
        }
        assert!(qvals[0] < 1e-6);
        assert!(qvals[3] > 0.5);
        for w in qvals.windows(2) {
            assert!(w[0] <= w[1] + 1e-15);
        }

        // All-NaN input returns all-NaN without panicking.
        let all_nan = bh_fdr_nan_safe(&[f64::NAN, f64::NAN]);
        assert!(all_nan.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn dsr_trial_penalty_skewness_kurtosis_and_edge_cases() {
        // Construct a synthetic return stream with positive drift.
        let mut rng = SplitMix64(12345);
        let mut rets = Vec::with_capacity(500);
        for _ in 0..500 {
            // Sum of 6 uniforms centered -> approximate Gaussian with mean 0.001, sd ~0.01.
            let mut u_sum = 0.0;
            for _ in 0..6 {
                u_sum += (rng.next_u64() as f64) / (u64::MAX as f64);
            }
            let z = (u_sum - 3.0) * (2.0_f64).sqrt();
            rets.push(0.0008 + 0.01 * z);
        }

        let d1 = deflated_sharpe_ratio(&rets, 1, &[], 252.0, None);
        let d10 = deflated_sharpe_ratio(&rets, 10, &[], 252.0, Some(0.5));
        let d100 = deflated_sharpe_ratio(&rets, 100, &[], 252.0, Some(0.5));

        assert_eq!(d1.n_obs, 500);
        assert_eq!(d1.n_trials, 1);
        assert_eq!(d1.sr_benchmark_ann, 0.0);
        assert!((0.0..=1.0).contains(&d1.dsr));
        // More trials -> strictly higher SR benchmark and strictly lower DSR.
        assert!(d10.sr_benchmark_ann > d1.sr_benchmark_ann);
        assert!(d100.sr_benchmark_ann > d10.sr_benchmark_ann);
        assert!(d1.dsr > d10.dsr);
        assert!(d10.dsr > d100.dsr);

        // Verify negative skewness penalizes DSR relative to positive skewness
        // with identical mean and variance (constructed via mirrored series).
        let neg_skew: Vec<f64> = (0..300)
            .map(|i| if i % 30 == 0 { -0.05 } else { 0.003 })
            .collect();
        let mean_ns = neg_skew.iter().sum::<f64>() / neg_skew.len() as f64;
        // Mirror around the mean so mean & variance match identically, skewness flips sign!
        let pos_skew: Vec<f64> = neg_skew.iter().map(|&r| 2.0 * mean_ns - r).collect();
        let d_neg = deflated_sharpe_ratio(&neg_skew, 1, &[], 252.0, None);
        let d_pos = deflated_sharpe_ratio(&pos_skew, 1, &[], 252.0, None);
        assert!((d_neg.sr_ann - d_pos.sr_ann).abs() < 1e-12);
        assert!((d_neg.skew + d_pos.skew).abs() < 1e-12);
        assert!((d_neg.excess_kurtosis - d_pos.excess_kurtosis).abs() < 1e-12);
        assert!(d_neg.skew < -2.0 && d_pos.skew > 2.0);
        // For positive SR, negative skew increases variance denominator -> lower DSR.
        assert!(d_neg.dsr < d_pos.dsr);

        // Edge cases: short series and zero variance return NaN cleanly.
        let short = deflated_sharpe_ratio(&[0.01, 0.02], 5, &[], 252.0, None);
        assert!(short.dsr.is_nan() && short.n_obs == 2);
        let flat = deflated_sharpe_ratio(&[0.0; 50], 5, &[], 252.0, None);
        assert!(flat.dsr.is_nan() && flat.n_obs == 50);

        // Risk-free broadcast vs pairwise alignment parity.
        let rf_vec = vec![0.0001; rets.len()];
        let d_bcast = deflated_sharpe_ratio(&rets, 5, &[0.0001], 252.0, Some(0.5));
        let d_pair = deflated_sharpe_ratio(&rets, 5, &rf_vec, 252.0, Some(0.5));
        assert!((d_bcast.dsr - d_pair.dsr).abs() < 1e-15);
    }

    #[test]
    fn cscv_pbo_determinism_true_winner_vs_overfit_strategies() {
        // Case 1: One genuine alpha strategy strictly dominates noise strategies in every block
        // -> PBO should be 0.0 (always top OOS rank) and exhaustive enumeration C(8,4) = 70.
        let t_len = 320;
        let mut rng = SplitMix64(777);
        let mut matrix_true = vec![vec![0.0; t_len]; 6];
        for t in 0..t_len {
            let mut u = 0.0;
            for _ in 0..4 {
                u += (rng.next_u64() as f64) / (u64::MAX as f64) - 0.5;
            }
            // Strategy 0 has strong persistent positive drift across all subperiods.
            matrix_true[0][t] = 0.006 + 0.004 * u;
            for strat in matrix_true.iter_mut().skip(1) {
                let mut un = 0.0;
                for _ in 0..4 {
                    un += (rng.next_u64() as f64) / (u64::MAX as f64) - 0.5;
                }
                strat[t] = -0.001 + 0.012 * un;
            }
        }
        let res_true = probability_of_backtest_overfitting(&matrix_true, 8, 2000, 42, &[], 252.0);
        assert_eq!(res_true.n_combos, 70);
        assert_eq!(res_true.n_subperiods, 8);
        assert_eq!(res_true.n_strategies, 6);
        assert_eq!(res_true.pbo, 0.0);
        assert!(res_true.logit_median > 1.0);

        // Case 2: Purely overfit strategies — strategy k only wins in subperiod k and loses elsewhere.
        // Whenever IS includes more of strategy k's spike blocks, OOS has none -> PBO near 1.0!
        let s = 8;
        let blk = 20;
        let mut matrix_overfit = vec![vec![-0.002; s * blk]; s];
        for (k, strat) in matrix_overfit.iter_mut().enumerate().take(s) {
            for j in 0..blk {
                // Alternate small jitter so variance is strictly positive in every split.
                let jitter = if j % 2 == 0 { 0.0005 } else { -0.0005 };
                strat[k * blk + j] = 0.04 + jitter;
            }
            for b in 0..s {
                if b != k {
                    for j in 0..blk {
                        let jitter = if j % 2 == 0 { 0.0005 } else { -0.0005 };
                        strat[b * blk + j] = -0.002 + jitter;
                    }
                }
            }
        }
        let res_overfit =
            probability_of_backtest_overfitting(&matrix_overfit, s, 2000, 42, &[], 252.0);
        assert_eq!(res_overfit.n_combos, 70);
        assert!(
            res_overfit.pbo > 0.9,
            "overfit strategies should have PBO > 0.9, got {}",
            res_overfit.pbo
        );
        assert!(res_overfit.logit_median < 0.0);

        // Case 3: Subsampled determinism (S = 16 -> C(16,8) = 12870 > max_combos = 200).
        let res_a = probability_of_backtest_overfitting(&matrix_true, 16, 200, 99, &[], 252.0);
        let res_b = probability_of_backtest_overfitting(&matrix_true, 16, 200, 99, &[], 252.0);
        assert_eq!(res_a.n_combos, 200);
        assert_eq!(res_a.pbo.to_bits(), res_b.pbo.to_bits());
        assert_eq!(res_a.logit_median.to_bits(), res_b.logit_median.to_bits());
        assert_eq!(res_a.logit_mean.to_bits(), res_b.logit_mean.to_bits());

        // Edge cases: invalid inputs return NaN cleanly with n_combos == 0.
        let bad_n = probability_of_backtest_overfitting(&[vec![0.01; 40]], 4, 100, 1, &[], 252.0);
        assert!(bad_n.pbo.is_nan() && bad_n.n_combos == 0);
        let bad_odd = probability_of_backtest_overfitting(&matrix_true, 7, 100, 1, &[], 252.0);
        assert!(bad_odd.pbo.is_nan() && bad_odd.n_combos == 0);
        let bad_short = probability_of_backtest_overfitting(
            &[vec![0.01; 6], vec![0.02; 6]],
            4,
            100,
            1,
            &[],
            252.0,
        );
        assert!(bad_short.pbo.is_nan() && bad_short.n_combos == 0);
    }

    #[test]
    fn directional_p_values_by_fdr_moment_dsr_and_statistical_power() {
        // Directional p-values: exact symmetry and fail-closed unknown alternative.
        let z = 1.959_963_984_540_054;
        assert!((normal_p_value(z, "two-sided") - 0.05).abs() < 1e-14);
        assert!((normal_p_value(z, "greater") - 0.025).abs() < 1e-14);
        assert!((normal_p_value(-z, "greater") - 0.975).abs() < 1e-14);
        assert!((normal_p_value(-z, "less") - 0.025).abs() < 1e-14);
        assert!((normal_p_value(z, "less") - 0.975).abs() < 1e-14);
        assert!(normal_p_value(z, "invalid").is_nan());
        assert!(normal_p_value(f64::NAN, "greater").is_nan());
        // Tail-cancellation free far out in the right tail.
        assert!(one_sided_normal_p(8.5) > 0.0 && one_sided_normal_p(8.5) < 1e-16);

        // BY-FDR dominates BH-FDR by harmonic sum H_m = sum_{k=1..=m} 1/k and preserves NaN.
        let p = [0.001, f64::NAN, 0.04, 0.03, 0.5, f64::INFINITY];
        let q_bh = bh_fdr_nan_safe(&p);
        let q_by = by_fdr_nan_safe(&p);
        let h4 = 1.0 + 0.5 + 1.0 / 3.0 + 0.25;
        assert!(q_by[1].is_nan() && q_by[5].is_nan());
        assert!((q_by[0] - (0.001 * 4.0 * h4)).abs() < 1e-15);
        assert!((q_by[2] - (0.04 * 4.0 * h4 / 3.0)).abs() < 1e-15);
        assert!((q_by[3] - (0.04 * 4.0 * h4 / 3.0)).abs() < 1e-15);
        assert!((q_by[4] - 1.0).abs() < 1e-15);
        for (&bh, &by) in q_bh.iter().zip(&q_by) {
            if bh.is_finite() {
                assert!(by + 1e-15 >= bh);
            }
        }
        assert!(by_fdr_nan_safe(&[f64::NAN]).iter().all(|v| v.is_nan()));

        // Moment DSR parity with raw-return DSR.
        let rets: Vec<f64> = (0..120)
            .map(|i| 0.0015 + 0.005 * if i % 3 == 0 { 1.0 } else { -0.4 })
            .collect();
        let raw = deflated_sharpe_ratio(&rets, 12, &[], 252.0, Some(0.6));
        let from_mom = deflated_sharpe_from_moments(
            raw.sr_ann,
            raw.skew,
            raw.excess_kurtosis,
            raw.n_obs,
            12,
            252.0,
            Some(0.6),
        );
        assert_eq!(raw.dsr.to_bits(), from_mom.dsr.to_bits());
        assert_eq!(
            raw.sr_benchmark_ann.to_bits(),
            from_mom.sr_benchmark_ann.to_bits()
        );
        assert!(
            deflated_sharpe_from_moments(1.0, 0.0, 0.0, 2, 5, 252.0, None)
                .dsr
                .is_nan()
        );
        assert!(
            deflated_sharpe_from_moments(1.0, 0.0, 0.0, 100, 5, 252.0, Some(-0.1))
                .dsr
                .is_nan()
        );

        // Statistical power matches MDE algebraic inverse: at effect = (z_{1-alpha/2} + z_{0.8}) * se -> 0.80.
        let alpha = 0.05;
        let se = 0.01;
        let mde_80 = (inv_norm_cdf(1.0 - alpha / 2.0) + inv_norm_cdf(0.80)) * se;
        assert!((statistical_power(mde_80, se, alpha) - 0.80).abs() < 1e-14);
        assert!((statistical_power(-mde_80, se, alpha) - 0.80).abs() < 1e-14);
        assert!(statistical_power(0.05, 0.0, alpha).is_nan());
        assert!(statistical_power(0.05, se, 0.0).is_nan());
        assert!(statistical_power(0.05, se, 1.0).is_nan());
        assert!(statistical_power(f64::NAN, se, alpha).is_nan());
    }
}
