//! Multiple-testing governance primitives (AF-048):
//! - Two-sided normal p-value from t-statistic (`two_sided_normal_p`)
//! - NaN-safe Benjamini-Hochberg step-up FDR q-values (`bh_fdr_nan_safe`)
//! - High-precision inverse standard normal CDF (`inv_norm_cdf`)
//! - Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (`deflated_sharpe_ratio`)
//! - Bailey et al. (2015) CSCV Probability of Backtest Overfitting
//!   (`probability_of_backtest_overfitting`)

use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::f64::consts::{E, EULER_GAMMA, FRAC_1_SQRT_2, PI};

/// Two-sided normal p-value `2 * (1 - Phi(|t_stat|)) = erfc(|t_stat| / sqrt(2))`.
///
/// Returns `f64::NAN` if `t_stat` is non-finite.
pub fn two_sided_normal_p(t_stat: f64) -> f64 {
    if !t_stat.is_finite() {
        return f64::NAN;
    }
    libm::erfc(t_stat.abs() * FRAC_1_SQRT_2)
}

/// NaN-safe Benjamini-Hochberg step-up FDR adjusted q-values.
///
/// Non-finite (`NaN` / `±Inf`) entries are excluded from the family size `m` and
/// remain `f64::NAN` at their original indices. Valid entries are sorted ascending,
/// scaled by `m / rank`, adjusted via backward cumulative minimum to guarantee
/// monotonicity in sorted p-values, and clamped to `[0.0, 1.0]`.
pub fn bh_fdr_nan_safe(pvalues: &[f64]) -> Vec<f64> {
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
    let mut running_min = f64::INFINITY;
    for k in (0..m).rev() {
        let rank = (k + 1) as f64;
        let q_raw = valid[k].1 * m_f / rank;
        if q_raw < running_min {
            running_min = q_raw;
        }
        out[valid[k].0] = running_min.clamp(0.0, 1.0);
    }
    out
}

/// High-precision inverse standard normal CDF `Phi^{-1}(p)`.
///
/// Uses Peter Acklam's rational approximation followed by one Halley refinement
/// step backed by `libm::erfc`, achieving `< 1e-14` absolute error across
/// `(1e-15, 1 - 1e-15)`.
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

    // Acklam rational approximation coefficients.
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];

    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // One Halley refinement step using tail-accurate residual Phi(x) - p:
    // - For p <= 0.5: Phi(x) - p = 0.5 * erfc(-x / sqrt(2)) - p
    // - For p >  0.5: Phi(x) - p = (1 - p) - 0.5 * erfc(x / sqrt(2))
    let err = if p <= 0.5 {
        0.5 * libm::erfc(-x * FRAC_1_SQRT_2) - p
    } else {
        (1.0 - p) - 0.5 * libm::erfc(x * FRAC_1_SQRT_2)
    };
    let sqrt_2pi = (2.0 * PI).sqrt();
    let u = err * sqrt_2pi * (0.5 * x * x).exp();
    let denom = 1.0 + 0.5 * x * u;
    if u.is_finite() && denom.is_finite() && denom.abs() > 1e-15 {
        x -= u / denom;
    }
    x
}

/// Output of Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR).
#[derive(Debug, Clone, Serialize, Deserialize)]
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

/// Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR).
///
/// Adjusts the observed Sharpe ratio for non-normal skewness/kurtosis and for
/// multiple-testing selection bias across `n_trials` strategy trials.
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

    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut s4 = 0.0_f64;
    for &x in &ex {
        let d = x - mean;
        let d2 = d * d;
        s2 += d2;
        s3 += d2 * d;
        s4 += d2 * d2;
    }

    let sample_var = s2 / ((t_len - 1) as f64);
    let sample_std = sample_var.sqrt();
    if !sample_std.is_finite() || sample_std <= 1e-15 {
        return nan_dsr(t_len, eff_trials);
    }

    let sqrt_p = periods_per_year.sqrt();
    let sr = mean / sample_std;
    let sr_ann = sr * sqrt_p;

    // Population central moments.
    let m2 = s2 / t_f;
    let m3 = s3 / t_f;
    let m4 = s4 / t_f;
    let g3 = m3 / m2.powf(1.5);
    let k = m4 / (m2 * m2);
    let excess_kurtosis = k - 3.0;

    let sr_star = if eff_trials <= 1 {
        0.0
    } else {
        let std_sr_per_period = sr_trials_std_ann.unwrap_or(1.0) / sqrt_p;
        let n_f = eff_trials as f64;
        let z1 = inv_norm_cdf(1.0 - 1.0 / n_f);
        let z2 = inv_norm_cdf(1.0 - 1.0 / (n_f * E));
        std_sr_per_period * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)
    };
    let sr_benchmark_ann = sr_star * sqrt_p;

    let denom_sq = (1.0 - g3 * sr + ((k - 1.0) / 4.0) * sr * sr).max(1e-12);
    let z = (sr - sr_star) * ((t_len - 1) as f64).sqrt() / denom_sq.sqrt();
    let dsr = (0.5 * libm::erfc(-z * FRAC_1_SQRT_2)).clamp(0.0, 1.0);

    DsrResult {
        dsr,
        sr_ann,
        sr_benchmark_ann,
        skew: g3,
        excess_kurtosis,
        n_obs: t_len,
        n_trials: eff_trials,
    }
}

/// Output of Bailey et al. (2015) CSCV Probability of Backtest Overfitting (PBO).
#[derive(Debug, Clone, Serialize, Deserialize)]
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

#[cfg(test)]
mod tests {
    use super::*;
    use statrs::distribution::{ContinuousCDF, Normal};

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
    fn inv_norm_cdf_matches_erfc_roundtrip_and_statrs_across_full_domain() {
        let std_norm = Normal::new(0.0, 1.0).expect("valid standard normal");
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
                0.5 * libm::erfc(-z * FRAC_1_SQRT_2)
            } else {
                1.0 - 0.5 * libm::erfc(z * FRAC_1_SQRT_2)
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
            // Cross-check against statrs inverse_cdf in its well-conditioned interior.
            if (1e-12..=1.0 - 1e-12).contains(&p) {
                let z_ref = std_norm.inverse_cdf(p);
                assert!(
                    (z - z_ref).abs() < 1e-12,
                    "statrs mismatch for p={p}: got {z}, ref {z_ref}"
                );
            }
        }
        // Symmetry: inv_norm_cdf(p) == -inv_norm_cdf(1 - p).
        for &p in &[1e-12, 1e-6, 0.01, 0.1, 0.3] {
            assert!((inv_norm_cdf(p) + inv_norm_cdf(1.0 - p)).abs() < 1e-14);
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
}
