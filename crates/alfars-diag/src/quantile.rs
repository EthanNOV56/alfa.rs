//! Quantile bucket assignment, decile geometry, Patton-Timmermann MR stationary
//! bootstrap, role classification, and active-excess summaries (ADR-016).
//!
//! Strictly depends on `{error, stats}`, L0a `alfars-core`, `chrono`, and `serde`
//! (zero `alfars-book`, zero `alfars-expr`, zero `alfars-mine`, orthogonal to
//! `performance` and `ic`).

use alfars_core::time::{Date, TradingDate};
use serde::{Deserialize, Serialize};

use crate::error::DiagError;
use crate::stats::{average_ranks, pearson_corr};

const TRADING_DAYS_PER_YEAR: f64 = 252.0;

/// Deterministic domain-separation tag for full-sample MR stationary bootstrap.
pub const MR_SLICE_TAG_FULL: u64 = 0x243f_6a88_85a3_08d3;
/// Deterministic domain-separation tag for in-sample MR stationary bootstrap.
pub const MR_SLICE_TAG_IS: u64 = 0x1319_8a2e_0370_7344;
/// Deterministic domain-separation tag for out-of-sample MR stationary bootstrap.
pub const MR_SLICE_TAG_OOS: u64 = 0xa409_3822_299f_31d0;

/// Self-contained 11-line FNV-1a + SplitMix64 hash over `(date_days, symbol)` used to
/// break exact cross-sectional ties without ticker-prefix bias (bit-identical to
/// `alfars-book::heuristic::tie_break_hash`, with zero `alfars-book` dependency).
fn tie_break_hash(date_days: u32, symbol: &str) -> u64 {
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

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Self-contained 6-line deterministic `xorshift64*` PRNG (bit-identical to
/// `alfars-mine::gp::xorshift64`, with zero L2 -> L3 `alfars-mine` dependency).
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

fn format_trading_ymd(td: TradingDate) -> String {
    Date::try_from(td)
        .ok()
        .and_then(|d| chrono::NaiveDate::try_from(d).ok())
        .map(|nd| nd.format("%Y-%m-%d").to_string())
        .unwrap_or_else(|| format!("day-{}", td.days()))
}

/// Policy when a quantile rebalance day has fewer than `groups` valid instruments (`AF-097`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantileMinObsPolicy {
    #[default]
    Raise,
    SkipDay,
}

/// Cross-sectional valid-breadth coverage across active quantile backtest sessions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantileCoverage {
    pub active_days: usize,
    pub valid_min: usize,
    pub valid_median: f64,
    pub valid_max: usize,
}

/// Compact 1-byte-per-cell quantile bucket assignment (`0` = unassigned/warmup/invalid,
/// `1..=groups` = 1-based bucket) plus per-day inverse bucket sizes `1.0 / sz` and
/// carry-forward skip mask.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantileAssignment {
    pub n_dates: usize,
    pub n_assets: usize,
    pub groups: usize,
    pub start_t: usize,
    pub group_of: Vec<u8>,
    pub group_inv_size: Vec<f64>,
    pub skip_rebalance: Vec<bool>,
}

impl QuantileAssignment {
    /// Heap allocation bytes retained by `group_of` and `group_inv_size`.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        (self.group_of.capacity() as u64)
            .saturating_add((self.group_inv_size.capacity() as u64).saturating_mul(8))
    }

    /// Materialize dense `n_dates * n_assets` equal-weight matrix for 0-based quantile `g`.
    #[must_use]
    pub fn materialize_group(&self, g: usize) -> Vec<f64> {
        let Some(cells) = self.n_dates.checked_mul(self.n_assets) else {
            return Vec::new();
        };
        let mut out = vec![0.0_f64; cells];
        if g >= self.groups || self.group_of.len() < cells {
            return out;
        }
        let tag = (g + 1) as u8;
        for t in self.start_t..self.n_dates {
            let Some(&w_val) = t
                .checked_mul(self.groups)
                .and_then(|off| self.group_inv_size.get(off + g))
            else {
                break;
            };
            if w_val == 0.0 {
                continue;
            }
            let row_off = t * self.n_assets;
            let row_tags = &self.group_of[row_off..row_off + self.n_assets];
            let row_out = &mut out[row_off..row_off + self.n_assets];
            for (dst, &cell_tag) in row_out.iter_mut().zip(row_tags.iter()) {
                if cell_tag == tag {
                    *dst = w_val;
                }
            }
        }
        out
    }

    /// Materialize dense `Q{groups} - Q1` (`+1 / -1`) long-short weight matrix.
    #[must_use]
    pub fn materialize_ls(&self) -> Vec<f64> {
        let Some(cells) = self.n_dates.checked_mul(self.n_assets) else {
            return Vec::new();
        };
        let mut out = vec![0.0_f64; cells];
        if self.groups < 2 || self.group_of.len() < cells {
            return out;
        }
        let low_tag = 1u8;
        let high_tag = self.groups as u8;
        let last_g = self.groups - 1;
        for t in self.start_t..self.n_dates {
            let Some(g_off) = t.checked_mul(self.groups) else {
                break;
            };
            let (Some(&w_low), Some(&w_high)) = (
                self.group_inv_size.get(g_off),
                self.group_inv_size.get(g_off + last_g),
            ) else {
                break;
            };
            let row_off = t * self.n_assets;
            let row_tags = &self.group_of[row_off..row_off + self.n_assets];
            let row_out = &mut out[row_off..row_off + self.n_assets];
            for (dst, &cell_tag) in row_out.iter_mut().zip(row_tags.iter()) {
                if cell_tag == low_tag {
                    *dst = -w_low;
                } else if cell_tag == high_tag {
                    *dst = w_high;
                }
            }
        }
        out
    }

    /// Materialize dense `Q1 - Q{groups}` (`+1 / -1`) reverse long-short weight matrix.
    #[must_use]
    pub fn materialize_ls_reverse(&self) -> Vec<f64> {
        let Some(cells) = self.n_dates.checked_mul(self.n_assets) else {
            return Vec::new();
        };
        let mut out = vec![0.0_f64; cells];
        if self.groups < 2 || self.group_of.len() < cells {
            return out;
        }
        let low_tag = 1u8;
        let high_tag = self.groups as u8;
        let last_g = self.groups - 1;
        for t in self.start_t..self.n_dates {
            let Some(g_off) = t.checked_mul(self.groups) else {
                break;
            };
            let (Some(&w_low), Some(&w_high)) = (
                self.group_inv_size.get(g_off),
                self.group_inv_size.get(g_off + last_g),
            ) else {
                break;
            };
            let row_off = t * self.n_assets;
            let row_tags = &self.group_of[row_off..row_off + self.n_assets];
            let row_out = &mut out[row_off..row_off + self.n_assets];
            for (dst, &cell_tag) in row_out.iter_mut().zip(row_tags.iter()) {
                if cell_tag == low_tag {
                    *dst = w_low;
                } else if cell_tag == high_tag {
                    *dst = -w_high;
                }
            }
        }
        out
    }
}

/// Partition a cross-sectional signal matrix `(n_dates x n_assets)` into `groups` (`2..=255`)
/// equal-weight quantile buckets (`Q1` = lowest score .. `Q{groups}` = highest) with
/// canonical `-0.0 -> +0.0` normalization, deterministic FNV-1a/SplitMix64 `(date, symbol)`
/// tie-breaking, `rebalance_every` carry-forward, `auto_warmup`, optional `(close, exec)`
/// priceability filtering, and [`QuantileMinObsPolicy`].
#[allow(
    clippy::too_many_arguments,
    reason = "Canonical quantile bucket assignment contract preserving t2_weights caller parameters"
)]
pub fn build_quantile_assignment(
    dates: &[TradingDate],
    values: &[f64],
    valid_mask: &[bool],
    symbols: &[String],
    n_dates: usize,
    n_assets: usize,
    groups: usize,
    rebalance_every: usize,
    warmup: usize,
    auto_warmup: bool,
    price_filter: Option<(&[f64], &[f64])>,
    factor_name: Option<&str>,
    min_obs_policy: QuantileMinObsPolicy,
) -> Result<(QuantileAssignment, QuantileCoverage), DiagError> {
    let f_prefix = factor_name
        .map(|n| format!("factor {n:?}: "))
        .unwrap_or_default();
    if !(2..=255).contains(&groups) {
        return Err(DiagError::InvalidParameter(format!(
            "{f_prefix}quantile backtest requires groups in 2..=255"
        )));
    }
    if rebalance_every == 0 {
        return Err(DiagError::InvalidParameter(format!(
            "{f_prefix}rebalance_every must be >= 1"
        )));
    }
    let cells = n_dates.checked_mul(n_assets).ok_or_else(|| {
        DiagError::InvalidParameter(format!("{f_prefix}quantile weights D*N overflow"))
    })?;
    if n_dates < 2
        || n_assets == 0
        || dates.len() != n_dates
        || symbols.len() != n_assets
        || values.len() != cells
        || valid_mask.len() != cells
    {
        return Err(DiagError::InvalidParameter(format!(
            "{f_prefix}quantile backtest requires >= 2 dates and matching D*N values"
        )));
    }
    if let Some((close, exec)) = price_filter
        && (close.len() != cells || exec.len() != cells)
    {
        return Err(DiagError::InvalidParameter(format!(
            "{f_prefix}quantile price filter slices must match D*N shape"
        )));
    }
    let min_start_t = warmup.max(1);
    if min_start_t >= n_dates {
        return Err(DiagError::InvalidParameter(format!(
            "{f_prefix}quantile warmup/active_start ({min_start_t}) leaves no active dates (n_dates={n_dates})"
        )));
    }

    let price_ok = |idx: usize| -> bool {
        match price_filter {
            Some((close, exec)) => {
                close[idx].is_finite()
                    && close[idx] > 0.0
                    && exec[idx].is_finite()
                    && exec[idx] > 0.0
            }
            None => true,
        }
    };

    let start_t = if auto_warmup {
        let mut found = None;
        for t in min_start_t..n_dates {
            let row_off = t * n_assets;
            let count = (0..n_assets)
                .filter(|&i| {
                    let idx = row_off + i;
                    valid_mask[idx] && values[idx].is_finite() && price_ok(idx)
                })
                .count();
            if count >= groups {
                found = Some(t);
                break;
            }
        }
        found.ok_or_else(|| {
            let start_date_str = format_trading_ymd(dates[min_start_t]);
            DiagError::InvalidParameter(format!(
                "{f_prefix}quantile backtest found no session >= trade_date={start_date_str} with at least groups={groups} valid priceable instruments"
            ))
        })?
    } else {
        min_start_t
    };

    let mut group_of = vec![0u8; cells];
    let mut group_inv_size = vec![0.0_f64; n_dates * groups];
    let mut skip_rebalance = vec![false; n_dates];
    let mut prev_rebal_t: Option<usize> = None;
    let mut active_day = 0usize;
    let mut valid_counts: Vec<usize> = Vec::with_capacity(n_dates - start_t);
    let mut candidates: Vec<(f64, usize)> = Vec::with_capacity(n_assets);

    for t in start_t..n_dates {
        let row_off = t * n_assets;
        candidates.clear();
        for i in 0..n_assets {
            let idx = row_off + i;
            let v = values[idx];
            if valid_mask[idx] && v.is_finite() && price_ok(idx) {
                // Canonicalize IEEE signed zero (-0.0 == +0.0) before total_cmp (F5).
                let canon = if v == 0.0 { 0.0 } else { v };
                candidates.push((canon, i));
            }
        }
        let m = candidates.len();
        valid_counts.push(m);

        if let Some(prev_t) = prev_rebal_t
            && !active_day.is_multiple_of(rebalance_every)
        {
            let prev_off = prev_t * n_assets;
            group_of.copy_within(prev_off..prev_off + n_assets, row_off);
            let prev_g_off = prev_t * groups;
            group_inv_size.copy_within(prev_g_off..prev_g_off + groups, t * groups);
            skip_rebalance[t] = true;
            active_day += 1;
            continue;
        }

        if m < groups {
            match min_obs_policy {
                QuantileMinObsPolicy::Raise => {
                    let trade_date = format_trading_ymd(dates[t]);
                    return Err(DiagError::InvalidParameter(format!(
                        "{f_prefix}quantile backtest on trade_date={trade_date} has only {m} valid instruments (< groups={groups})"
                    )));
                }
                QuantileMinObsPolicy::SkipDay => {
                    if let Some(prev_t) = prev_rebal_t {
                        let prev_off = prev_t * n_assets;
                        group_of.copy_within(prev_off..prev_off + n_assets, row_off);
                        let prev_g_off = prev_t * groups;
                        group_inv_size.copy_within(prev_g_off..prev_g_off + groups, t * groups);
                        skip_rebalance[t] = true;
                    }
                    active_day += 1;
                    continue;
                }
            }
        }

        // Ascending order: Q1 (index 0) = lowest score, Q{groups} = highest.
        // Deterministic hash tie-breaking over (date, symbol) avoids systematic
        // SZ-vs-SH ticker-prefix bias on binary or discrete factors (CR-205).
        let day_days = Date::try_from(dates[t])
            .map_err(|_| {
                DiagError::InvalidParameter("quantile backtest date out of civil Date range".into())
            })?
            .days();
        candidates.sort_by(|a, b| {
            a.0.total_cmp(&b.0).then_with(|| {
                tie_break_hash(day_days, &symbols[a.1])
                    .cmp(&tie_break_hash(day_days, &symbols[b.1]))
                    .then_with(|| symbols[a.1].cmp(&symbols[b.1]))
            })
        });

        let base = m / groups;
        let rem = m % groups;
        let mut cursor = 0usize;
        for g in 0..groups {
            let sz = base + usize::from(g < rem);
            let tag = (g + 1) as u8;
            group_inv_size[t * groups + g] = 1.0 / (sz as f64);
            for &(_, idx) in &candidates[cursor..cursor + sz] {
                group_of[row_off + idx] = tag;
            }
            cursor += sz;
        }
        prev_rebal_t = Some(t);
        active_day += 1;
    }

    if prev_rebal_t.is_none() {
        let start_date_str = format_trading_ymd(dates[start_t]);
        return Err(DiagError::InvalidParameter(format!(
            "{f_prefix}quantile backtest found no rebalance session >= trade_date={start_date_str} with at least groups={groups} valid priceable instruments"
        )));
    }

    valid_counts.sort_unstable();
    let n_active = valid_counts.len();
    let median = if n_active % 2 == 1 {
        valid_counts[n_active / 2] as f64
    } else {
        0.5 * ((valid_counts[n_active / 2 - 1] + valid_counts[n_active / 2]) as f64)
    };
    let coverage = QuantileCoverage {
        active_days: n_active,
        valid_min: valid_counts[0],
        valid_median: median,
        valid_max: valid_counts[n_active - 1],
    };
    Ok((
        QuantileAssignment {
            n_dates,
            n_assets,
            groups,
            start_t,
            group_of,
            group_inv_size,
            skip_rebalance,
        },
        coverage,
    ))
}

/// Threshold parameters for 7-variant decile role classification (`CR-206 D-1`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RoleThresholds {
    pub min_daily_icir: f64,
    pub min_mono: f64,
    pub min_long_share: f64,
    pub max_short_share: f64,
}

impl Default for RoleThresholds {
    fn default() -> Self {
        Self {
            min_daily_icir: 0.15,
            min_mono: 0.70,
            min_long_share: 0.48,
            max_short_share: 0.35,
        }
    }
}

impl RoleThresholds {
    /// Validate finiteness and domain bounds (`min_daily_icir >= 0`, `min_mono in (-1, 1]`,
    /// `0 <= max_short_share < min_long_share <= 1`), returning [`DiagError::InvalidParameter`].
    pub fn validate(&self) -> Result<(), DiagError> {
        for (name, val) in [
            ("min_daily_icir", self.min_daily_icir),
            ("min_mono", self.min_mono),
            ("min_long_share", self.min_long_share),
            ("max_short_share", self.max_short_share),
        ] {
            if !val.is_finite() {
                return Err(DiagError::InvalidParameter(format!(
                    "role_thresholds.{name} must be finite (got {val})"
                )));
            }
        }
        if self.min_daily_icir < 0.0 {
            return Err(DiagError::InvalidParameter(format!(
                "role_thresholds.min_daily_icir must be >= 0.0 (got {})",
                self.min_daily_icir
            )));
        }
        if !(self.min_mono > -1.0 && self.min_mono <= 1.0) {
            return Err(DiagError::InvalidParameter(format!(
                "role_thresholds.min_mono must be in (-1.0, 1.0] (got {})",
                self.min_mono
            )));
        }
        if !(0.0 <= self.max_short_share
            && self.max_short_share < self.min_long_share
            && self.min_long_share <= 1.0)
        {
            return Err(DiagError::InvalidParameter(format!(
                "role_thresholds requires 0.0 <= max_short_share < min_long_share <= 1.0 (got max_short_share={}, min_long_share={})",
                self.max_short_share, self.min_long_share
            )));
        }
        Ok(())
    }
}

/// 7-variant mutually-exclusive decile role taxonomy (`CR-206 D-1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecileRole {
    Inverted,
    Weak,
    HeadCollapse,
    Nonlinear,
    ShortScreen,
    Balanced,
    LongAlpha,
}

/// Cross-decile monotonicity, linearity, spread concentration, and MR bootstrap summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecileGeometrySummary {
    pub groups: usize,
    pub spearman_mono: f64,
    pub linearity_r2: f64,
    pub step_pos_rate: f64,
    pub spread_gross_ann: f64,
    pub top_step_gross_ann: f64,
    pub ew_decile_mean_gross_ann: f64,
    pub long_share: Option<f64>,
    pub top_gap: Option<f64>,
    pub mr_pvalue: Option<f64>,
    pub mr_studentized_pvalue: Option<f64>,
}

/// Full / IS / OOS decile geometry block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecileGeometryBlock {
    pub full: DecileGeometrySummary,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_summary: Option<DecileGeometrySummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub oos_summary: Option<DecileGeometrySummary>,
}

/// Scalar performance summary for one quantile period slice.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantileSliceSummary {
    pub active_days: usize,
    pub total_return: f64,
    pub ann_return: f64,
    pub ann_vol: f64,
    pub sharpe: f64,
    pub max_drawdown: f64,
    pub calmar: f64,
    pub avg_daily_turnover: f64,
    pub ann_turnover: f64,
}

/// Long-only top-decile excess performance versus the equal-weight universe benchmark.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LongOnlyExcessSummary {
    pub top_leg: String,
    pub active_days: usize,
    pub top_net_ann: f64,
    pub top_gross_ann: f64,
    pub top_net_sharpe: f64,
    pub top_gross_sharpe: f64,
    pub top_avg_daily_turnover: f64,
    pub bot_net_ann: f64,
    pub bot_gross_ann: f64,
    pub ew_gross_ann: f64,
    pub excess_gross_ann: f64,
    pub excess_net_ann: f64,
    pub active_gross_ann: f64,
    pub active_gross_te: f64,
    pub active_gross_ir: f64,
    pub active_gross_max_drawdown: f64,
    pub active_net_ann: f64,
    pub active_net_te: f64,
    pub active_net_ir: f64,
    pub active_net_max_drawdown: f64,
}

/// Borrowed input bundle for optional Patton-Timmermann MR stationary bootstrap inside
/// [`compute_decile_geometry`].
#[derive(Debug, Clone, Copy)]
pub struct MrBootstrapInput<'a> {
    pub daily: &'a [&'a [f64]],
    pub reps: usize,
    pub block_len: f64,
    pub seed: u64,
    pub slice_tag: u64,
}

/// Patton & Timmermann (2010) Monotonicity Relationship (MR) test via Politis & Romano
/// (1994) circular stationary bootstrap over oriented daily gross decile return slices
/// `oriented_daily[0..G][0..T]`.
///
/// Returns `(Some(mr_pvalue), mr_studentized_pvalue)` (or `(None, None)` if `reps == 0` or
/// `T < 2`). Rejects non-finite/non-positive `block_len`, `G < 2`, mismatched slice lengths,
/// or non-finite spreads with [`DiagError::InvalidParameter`].
pub fn compute_mr_stationary_bootstrap(
    oriented_daily: &[&[f64]],
    reps: usize,
    block_len: f64,
    seed: u64,
    slice_tag: u64,
) -> Result<(Option<f64>, Option<f64>), DiagError> {
    if !block_len.is_finite() || block_len <= 0.0 {
        return Err(DiagError::InvalidParameter(format!(
            "mr_block_len must be finite positive (got {block_len})"
        )));
    }
    let g = oriented_daily.len();
    if g < 2 {
        return Err(DiagError::InvalidParameter(
            "MR bootstrap requires at least 2 decile groups".into(),
        ));
    }
    let t_len = oriented_daily[0].len();
    if oriented_daily.iter().any(|s| s.len() != t_len) {
        return Err(DiagError::InvalidParameter(
            "MR bootstrap decile daily return slices must have equal length".into(),
        ));
    }
    if reps == 0 || t_len < 2 {
        return Ok((None, None));
    }

    let n_spreads = g - 1;
    let mut spreads = vec![0.0_f64; t_len * n_spreads];
    let mut obs = vec![0.0_f64; n_spreads];
    let inv_t = 1.0 / (t_len as f64);
    for t in 0..t_len {
        let row_off = t * n_spreads;
        for j in 0..n_spreads {
            let d = oriented_daily[j + 1][t] - oriented_daily[j][t];
            if !d.is_finite() {
                return Err(DiagError::InvalidParameter(format!(
                    "MR bootstrap encountered non-finite daily spread (t={t}, j={j})"
                )));
            }
            spreads[row_off + j] = d;
            obs[j] += d;
        }
    }
    for v in &mut obs {
        *v *= inv_t;
    }

    let q = (1.0 / block_len).min(1.0);
    let mut state = splitmix64(seed ^ slice_tag);
    if state == 0 {
        state = 0x9e37_79b9_7f4a_7c15;
    }
    let scale_u53 = 1.0 / ((1u64 << 53) as f64);

    let mut centered = vec![0.0_f64; reps * n_spreads];
    let mut acc = vec![0.0_f64; n_spreads];
    for b in 0..reps {
        acc.fill(0.0);
        let mut idx = (xorshift64(&mut state) as usize) % t_len;
        let first_row = &spreads[idx * n_spreads..(idx + 1) * n_spreads];
        for j in 0..n_spreads {
            acc[j] += first_row[j];
        }
        for _ in 1..t_len {
            let u = ((xorshift64(&mut state) >> 11) as f64) * scale_u53;
            if u < q {
                idx = (xorshift64(&mut state) as usize) % t_len;
            } else {
                idx += 1;
                if idx == t_len {
                    idx = 0;
                }
            }
            let row = &spreads[idx * n_spreads..(idx + 1) * n_spreads];
            for j in 0..n_spreads {
                acc[j] += row[j];
            }
        }
        let dst = &mut centered[b * n_spreads..(b + 1) * n_spreads];
        for j in 0..n_spreads {
            dst[j] = acc[j] * inv_t - obs[j];
        }
    }

    let j_obs = obs.iter().copied().fold(f64::INFINITY, f64::min);
    let mut raw_hits = 0usize;
    for b in 0..reps {
        let row = &centered[b * n_spreads..(b + 1) * n_spreads];
        let j_star = row.iter().copied().fold(f64::INFINITY, f64::min);
        if j_star > j_obs {
            raw_hits += 1;
        }
    }
    let mr_pvalue = (raw_hits as f64) / (reps as f64);

    let mr_studentized_pvalue = if reps < 2 {
        None
    } else {
        let mut mean_c = vec![0.0_f64; n_spreads];
        for b in 0..reps {
            let row = &centered[b * n_spreads..(b + 1) * n_spreads];
            for j in 0..n_spreads {
                mean_c[j] += row[j];
            }
        }
        let inv_b = 1.0 / (reps as f64);
        for v in &mut mean_c {
            *v *= inv_b;
        }
        let mut sd_c = vec![0.0_f64; n_spreads];
        for b in 0..reps {
            let row = &centered[b * n_spreads..(b + 1) * n_spreads];
            for j in 0..n_spreads {
                let diff = row[j] - mean_c[j];
                sd_c[j] += diff * diff;
            }
        }
        let denom = (reps - 1) as f64;
        let mut valid_sd = true;
        for v in &mut sd_c {
            *v = (*v / denom).sqrt();
            if !v.is_finite() || *v <= 1e-15 {
                valid_sd = false;
            }
        }
        if !valid_sd {
            None
        } else {
            let j_obs_s = (0..n_spreads)
                .map(|j| obs[j] / sd_c[j])
                .fold(f64::INFINITY, f64::min);
            let mut stud_hits = 0usize;
            for b in 0..reps {
                let row = &centered[b * n_spreads..(b + 1) * n_spreads];
                let j_star_s = (0..n_spreads)
                    .map(|j| row[j] / sd_c[j])
                    .fold(f64::INFINITY, f64::min);
                if j_star_s > j_obs_s {
                    stud_hits += 1;
                }
            }
            Some((stud_hits as f64) / (reps as f64))
        }
    };

    Ok((Some(mr_pvalue), mr_studentized_pvalue))
}

/// Compute cross-decile Spearman monotonicity, signed linearity `R^2`, positive-step rate,
/// top/bottom spread, `long_share`, `top_gap`, and optional MR bootstrap p-values.
pub fn compute_decile_geometry(
    gross_ann: &[f64],
    mr_inputs: Option<MrBootstrapInput<'_>>,
) -> Result<DecileGeometrySummary, DiagError> {
    let g = gross_ann.len();
    if g < 2 {
        return Err(DiagError::InvalidParameter(
            "decile geometry requires at least 2 groups".into(),
        ));
    }
    for (idx, &v) in gross_ann.iter().enumerate() {
        if !v.is_finite() {
            return Err(DiagError::InvalidParameter(format!(
                "decile geometry input must be finite (index={idx}, got {v})"
            )));
        }
    }
    let xs: Vec<f64> = (1..=g).map(|k| k as f64).collect();
    let rx = average_ranks(&xs);
    let ry = average_ranks(gross_ann);
    let spearman_mono = pearson_corr(&rx, &ry).unwrap_or(0.0);
    let r_lin = pearson_corr(&xs, gross_ann).unwrap_or(0.0);
    let linearity_r2 = (if r_lin >= 0.0 { 1.0 } else { -1.0 }) * r_lin * r_lin;
    let step_pos = (0..g - 1)
        .filter(|&k| gross_ann[k + 1] > gross_ann[k])
        .count();
    let step_pos_rate = (step_pos as f64) / ((g - 1) as f64);
    let ew_decile_mean_gross_ann =
        so_stats::mean(gross_ann).map_err(|e| DiagError::InvalidParameter(e.to_string()))?;
    let spread_gross_ann = gross_ann[g - 1] - gross_ann[0];
    let top_step_gross_ann = gross_ann[g - 1] - gross_ann[g - 2];
    let (long_share, top_gap) = if spread_gross_ann > 1e-9 {
        let ls = (gross_ann[g - 1] - ew_decile_mean_gross_ann) / spread_gross_ann;
        let avg_step = spread_gross_ann / ((g - 1) as f64);
        let tg = top_step_gross_ann / avg_step;
        (Some(ls), Some(tg))
    } else {
        (None, None)
    };
    let (mr_pvalue, mr_studentized_pvalue) = match mr_inputs {
        Some(mr) => {
            compute_mr_stationary_bootstrap(mr.daily, mr.reps, mr.block_len, mr.seed, mr.slice_tag)?
        }
        None => (None, None),
    };
    Ok(DecileGeometrySummary {
        groups: g,
        spearman_mono,
        linearity_r2,
        step_pos_rate,
        spread_gross_ann,
        top_step_gross_ann,
        ew_decile_mean_gross_ann,
        long_share,
        top_gap,
        mr_pvalue,
        mr_studentized_pvalue,
    })
}

/// Classify a causally oriented factor into the 7-variant [`DecileRole`] taxonomy in strict
/// precedence order: `Inverted` -> `Weak` -> `HeadCollapse` -> `Nonlinear` -> `ShortScreen` ->
/// `LongAlpha` -> `Balanced`.
#[must_use]
pub fn classify_decile_role(
    daily_icir: f64,
    geom: &DecileGeometrySummary,
    thresholds: &RoleThresholds,
) -> DecileRole {
    if !daily_icir.is_finite() || daily_icir < 0.0 || geom.spread_gross_ann <= 1e-9 {
        return DecileRole::Inverted;
    }
    if daily_icir < thresholds.min_daily_icir {
        return DecileRole::Weak;
    }
    if geom.top_gap.unwrap_or(-1.0) < 0.0 {
        return DecileRole::HeadCollapse;
    }
    if geom.spearman_mono < thresholds.min_mono {
        return DecileRole::Nonlinear;
    }
    let ls = geom.long_share.unwrap_or(0.0);
    if ls <= thresholds.max_short_share {
        return DecileRole::ShortScreen;
    }
    if ls >= thresholds.min_long_share {
        return DecileRole::LongAlpha;
    }
    DecileRole::Balanced
}

fn summarize_active_excess(top_ret: &[f64], ew_ret: &[f64]) -> (f64, f64, f64, f64) {
    let n = top_ret.len().min(ew_ret.len());
    if n == 0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let mut diffs = Vec::with_capacity(n);
    let mut cum = 0.0_f64;
    let mut peak = 0.0_f64;
    let mut max_dd = 0.0_f64;
    for i in 0..n {
        let e = top_ret[i] - ew_ret[i];
        diffs.push(e);
        cum += e;
        if cum > peak {
            peak = cum;
        }
        let dd = cum - peak;
        if dd < max_dd {
            max_dd = dd;
        }
    }
    let mean = so_stats::mean(&diffs).unwrap_or_else(|_| diffs.iter().sum::<f64>() / (n as f64));
    let ann = mean * TRADING_DAYS_PER_YEAR;
    let te = if n > 1 {
        let sd = so_stats::std_dev(&diffs, 1).unwrap_or_else(|_| {
            let var =
                diffs.iter().map(|&e| (e - mean) * (e - mean)).sum::<f64>() / ((n - 1) as f64);
            var.sqrt()
        });
        sd * TRADING_DAYS_PER_YEAR.sqrt()
    } else {
        0.0
    };
    let ir = if te > 1e-12 { ann / te } else { 0.0 };
    (ann, te, ir, max_dd)
}

/// Assemble a [`LongOnlyExcessSummary`] from top/bottom/equal-weight slice summaries and
/// daily return series.
#[allow(
    clippy::too_many_arguments,
    reason = "Direct assembly of top/bottom/EW slice summaries and daily return series"
)]
#[must_use]
pub fn build_long_only_excess(
    top_leg: String,
    top_net_slice: &QuantileSliceSummary,
    top_gross_slice: &QuantileSliceSummary,
    bot_net_slice: &QuantileSliceSummary,
    bot_gross_slice: &QuantileSliceSummary,
    ew_gross_slice: &QuantileSliceSummary,
    top_net_daily: &[f64],
    top_gross_daily: &[f64],
    ew_gross_daily: &[f64],
) -> LongOnlyExcessSummary {
    let (active_gross_ann, active_gross_te, active_gross_ir, active_gross_max_drawdown) =
        summarize_active_excess(top_gross_daily, ew_gross_daily);
    let (active_net_ann, active_net_te, active_net_ir, active_net_max_drawdown) =
        summarize_active_excess(top_net_daily, ew_gross_daily);
    LongOnlyExcessSummary {
        top_leg,
        active_days: top_net_slice.active_days,
        top_net_ann: top_net_slice.ann_return,
        top_gross_ann: top_gross_slice.ann_return,
        top_net_sharpe: top_net_slice.sharpe,
        top_gross_sharpe: top_gross_slice.sharpe,
        top_avg_daily_turnover: top_net_slice.avg_daily_turnover,
        bot_net_ann: bot_net_slice.ann_return,
        bot_gross_ann: bot_gross_slice.ann_return,
        ew_gross_ann: ew_gross_slice.ann_return,
        excess_gross_ann: top_gross_slice.ann_return - ew_gross_slice.ann_return,
        excess_net_ann: top_net_slice.ann_return - ew_gross_slice.ann_return,
        active_gross_ann,
        active_gross_te,
        active_gross_ir,
        active_gross_max_drawdown,
        active_net_ann,
        active_net_te,
        active_net_ir,
        active_net_max_drawdown,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantile_assignment_buckets_tie_break_skip_day_and_materialization() {
        let n_dates = 5;
        let n_assets = 6;
        let groups = 3;
        let dates: Vec<TradingDate> = (0..n_dates)
            .map(|d| TradingDate::from_days(19_500 + d as u64))
            .collect();
        let symbols: Vec<String> = (0..n_assets).map(|i| format!("{:06}.SZ", i + 1)).collect();
        let mut values = vec![f64::NAN; n_dates * n_assets];
        let mut valid_mask = vec![false; n_dates * n_assets];
        for t in 1..n_dates {
            for i in 0..n_assets {
                let idx = t * n_assets + i;
                // Day 2 has all tied signed zeros (-0.0 / +0.0); Day 3 has only 2 valid (< 3).
                if t == 3 && i >= 2 {
                    continue;
                }
                values[idx] = if t == 2 {
                    if i % 2 == 0 { -0.0 } else { 0.0 }
                } else {
                    (i as f64) * 0.5
                };
                valid_mask[idx] = true;
            }
        }

        // Raise policy rejects day 3 (< 3 valid).
        let raised = build_quantile_assignment(
            &dates,
            &values,
            &valid_mask,
            &symbols,
            n_dates,
            n_assets,
            groups,
            1,
            1,
            false,
            None,
            Some("test_alpha"),
            QuantileMinObsPolicy::Raise,
        );
        assert!(matches!(raised, Err(DiagError::InvalidParameter(_))));

        // SkipDay carries forward day 2 onto day 3 without liquidating.
        let (assign, cov) = build_quantile_assignment(
            &dates,
            &values,
            &valid_mask,
            &symbols,
            n_dates,
            n_assets,
            groups,
            1,
            1,
            false,
            None,
            None,
            QuantileMinObsPolicy::SkipDay,
        )
        .expect("SkipDay assignment");
        assert_eq!(cov.active_days, 4);
        assert_eq!(cov.valid_min, 2);
        assert_eq!(cov.valid_max, 6);
        assert!(assign.skip_rebalance[3]);
        assert_eq!(
            &assign.group_of[2 * n_assets..3 * n_assets],
            &assign.group_of[3 * n_assets..4 * n_assets]
        );
        assert!(assign.bytes() > 0);

        // Materialized groups partition weights cleanly and LS + reverse LS sum to 0.
        let q1 = assign.materialize_group(0);
        let q3 = assign.materialize_group(2);
        let ls = assign.materialize_ls();
        let rev = assign.materialize_ls_reverse();
        for idx in 0..ls.len() {
            assert!((ls[idx] - (q3[idx] - q1[idx])).abs() < 1e-15);
            assert!((ls[idx] + rev[idx]).abs() < 1e-15);
        }

        // Deterministic tie-break hash invariant against signed zero flip.
        let h_a = tie_break_hash(19_502, "000001.SZ");
        let h_b = tie_break_hash(19_502, "600000.SH");
        assert_ne!(h_a, h_b);
        assert_eq!(h_a, tie_break_hash(19_502, "000001.SZ"));
    }

    #[test]
    fn decile_geometry_role_taxonomy_and_thresholds_validation() {
        let defaults = RoleThresholds::default();
        assert!(defaults.validate().is_ok());

        for bad in [
            RoleThresholds {
                min_daily_icir: -0.01,
                ..defaults
            },
            RoleThresholds {
                min_mono: -1.0,
                ..defaults
            },
            RoleThresholds {
                min_mono: 1.01,
                ..defaults
            },
            RoleThresholds {
                max_short_share: 0.48,
                min_long_share: 0.48,
                ..defaults
            },
            RoleThresholds {
                max_short_share: -0.1,
                ..defaults
            },
            RoleThresholds {
                min_long_share: 1.05,
                ..defaults
            },
            RoleThresholds {
                min_daily_icir: f64::NAN,
                ..defaults
            },
        ] {
            assert!(
                matches!(bad.validate(), Err(DiagError::InvalidParameter(_))),
                "expected invalid: {bad:?}"
            );
        }

        let linear: Vec<f64> = (1..=10).map(|k| -0.05 + 0.02 * (k as f64)).collect();
        let g_lin = compute_decile_geometry(&linear, None).expect("linear geometry");
        assert!((g_lin.spearman_mono - 1.0).abs() < 1e-12);
        assert!((g_lin.linearity_r2 - 1.0).abs() < 1e-12);
        assert!((g_lin.step_pos_rate - 1.0).abs() < 1e-12);
        assert!((g_lin.long_share.expect("long_share") - 0.5).abs() < 1e-12);
        assert!((g_lin.top_gap.expect("top_gap") - 1.0).abs() < 1e-12);
        assert_eq!(
            classify_decile_role(0.30, &g_lin, &defaults),
            DecileRole::LongAlpha
        );

        let rev: Vec<f64> = linear.iter().rev().copied().collect();
        let g_rev = compute_decile_geometry(&rev, None).expect("rev geometry");
        assert!((g_rev.spearman_mono + 1.0).abs() < 1e-12);
        assert!((g_rev.linearity_r2 + 1.0).abs() < 1e-12);
        assert!(g_rev.long_share.is_none());
        assert!(g_rev.top_gap.is_none());
        assert_eq!(
            classify_decile_role(0.30, &g_rev, &defaults),
            DecileRole::Inverted
        );

        let g_const = compute_decile_geometry(&[-0.0, 0.0, 0.0, 0.0], None).expect("const");
        assert_eq!(g_const.spearman_mono, 0.0);
        assert_eq!(g_const.linearity_r2, 0.0);
        assert_eq!(
            classify_decile_role(0.30, &g_const, &defaults),
            DecileRole::Inverted
        );

        let collapse = [-0.20, -0.05, 0.05, 0.10, 0.14, 0.16, 0.15, 0.12, 0.08, 0.02];
        let g_col = compute_decile_geometry(&collapse, None).expect("collapse");
        assert_eq!(
            classify_decile_role(0.40, &g_col, &defaults),
            DecileRole::HeadCollapse
        );
        assert_eq!(
            classify_decile_role(0.10, &g_col, &defaults),
            DecileRole::Weak
        );
        assert_eq!(
            classify_decile_role(-0.01, &g_lin, &defaults),
            DecileRole::Inverted
        );

        let nonlin = [-0.10, 0.08, 0.06, 0.04, 0.02, 0.00, 0.01, 0.03, 0.05, 0.12];
        let g_nl = compute_decile_geometry(&nonlin, None).expect("nonlin");
        assert_eq!(
            classify_decile_role(0.30, &g_nl, &defaults),
            DecileRole::Nonlinear
        );

        let short_sc = [-0.30, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10];
        let g_ss = compute_decile_geometry(&short_sc, None).expect("short_sc");
        assert_eq!(
            classify_decile_role(0.30, &g_ss, &defaults),
            DecileRole::ShortScreen
        );

        let balanced = [-0.14, -0.02, 0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15];
        let g_bal = compute_decile_geometry(&balanced, None).expect("balanced");
        assert_eq!(
            classify_decile_role(0.30, &g_bal, &defaults),
            DecileRole::Balanced
        );

        assert!(compute_decile_geometry(&[0.01, f64::NAN, 0.05], None).is_err());
        assert!(compute_decile_geometry(&[0.01, f64::INFINITY], None).is_err());
        assert!(compute_decile_geometry(&[0.01], None).is_err());
    }

    #[test]
    fn mr_stationary_bootstrap_determinism_null_vs_monotone_and_active_excess() {
        let t = 400usize;
        let mut s = 12345u64;
        let mut noise = |scale: f64| -> Vec<f64> {
            (0..t)
                .map(|_| {
                    let u = ((xorshift64(&mut s) >> 11) as f64) / ((1u64 << 53) as f64) - 0.5;
                    u * scale
                })
                .collect()
        };
        let mono_vecs: Vec<Vec<f64>> = [noise(0.01), noise(0.01), noise(0.01), noise(0.01)]
            .into_iter()
            .enumerate()
            .map(|(g, v)| v.into_iter().map(|x| x + 0.002 * (g as f64)).collect())
            .collect();
        let mono_slices: Vec<&[f64]> = mono_vecs.iter().map(Vec::as_slice).collect();
        let (p1, ps1) =
            compute_mr_stationary_bootstrap(&mono_slices, 500, 10.0, 42, MR_SLICE_TAG_OOS)
                .expect("mr mono");
        let (p2, ps2) =
            compute_mr_stationary_bootstrap(&mono_slices, 500, 10.0, 42, MR_SLICE_TAG_OOS)
                .expect("mr mono repeat");
        assert_eq!(p1.expect("p1").to_bits(), p2.expect("p2").to_bits());
        assert_eq!(ps1.expect("ps1").to_bits(), ps2.expect("ps2").to_bits());
        assert!(p1.expect("p1") < 0.01);
        assert!(ps1.expect("ps1") < 0.01);

        let rev_slices: Vec<&[f64]> = mono_vecs.iter().rev().map(Vec::as_slice).collect();
        let (p_inv, ps_inv) =
            compute_mr_stationary_bootstrap(&rev_slices, 500, 10.0, 42, MR_SLICE_TAG_OOS)
                .expect("mr inv");
        assert!(p_inv.expect("p_inv") > 0.95);
        assert!(ps_inv.expect("ps_inv") > 0.95);

        assert_eq!(
            compute_mr_stationary_bootstrap(&mono_slices, 0, 10.0, 42, MR_SLICE_TAG_OOS)
                .expect("reps 0"),
            (None, None)
        );
        let (p_one, ps_one) =
            compute_mr_stationary_bootstrap(&mono_slices, 1, 10.0, 42, MR_SLICE_TAG_OOS)
                .expect("reps 1");
        assert!(p_one.is_some() && ps_one.is_none());

        let flat = vec![0.001_f64; 20];
        let (p_flat, ps_flat) = compute_mr_stationary_bootstrap(
            &[flat.as_slice(), flat.as_slice()],
            50,
            5.0,
            42,
            MR_SLICE_TAG_FULL,
        )
        .expect("flat");
        assert!(p_flat.is_some() && ps_flat.is_none());
        assert!(
            compute_mr_stationary_bootstrap(&mono_slices, 10, 0.0, 42, MR_SLICE_TAG_FULL).is_err()
        );
        assert!(
            compute_mr_stationary_bootstrap(&mono_slices, 10, f64::NAN, 42, MR_SLICE_TAG_FULL)
                .is_err()
        );

        // Active excess & build_long_only_excess.
        assert_eq!(summarize_active_excess(&[], &[]), (0.0, 0.0, 0.0, 0.0));
        let (ann1, te1, ir1, mdd1) = summarize_active_excess(&[0.02], &[0.01]);
        assert!((ann1 - 0.01 * TRADING_DAYS_PER_YEAR).abs() < 1e-12);
        assert_eq!((te1, ir1, mdd1), (0.0, 0.0, 0.0));
        let top = [0.06, -0.02, -0.03, 0.03];
        let ew = [0.01, 0.01, 0.01, 0.01];
        let slice_stub = QuantileSliceSummary {
            active_days: 4,
            total_return: 0.04,
            ann_return: 0.12,
            ann_vol: 0.15,
            sharpe: 0.8,
            max_drawdown: -0.05,
            calmar: 2.4,
            avg_daily_turnover: 0.02,
            ann_turnover: 5.04,
        };
        let ew_stub = QuantileSliceSummary {
            ann_return: 0.05,
            ..slice_stub.clone()
        };
        let lo = build_long_only_excess(
            "Q10".into(),
            &slice_stub,
            &slice_stub,
            &ew_stub,
            &ew_stub,
            &ew_stub,
            &top,
            &top,
            &ew,
        );
        assert_eq!(lo.top_leg, "Q10");
        assert!((lo.excess_gross_ann - 0.07).abs() < 1e-15);
        assert!((lo.active_gross_max_drawdown + 0.07).abs() < 1e-12);
    }
}
