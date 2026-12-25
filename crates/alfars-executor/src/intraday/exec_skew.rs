//! Session-segmented intraday bar taker simulation and causal passive TWAP execution-skew
//! evaluation (`intraday::exec_skew`).
//!
//! Operates strictly within continuous [`IntradayBarAxis::session_ranges()`] intervals with
//! configurable causal `+latency_bars`, guaranteeing zero cross-session forward-return bleed,
//! zero cross-session inventory carry, and zero look-ahead bias.

use alfars_contracts::market::intraday::IntradayBarAxis;
use serde::{Deserialize, Serialize};

use crate::error::ExecError;

const WEIGHT_L1_EPS: f64 = 1e-12;

#[inline]
fn canonicalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

fn validate_axis_and_shape(
    op: &'static str,
    axis: &IntradayBarAxis,
    n_assets: usize,
) -> Result<(usize, usize), ExecError> {
    IntradayBarAxis::try_new(
        axis.bar_interval_ms,
        axis.segments.clone(),
        axis.bar_ts_ms.clone(),
        axis.session_ids.clone(),
    )
    .map_err(|err| ExecError::Internal(format!("{op}: invalid IntradayBarAxis: {err}")))?;
    if n_assets == 0 {
        return Err(ExecError::InvalidTarget);
    }
    let n_bars = axis.n_bars();
    let expected = n_bars
        .checked_mul(n_assets)
        .ok_or_else(|| ExecError::ResourceLimit(format!("{op}: n_bars * n_assets overflow")))?;
    Ok((n_bars, expected))
}

fn validate_finite_plane(
    op: &'static str,
    name: &'static str,
    values: &[f64],
    expected_len: usize,
) -> Result<(), ExecError> {
    if values.len() != expected_len {
        return Err(ExecError::Internal(format!(
            "{op}: {name} length {} != expected {expected_len}",
            values.len()
        )));
    }
    if let Some((idx, val)) = values.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(ExecError::Internal(format!(
            "{op}: {name}[{idx}] is non-finite ({val})"
        )));
    }
    Ok(())
}

/// Declarative configuration for [`simulate_intraday_taker_bars`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IntradayTakerConfig {
    /// Forward holding horizon $h \ge 1$ in bars (non-overlapping step stride `step = horizon_bars`).
    pub horizon_bars: usize,
    /// Causal execution delay $\Delta \ge 0$ in bars between signal formation at bar `t`
    /// and trade execution at `t_exec = t + latency_bars` (forward returns sum over
    /// `t_exec + 1 ..= t_exec + horizon_bars`).
    pub latency_bars: usize,
    /// Initial bars skipped at the start of each session segment before signal formation (default `1`).
    pub skip_session_open_bars: usize,
    /// Cross-sectionally demean signals across assets at each decision bar (`n_assets >= 2`)
    /// prior to unit-$L_1$ gross normalization (default `true`).
    pub dollar_neutral: bool,
    /// One-way proportional transaction fee in basis points per unit absolute weight change
    /// `|w_{k,i} - w_{k-1,i}|` in addition to `0.5 * spread_bps` (default `0.0`).
    pub fee_bps: f64,
    /// Charge explicit closing half-spread + fee at `last_exec_bar + horizon_bars` when flattening
    /// positions at the end of each session segment (default `false`; inventory always resets to
    /// `0.0` across session boundaries in both modes).
    pub charge_session_close_cost: bool,
}

impl Default for IntradayTakerConfig {
    fn default() -> Self {
        Self {
            horizon_bars: 1,
            latency_bars: 0,
            skip_session_open_bars: 1,
            dollar_neutral: true,
            fee_bps: 0.0,
            charge_session_close_cost: false,
        }
    }
}

/// Step-level and summary attribution returned by [`simulate_intraday_taker_bars`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IntradayTakerResult {
    /// Total number of non-overlapping intra-session execution steps.
    pub n_steps: usize,
    /// Bar indices `t` at which signals were observed (`len == n_steps`).
    pub decision_bars: Vec<usize>,
    /// Causal trade entry bar indices `t + latency_bars` (`len == n_steps`).
    pub exec_bars: Vec<usize>,
    /// Per-step gross portfolio return in basis points (`len == n_steps`).
    pub gross_returns_bps: Vec<f64>,
    /// Per-step half-spread + fee transaction cost in basis points (`len == n_steps`).
    pub cost_bps: Vec<f64>,
    /// Per-step net portfolio return (`gross - cost`) in basis points (`len == n_steps`).
    pub net_returns_bps: Vec<f64>,
    /// Per-step one-way portfolio turnover `0.5 * sum_i |w_{k,i} - w_{k-1,i}|` (`len == n_steps`).
    pub turnover_1way: Vec<f64>,
    /// Arithmetic mean gross return per step in basis points.
    pub mean_gross_bps: f64,
    /// Arithmetic mean transaction cost per step in basis points.
    pub mean_cost_bps: f64,
    /// Arithmetic mean net return per step in basis points.
    pub mean_net_bps: f64,
    /// Sum of gross returns across all steps in basis points.
    pub total_gross_bps: f64,
    /// Sum of net returns across all steps in basis points.
    pub total_net_bps: f64,
}

/// Simulate a non-overlapping (`step = horizon_bars`) causal intraday taker strategy across
/// [`IntradayBarAxis::session_ranges()`] with half-spread + proportional fee deductions.
///
/// - **Zero cross-session bleed**: every step's formation bar `t`, execution bar `t + latency_bars`,
///   and holding bars `t + latency_bars + 1 ..= t + latency_bars + horizon_bars` lie strictly
///   within a single continuous session segment, and held weights `w_prev` reset to `0.0` at each
///   session open.
/// - **Fail-closed**: rejects invalid `axis`, `n_assets == 0`, `horizon_bars == 0`, negative or
///   non-finite `fee_bps` / `spread_bps`, non-finite `signals` / `bar_returns_bps`, or session
///   segments too short to fit at least one complete `(skip + latency + horizon)` window.
pub fn simulate_intraday_taker_bars(
    axis: &IntradayBarAxis,
    signals: &[f64],
    bar_returns_bps: &[f64],
    spread_bps: &[f64],
    n_assets: usize,
    cfg: &IntradayTakerConfig,
) -> Result<IntradayTakerResult, ExecError> {
    if cfg.horizon_bars == 0 {
        return Err(ExecError::InvalidTarget);
    }
    if !cfg.fee_bps.is_finite() || cfg.fee_bps < 0.0 {
        return Err(ExecError::InvalidCost(format!(
            "simulate_intraday_taker_bars requires finite fee_bps >= 0.0, got {}",
            cfg.fee_bps
        )));
    }
    let (_n_bars, expected_len) =
        validate_axis_and_shape("simulate_intraday_taker_bars", axis, n_assets)?;
    validate_finite_plane(
        "simulate_intraday_taker_bars",
        "signals",
        signals,
        expected_len,
    )?;
    validate_finite_plane(
        "simulate_intraday_taker_bars",
        "bar_returns_bps",
        bar_returns_bps,
        expected_len,
    )?;
    validate_finite_plane(
        "simulate_intraday_taker_bars",
        "spread_bps",
        spread_bps,
        expected_len,
    )?;
    if let Some((idx, val)) = spread_bps.iter().enumerate().find(|(_, s)| **s < 0.0) {
        return Err(ExecError::InvalidCost(format!(
            "simulate_intraday_taker_bars: spread_bps[{idx}] must be >= 0.0, got {val}"
        )));
    }

    let tail = cfg
        .latency_bars
        .checked_add(cfg.horizon_bars)
        .ok_or_else(|| {
            ExecError::ResourceLimit(
                "simulate_intraday_taker_bars: latency_bars + horizon_bars overflow".into(),
            )
        })?;

    let mut decision_bars = Vec::new();
    let mut exec_bars = Vec::new();
    let mut gross_returns_bps = Vec::new();
    let mut cost_bps = Vec::new();
    let mut net_returns_bps = Vec::new();
    let mut turnover_1way = Vec::new();

    let mut w_prev = vec![0.0_f64; n_assets];
    let mut w_cur = vec![0.0_f64; n_assets];
    let mut centered_sig = vec![0.0_f64; n_assets];

    for (_session_id, seg_start, seg_end) in axis.session_ranges() {
        w_prev.fill(0.0);
        let Some(first_t) = seg_start.checked_add(cfg.skip_session_open_bars) else {
            continue;
        };
        let mut t = first_t;
        let mut last_exec_bar_in_seg: Option<usize> = None;

        while t
            .checked_add(tail)
            .is_some_and(|final_hold_bar| final_hold_bar < seg_end)
        {
            let t_exec = t + cfg.latency_bars;
            let sig_row = &signals[t * n_assets..(t + 1) * n_assets];

            if cfg.dollar_neutral && n_assets >= 2 {
                let first = sig_row[0];
                let is_const = sig_row[1..].iter().all(|&v| (v - first).abs() == 0.0);
                if is_const {
                    centered_sig.fill(0.0);
                } else {
                    let mean = sig_row.iter().sum::<f64>() / (n_assets as f64);
                    for i in 0..n_assets {
                        centered_sig[i] = sig_row[i] - mean;
                    }
                }
            } else {
                centered_sig.copy_from_slice(sig_row);
            }

            let l1: f64 = centered_sig.iter().map(|v| v.abs()).sum();
            if l1 > WEIGHT_L1_EPS {
                for i in 0..n_assets {
                    w_cur[i] = canonicalize_zero(centered_sig[i] / l1);
                }
            } else {
                w_cur.fill(0.0);
            }

            let mut step_gross = 0.0_f64;
            let mut step_cost = 0.0_f64;
            let mut step_abs_dw = 0.0_f64;
            let sp_exec_row = &spread_bps[t_exec * n_assets..(t_exec + 1) * n_assets];

            for i in 0..n_assets {
                let mut fwd_ret = 0.0_f64;
                for m in 1..=cfg.horizon_bars {
                    fwd_ret += bar_returns_bps[(t_exec + m) * n_assets + i];
                }
                step_gross += w_cur[i] * fwd_ret;

                let dw = (w_cur[i] - w_prev[i]).abs();
                step_abs_dw += dw;
                step_cost += dw * (0.5 * sp_exec_row[i] + cfg.fee_bps);
            }

            decision_bars.push(t);
            exec_bars.push(t_exec);
            gross_returns_bps.push(canonicalize_zero(step_gross));
            cost_bps.push(canonicalize_zero(step_cost));
            net_returns_bps.push(canonicalize_zero(step_gross - step_cost));
            turnover_1way.push(canonicalize_zero(0.5 * step_abs_dw));

            w_prev.copy_from_slice(&w_cur);
            last_exec_bar_in_seg = Some(t_exec);

            let Some(next_t) = t.checked_add(cfg.horizon_bars) else {
                break;
            };
            t = next_t;
        }

        if cfg.charge_session_close_cost
            && let Some(last_exec) = last_exec_bar_in_seg
            && let (Some(last_cost_slot), Some(last_net_slot), Some(last_to_slot)) = (
                cost_bps.last_mut(),
                net_returns_bps.last_mut(),
                turnover_1way.last_mut(),
            )
        {
            let t_close = last_exec + cfg.horizon_bars;
            let sp_close_row = &spread_bps[t_close * n_assets..(t_close + 1) * n_assets];
            let mut close_cost = 0.0_f64;
            let mut close_abs_w = 0.0_f64;
            for i in 0..n_assets {
                let aw = w_prev[i].abs();
                close_abs_w += aw;
                close_cost += aw * (0.5 * sp_close_row[i] + cfg.fee_bps);
            }
            *last_cost_slot = canonicalize_zero(*last_cost_slot + close_cost);
            *last_net_slot = canonicalize_zero(*last_net_slot - close_cost);
            *last_to_slot = canonicalize_zero(*last_to_slot + 0.5 * close_abs_w);
        }
    }

    let n_steps = decision_bars.len();
    if n_steps == 0 {
        return Err(ExecError::Internal(
            "simulate_intraday_taker_bars: no valid intra-session windows fit skip_session_open_bars + latency_bars + horizon_bars"
                .into(),
        ));
    }

    let nf = n_steps as f64;
    let total_gross_bps = canonicalize_zero(gross_returns_bps.iter().sum::<f64>());
    let total_cost_bps: f64 = cost_bps.iter().sum();
    let total_net_bps = canonicalize_zero(net_returns_bps.iter().sum::<f64>());

    Ok(IntradayTakerResult {
        n_steps,
        decision_bars,
        exec_bars,
        gross_returns_bps,
        cost_bps,
        net_returns_bps,
        turnover_1way,
        mean_gross_bps: canonicalize_zero(total_gross_bps / nf),
        mean_cost_bps: canonicalize_zero(total_cost_bps / nf),
        mean_net_bps: canonicalize_zero(total_net_bps / nf),
        total_gross_bps,
        total_net_bps,
    })
}

/// Declarative configuration for [`simulate_passive_exec_skew`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PassiveExecSkewConfig {
    /// Child-order deferral window $h \ge 1$ in bars (`t_defer = t + latency_bars + defer_bars`).
    pub defer_bars: usize,
    /// Causal execution delay $\Delta \ge 0$ in bars between signal formation at bar `t`
    /// and earliest baseline TWAP child-order execution at `t_0 = t + latency_bars`.
    pub latency_bars: usize,
    /// Intra-session TWAP child-order arrival stride in bars (`>= 1`, default `1`).
    pub step_bars: usize,
    /// Initial bars skipped at the start of each session segment (default `1`).
    pub skip_session_open_bars: usize,
    /// Non-negative deadband threshold (`>= 0.0`, default `0.0`):
    /// buy child orders defer iff `signal < -signal_threshold`;
    /// sell child orders defer iff `signal > +signal_threshold`.
    pub signal_threshold: f64,
}

impl Default for PassiveExecSkewConfig {
    fn default() -> Self {
        Self {
            defer_bars: 1,
            latency_bars: 0,
            step_bars: 1,
            skip_session_open_bars: 1,
            signal_threshold: 0.0,
        }
    }
}

/// Realized TWAP execution prices and basis-point savings returned by [`simulate_passive_exec_skew`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PassiveExecSkewResult {
    /// Number of valid intra-session TWAP arrival time slots evaluated.
    pub n_arrival_bars: usize,
    /// Total executable `(arrival_bar, asset)` buy child-order slots (`ask1[t0] > 0 && ask1[t1] > 0`).
    pub valid_buy_orders: usize,
    /// Total executable `(arrival_bar, asset)` sell child-order slots (`bid1[t0] > 0 && bid1[t1] > 0`).
    pub valid_sell_orders: usize,
    /// Count of executable buy child orders deferred from `t0` to `t1 = t0 + defer_bars`.
    pub deferred_buy_orders: usize,
    /// Count of executable sell child orders deferred from `t0` to `t1 = t0 + defer_bars`.
    pub deferred_sell_orders: usize,
    /// Fraction of valid buy child orders deferred (`[0.0, 1.0]`).
    pub buy_defer_rate: f64,
    /// Fraction of valid sell child orders deferred (`[0.0, 1.0]`).
    pub sell_defer_rate: f64,
    /// Per-asset baseline immediate TWAP buy price (`mean(ask1[t0])`, length `n_assets`).
    pub baseline_buy_twap_px: Vec<f64>,
    /// Per-asset signal-skewed TWAP buy price (`mean(exec_ask1)`, length `n_assets`).
    pub skewed_buy_twap_px: Vec<f64>,
    /// Per-asset baseline immediate TWAP sell price (`mean(bid1[t0])`, length `n_assets`).
    pub baseline_sell_twap_px: Vec<f64>,
    /// Per-asset signal-skewed TWAP sell price (`mean(exec_bid1)`, length `n_assets`).
    pub skewed_sell_twap_px: Vec<f64>,
    /// Per-asset mean buy execution savings in bps vs baseline TWAP (`(ask[t0] - exec_ask) / ask[t0] * 1e4`).
    pub per_asset_buy_savings_bps: Vec<f64>,
    /// Per-asset mean sell execution savings in bps vs baseline TWAP (`(exec_bid - bid[t0]) / bid[t0] * 1e4`).
    pub per_asset_sell_savings_bps: Vec<f64>,
    /// Cross-order mean buy execution savings in basis points.
    pub mean_buy_savings_bps: f64,
    /// Cross-order mean sell execution savings in basis points.
    pub mean_sell_savings_bps: f64,
    /// Symmetric buy/sell average execution savings `0.5 * (mean_buy_savings_bps + mean_sell_savings_bps)`.
    pub mean_symmetric_savings_bps: f64,
}

/// Evaluate causal signal-driven TWAP child-order deferral skew on real L1 `bid1`/`ask1` prices.
///
/// For each intra-session arrival bar `t` inside [`IntradayBarAxis::session_ranges()`] satisfying
/// `t >= seg_start + skip_session_open_bars` and `t + latency_bars + defer_bars < seg_end`:
/// - Baseline TWAP executes immediately after physical latency at `t0 = t + latency_bars`
///   (`ask1[t0, i]` for buys, `bid1[t0, i]` for sells).
/// - Skewed TWAP defers execution to `t1 = t0 + defer_bars` (strictly inside the same session)
///   when `signals[t, i] < -signal_threshold` (buy predicted dip) or
///   `signals[t, i] > +signal_threshold` (sell predicted rally); otherwise executes at `t0`.
/// - Slots where the active quote side is locked/empty (`<= 0.0`) at `t0` or `t1` are skipped
///   rather than dividing by zero or fabricating synthetic fill prices.
pub fn simulate_passive_exec_skew(
    axis: &IntradayBarAxis,
    signals: &[f64],
    bid1_prices: &[f64],
    ask1_prices: &[f64],
    n_assets: usize,
    cfg: &PassiveExecSkewConfig,
) -> Result<PassiveExecSkewResult, ExecError> {
    if cfg.defer_bars == 0 || cfg.step_bars == 0 {
        return Err(ExecError::InvalidTarget);
    }
    if !cfg.signal_threshold.is_finite() || cfg.signal_threshold < 0.0 {
        return Err(ExecError::Internal(format!(
            "simulate_passive_exec_skew requires finite signal_threshold >= 0.0, got {}",
            cfg.signal_threshold
        )));
    }
    let (_n_bars, expected_len) =
        validate_axis_and_shape("simulate_passive_exec_skew", axis, n_assets)?;
    validate_finite_plane(
        "simulate_passive_exec_skew",
        "signals",
        signals,
        expected_len,
    )?;
    validate_finite_plane(
        "simulate_passive_exec_skew",
        "bid1_prices",
        bid1_prices,
        expected_len,
    )?;
    validate_finite_plane(
        "simulate_passive_exec_skew",
        "ask1_prices",
        ask1_prices,
        expected_len,
    )?;
    if let Some((idx, val)) = bid1_prices.iter().enumerate().find(|(_, p)| **p < 0.0) {
        return Err(ExecError::Internal(format!(
            "simulate_passive_exec_skew: bid1_prices[{idx}] must be >= 0.0, got {val}"
        )));
    }
    if let Some((idx, val)) = ask1_prices.iter().enumerate().find(|(_, p)| **p < 0.0) {
        return Err(ExecError::Internal(format!(
            "simulate_passive_exec_skew: ask1_prices[{idx}] must be >= 0.0, got {val}"
        )));
    }

    let tail = cfg
        .latency_bars
        .checked_add(cfg.defer_bars)
        .ok_or_else(|| {
            ExecError::ResourceLimit(
                "simulate_passive_exec_skew: latency_bars + defer_bars overflow".into(),
            )
        })?;

    let mut n_arrival_bars = 0_usize;
    let mut valid_buy_orders = 0_usize;
    let mut valid_sell_orders = 0_usize;
    let mut deferred_buy_orders = 0_usize;
    let mut deferred_sell_orders = 0_usize;

    let mut buy_cnt = vec![0_usize; n_assets];
    let mut sell_cnt = vec![0_usize; n_assets];
    let mut sum_base_buy_px = vec![0.0_f64; n_assets];
    let mut sum_skew_buy_px = vec![0.0_f64; n_assets];
    let mut sum_base_sell_px = vec![0.0_f64; n_assets];
    let mut sum_skew_sell_px = vec![0.0_f64; n_assets];
    let mut sum_buy_save_bps = vec![0.0_f64; n_assets];
    let mut sum_sell_save_bps = vec![0.0_f64; n_assets];
    let mut total_buy_save_bps = 0.0_f64;
    let mut total_sell_save_bps = 0.0_f64;

    let thresh = cfg.signal_threshold;

    for (_session_id, seg_start, seg_end) in axis.session_ranges() {
        let Some(first_t) = seg_start.checked_add(cfg.skip_session_open_bars) else {
            continue;
        };
        let mut t = first_t;
        while t.checked_add(tail).is_some_and(|t_defer| t_defer < seg_end) {
            n_arrival_bars += 1;
            let t0 = t + cfg.latency_bars;
            let t1 = t0 + cfg.defer_bars;

            let sig_row = &signals[t * n_assets..(t + 1) * n_assets];
            let ask0_row = &ask1_prices[t0 * n_assets..(t0 + 1) * n_assets];
            let ask1_row = &ask1_prices[t1 * n_assets..(t1 + 1) * n_assets];
            let bid0_row = &bid1_prices[t0 * n_assets..(t0 + 1) * n_assets];
            let bid1_row = &bid1_prices[t1 * n_assets..(t1 + 1) * n_assets];

            for i in 0..n_assets {
                let s_ti = sig_row[i];

                // Buy child order (baseline: ask1[t0]; deferred if s_ti < -thresh: ask1[t1]).
                let a0 = ask0_row[i];
                let a1 = ask1_row[i];
                if a0 > 0.0 && a1 > 0.0 {
                    valid_buy_orders += 1;
                    buy_cnt[i] += 1;
                    sum_base_buy_px[i] += a0;
                    if s_ti < -thresh {
                        deferred_buy_orders += 1;
                        sum_skew_buy_px[i] += a1;
                        let save = ((a0 - a1) / a0) * 1e4;
                        sum_buy_save_bps[i] += save;
                        total_buy_save_bps += save;
                    } else {
                        sum_skew_buy_px[i] += a0;
                    }
                }

                // Sell child order (baseline: bid1[t0]; deferred if s_ti > +thresh: bid1[t1]).
                let b0 = bid0_row[i];
                let b1 = bid1_row[i];
                if b0 > 0.0 && b1 > 0.0 {
                    valid_sell_orders += 1;
                    sell_cnt[i] += 1;
                    sum_base_sell_px[i] += b0;
                    if s_ti > thresh {
                        deferred_sell_orders += 1;
                        sum_skew_sell_px[i] += b1;
                        let save = ((b1 - b0) / b0) * 1e4;
                        sum_sell_save_bps[i] += save;
                        total_sell_save_bps += save;
                    } else {
                        sum_skew_sell_px[i] += b0;
                    }
                }
            }

            let Some(next_t) = t.checked_add(cfg.step_bars) else {
                break;
            };
            t = next_t;
        }
    }

    if n_arrival_bars == 0 || (valid_buy_orders == 0 && valid_sell_orders == 0) {
        return Err(ExecError::Internal(
            "simulate_passive_exec_skew: no executable intra-session child-order slots available"
                .into(),
        ));
    }

    let mut baseline_buy_twap_px = vec![f64::NAN; n_assets];
    let mut skewed_buy_twap_px = vec![f64::NAN; n_assets];
    let mut per_asset_buy_savings_bps = vec![f64::NAN; n_assets];
    let mut baseline_sell_twap_px = vec![f64::NAN; n_assets];
    let mut skewed_sell_twap_px = vec![f64::NAN; n_assets];
    let mut per_asset_sell_savings_bps = vec![f64::NAN; n_assets];

    for i in 0..n_assets {
        if buy_cnt[i] > 0 {
            let cf = buy_cnt[i] as f64;
            baseline_buy_twap_px[i] = canonicalize_zero(sum_base_buy_px[i] / cf);
            skewed_buy_twap_px[i] = canonicalize_zero(sum_skew_buy_px[i] / cf);
            per_asset_buy_savings_bps[i] = canonicalize_zero(sum_buy_save_bps[i] / cf);
        }
        if sell_cnt[i] > 0 {
            let cf = sell_cnt[i] as f64;
            baseline_sell_twap_px[i] = canonicalize_zero(sum_base_sell_px[i] / cf);
            skewed_sell_twap_px[i] = canonicalize_zero(sum_skew_sell_px[i] / cf);
            per_asset_sell_savings_bps[i] = canonicalize_zero(sum_sell_save_bps[i] / cf);
        }
    }

    let buy_defer_rate = if valid_buy_orders > 0 {
        (deferred_buy_orders as f64) / (valid_buy_orders as f64)
    } else {
        0.0
    };
    let sell_defer_rate = if valid_sell_orders > 0 {
        (deferred_sell_orders as f64) / (valid_sell_orders as f64)
    } else {
        0.0
    };
    let mean_buy_savings_bps = if valid_buy_orders > 0 {
        canonicalize_zero(total_buy_save_bps / (valid_buy_orders as f64))
    } else {
        0.0
    };
    let mean_sell_savings_bps = if valid_sell_orders > 0 {
        canonicalize_zero(total_sell_save_bps / (valid_sell_orders as f64))
    } else {
        0.0
    };
    let mean_symmetric_savings_bps = match (valid_buy_orders > 0, valid_sell_orders > 0) {
        (true, true) => canonicalize_zero(0.5 * (mean_buy_savings_bps + mean_sell_savings_bps)),
        (true, false) => mean_buy_savings_bps,
        (false, true) => mean_sell_savings_bps,
        (false, false) => 0.0,
    };

    Ok(PassiveExecSkewResult {
        n_arrival_bars,
        valid_buy_orders,
        valid_sell_orders,
        deferred_buy_orders,
        deferred_sell_orders,
        buy_defer_rate,
        sell_defer_rate,
        baseline_buy_twap_px,
        skewed_buy_twap_px,
        baseline_sell_twap_px,
        skewed_sell_twap_px,
        per_asset_buy_savings_bps,
        per_asset_sell_savings_bps,
        mean_buy_savings_bps,
        mean_sell_savings_bps,
        mean_symmetric_savings_bps,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use alfars_contracts::market::intraday::SessionSegment;

    fn two_session_axis() -> IntradayBarAxis {
        // Session 0: 6 bars [0..6) at 3s interval; gap; Session 1: 6 bars [6..12) at 3s interval.
        let s0 = SessionSegment::new(0, 34_200_000, 34_218_000).unwrap();
        let s1 = SessionSegment::new(1, 46_800_000, 46_818_000).unwrap();
        IntradayBarAxis::from_segments(3_000, vec![s0, s1]).unwrap()
    }

    #[test]
    fn taker_bars_closed_form_and_zero_cross_session_bleed() {
        let axis = two_session_axis(); // 12 bars: [0..6) and [6..12)
        let n_assets = 2_usize;

        // With skip_session_open_bars=1, latency_bars=0, horizon_bars=2:
        // Session 0 valid non-overlapping t: t=1 (holds bars 2,3), t=3 (holds bars 4,5). (t=5+2=7 >= 6 excluded!)
        // Session 1 valid non-overlapping t: t=7 (holds bars 8,9), t=9 (holds bars 10,11).
        let mut signals = vec![0.0_f64; 12 * n_assets];
        // t=1: [+2.0, -2.0] -> demeaned [+2,-2], L1=4 -> w = [+0.5, -0.5]
        signals[2] = 2.0;
        signals[3] = -2.0;
        // t=3: [-1.0, +3.0] -> demeaned [-2,+2], L1=4 -> w = [-0.5, +0.5] (full flip from w_prev=[+0.5,-0.5], |dw|=[1.0, 1.0])
        signals[3 * 2] = -1.0;
        signals[3 * 2 + 1] = 3.0;
        // Put extreme poison signal at bar 5 (session tail) that would bleed across lunch if unsegmented!
        signals[5 * 2] = 1e6;
        signals[5 * 2 + 1] = -1e6;
        // Session 1: t=7 -> [+1.0, -1.0] -> w = [+0.5, -0.5]; t=9 -> [+1.0, -1.0] -> w = [+0.5, -0.5] (0 turnover!)
        signals[7 * 2] = 1.0;
        signals[7 * 2 + 1] = -1.0;
        signals[9 * 2] = 1.0;
        signals[9 * 2 + 1] = -1.0;

        let mut rets = vec![0.0_f64; 12 * n_assets];
        // Bar 6 (Session 1 open jump across lunch): +50_000 bps shock! Must NEVER enter any step!
        rets[6 * 2] = 50_000.0;
        rets[6 * 2 + 1] = -50_000.0;
        // Step 0 (bars 2,3): asset 0 = +10+6 = +16, asset 1 = -4-2 = -6 => gross = 0.5*16 - 0.5*(-6) = +11.0 bps
        rets[2 * 2] = 10.0;
        rets[3 * 2] = 6.0;
        rets[2 * 2 + 1] = -4.0;
        rets[3 * 2 + 1] = -2.0;
        // Step 1 (bars 4,5): asset 0 = -8, asset 1 = +12 => gross = -0.5*(-8) + 0.5*12 = +10.0 bps
        rets[4 * 2] = -5.0;
        rets[5 * 2] = -3.0;
        rets[4 * 2 + 1] = 7.0;
        rets[5 * 2 + 1] = 5.0;
        // Step 2 (bars 8,9): asset 0 = +8, asset 1 = -4 => gross = 0.5*8 - 0.5*(-4) = +6.0 bps
        rets[8 * 2] = 3.0;
        rets[9 * 2] = 5.0;
        rets[8 * 2 + 1] = -1.0;
        rets[9 * 2 + 1] = -3.0;
        // Step 3 (bars 10,11): asset 0 = +4, asset 1 = +2 => gross = 0.5*4 - 0.5*2 = +1.0 bps
        rets[10 * 2] = 2.0;
        rets[11 * 2] = 2.0;
        rets[10 * 2 + 1] = 1.0;
        rets[11 * 2 + 1] = 1.0;

        let spread = vec![4.0_f64; 12 * n_assets]; // half-spread = 2.0 bps
        let cfg = IntradayTakerConfig {
            horizon_bars: 2,
            latency_bars: 0,
            skip_session_open_bars: 1,
            dollar_neutral: true,
            fee_bps: 0.5, // unit cost = 2.0 + 0.5 = 2.5 bps per unit |dw|
            charge_session_close_cost: false,
        };

        let res =
            simulate_intraday_taker_bars(&axis, &signals, &rets, &spread, n_assets, &cfg).unwrap();
        assert_eq!(res.n_steps, 4);
        assert_eq!(res.decision_bars, vec![1, 3, 7, 9]);
        assert_eq!(res.exec_bars, vec![1, 3, 7, 9]);
        assert_eq!(res.gross_returns_bps, vec![11.0, 10.0, 6.0, 1.0]);
        // Costs:
        // Step 0 (from flat 0): sum |dw| = 1.0 -> cost = 2.5, to_1way = 0.5
        // Step 1 (full flip):   sum |dw| = 2.0 -> cost = 5.0, to_1way = 1.0
        // Step 2 (Session 1 reset to flat 0!): sum |dw| = 1.0 -> cost = 2.5, to_1way = 0.5
        // Step 3 (unchanged w): sum |dw| = 0.0 -> cost = 0.0, to_1way = 0.0
        assert_eq!(res.cost_bps, vec![2.5, 5.0, 2.5, 0.0]);
        assert_eq!(res.net_returns_bps, vec![8.5, 5.0, 3.5, 1.0]);
        assert_eq!(res.turnover_1way, vec![0.5, 1.0, 0.5, 0.0]);

        // ZERO CROSS-SESSION BLEED PROOF (0-ULP):
        // Mutate ALL Session 0 signals, returns, and spreads arbitrarily; Session 1 steps [2, 3]
        // must remain bit-for-bit (`to_bits()`) unchanged!
        let mut sig_mut = signals.clone();
        let mut ret_mut = rets.clone();
        let mut sp_mut = spread.clone();
        for bar in 0..6 {
            for i in 0..n_assets {
                sig_mut[bar * n_assets + i] = (bar as f64 + 1.0) * 77.7 * ((i as f64) - 0.3);
                ret_mut[bar * n_assets + i] = -999.0 + (bar as f64) * 123.0;
                sp_mut[bar * n_assets + i] = 42.0;
            }
        }
        let res_mut =
            simulate_intraday_taker_bars(&axis, &sig_mut, &ret_mut, &sp_mut, n_assets, &cfg)
                .unwrap();
        for k in 2..4 {
            assert_eq!(
                res.gross_returns_bps[k].to_bits(),
                res_mut.gross_returns_bps[k].to_bits()
            );
            assert_eq!(res.cost_bps[k].to_bits(), res_mut.cost_bps[k].to_bits());
            assert_eq!(
                res.net_returns_bps[k].to_bits(),
                res_mut.net_returns_bps[k].to_bits()
            );
            assert_eq!(
                res.turnover_1way[k].to_bits(),
                res_mut.turnover_1way[k].to_bits()
            );
        }
    }

    #[test]
    fn passive_exec_skew_latency_causality_and_zero_cross_session_bleed() {
        let axis = two_session_axis(); // Session 0: [0..6), Session 1: [6..12)
        let n_assets = 1_usize;

        // With skip=1, latency_bars=1, defer_bars=2, step_bars=1:
        // Valid t in Session 0: t + 1 + 2 < 6 => t in {1, 2}:
        //   t=1 -> t0=2, t1=4
        //   t=2 -> t0=3, t1=5
        // Valid t in Session 1: t + 1 + 2 < 12 => t in {7, 8}:
        //   t=7 -> t0=8, t1=10
        //   t=8 -> t0=9, t1=11
        let mut signals = vec![0.0_f64; 12];
        signals[1] = -0.5; // negative -> defer BUY (2 -> 4), immediate SELL at 2
        signals[2] = 0.6; // positive -> immediate BUY at 3, defer SELL (3 -> 5)
        signals[7] = -0.4; // negative -> defer BUY (8 -> 10), immediate SELL at 8
        signals[8] = 0.0; // zero -> immediate BUY at 9, immediate SELL at 9

        let bid1 = vec![
            10.00, 10.00, 10.00, 10.00, 9.95,
            10.02, // Session 0 (b[3]=10.00 -> b[5]=10.02 => +20 bps sell save!)
            20.00, 20.00, 20.00, 20.00, 19.90, 20.10, // Session 1
        ];
        let ask1 = vec![
            10.02, 10.02, 10.00, 10.04, 9.98,
            10.06, // Session 0 (a[2]=10.00 -> a[4]=9.98 => +20 bps buy save!)
            20.04, 20.04, 20.00, 20.02, 19.90,
            20.14, // Session 1 (a[8]=20.00 -> a[10]=19.90 => +50 bps buy save!)
        ];

        let cfg = PassiveExecSkewConfig {
            defer_bars: 2,
            latency_bars: 1,
            step_bars: 1,
            skip_session_open_bars: 1,
            signal_threshold: 0.0,
        };
        let res =
            simulate_passive_exec_skew(&axis, &signals, &bid1, &ask1, n_assets, &cfg).unwrap();

        assert_eq!(res.n_arrival_bars, 4);
        assert_eq!(res.valid_buy_orders, 4);
        assert_eq!(res.valid_sell_orders, 4);
        assert_eq!(res.deferred_buy_orders, 2); // t=1 and t=7
        assert_eq!(res.deferred_sell_orders, 1); // t=2
        assert!((res.buy_defer_rate - 0.5).abs() < 1e-12);
        assert!((res.sell_defer_rate - 0.25).abs() < 1e-12);

        // Expected buy savings across 4 orders: (+20 + 0 + 50 + 0) / 4 = +17.5 bps
        // Expected sell savings across 4 orders: (0 + 20 + 0 + 0) / 4 = +5.0 bps
        assert!((res.mean_buy_savings_bps - 17.5).abs() < 1e-11);
        assert!((res.mean_sell_savings_bps - 5.0).abs() < 1e-11);
        assert!((res.mean_symmetric_savings_bps - 11.25).abs() < 1e-11);

        // Real TWAP buy price check:
        // Baseline asks at t0 in {2, 3, 8, 9}: (10.00 + 10.04 + 20.00 + 20.02) / 4 = 15.015
        // Skewed asks at {4, 3, 10, 9}:        ( 9.98 + 10.04 + 19.90 + 20.02) / 4 = 14.985
        assert!((res.baseline_buy_twap_px[0] - 15.015).abs() < 1e-12);
        assert!((res.skewed_buy_twap_px[0] - 14.985).abs() < 1e-12);

        // Strict causality / zero look-ahead check:
        // Mutating signals at unreached tail bars (t in {3, 4, 5, 9, 10, 11}) or quotes at session
        // open bars {0, 1, 6, 7} (which precede t0 = t + latency_bars!) has 0-ULP effect!
        let mut sig_future = signals.clone();
        for idx in [0, 3, 4, 5, 6, 9, 10, 11] {
            sig_future[idx] = -9999.0;
        }
        let mut ask_pre_latency = ask1.clone();
        let mut bid_pre_latency = bid1.clone();
        for idx in [0, 1, 6, 7] {
            ask_pre_latency[idx] = 555.0;
            bid_pre_latency[idx] = 444.0;
        }
        let res_causal = simulate_passive_exec_skew(
            &axis,
            &sig_future,
            &bid_pre_latency,
            &ask_pre_latency,
            n_assets,
            &cfg,
        )
        .unwrap();
        assert_eq!(res, res_causal);
    }

    #[test]
    fn limit_locked_zero_quotes_skipped_and_invalid_inputs_rejected() {
        let s0 = SessionSegment::new(0, 0, 15_000).unwrap();
        let axis = IntradayBarAxis::from_segments(3_000, vec![s0]).unwrap(); // 5 bars
        let signals = [-1.0, -1.0, 1.0, 0.0, 0.0];
        // Limit-up on bars 1..5: ask1 == 0.0 (unbuyable), while bid1 > 0.0 (sellable!).
        let bid1 = [10.0, 10.0, 10.1, 10.2, 10.3];
        let ask1 = [0.0; 5];

        let res = simulate_passive_exec_skew(
            &axis,
            &signals,
            &bid1,
            &ask1,
            1,
            &PassiveExecSkewConfig::default(),
        )
        .unwrap();
        assert_eq!(res.valid_buy_orders, 0);
        assert!(res.baseline_buy_twap_px[0].is_nan());
        assert!(res.valid_sell_orders > 0);
        assert!(res.mean_sell_savings_bps > 0.0);

        // Fail-closed on horizon=0, negative fee/spread/price, or overly long horizon.
        assert!(
            simulate_intraday_taker_bars(
                &axis,
                &signals,
                &[1.0; 5],
                &[2.0; 5],
                1,
                &IntradayTakerConfig {
                    horizon_bars: 0,
                    ..IntradayTakerConfig::default()
                },
            )
            .is_err()
        );
        assert!(
            simulate_intraday_taker_bars(
                &axis,
                &signals,
                &[1.0; 5],
                &[2.0; 5],
                1,
                &IntradayTakerConfig {
                    horizon_bars: 10,
                    ..IntradayTakerConfig::default()
                },
            )
            .is_err()
        );
        assert!(
            simulate_passive_exec_skew(
                &axis,
                &signals,
                &[-1.0, 10.0, 10.0, 10.0, 10.0],
                &[10.1; 5],
                1,
                &PassiveExecSkewConfig::default(),
            )
            .is_err()
        );
    }
}
