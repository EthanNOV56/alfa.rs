//! Exchange-agnostic Multi-Level LOB Order Flow Imbalance (CKS 2014 / CCZ 2023)
//! and Trade Imbalance kernels (L2 pure compute, zero `alfars-data` coupling).
//!
//! Strictly follows `@math-lead` #8 §5 invariants:
//! - Independent per-`SessionSegment` processing (ticks outside segments discarded;
//!   stable-sorted intra-session on timestamp ties; zero cross-session deltas or jumps).
//! - L1 two-sided validity filter (`bid1 > 0 && ask1 > 0 && ask1 > bid1`) excluding
//!   limit-up/down locked books and crossed auction ticks.
//! - Deeper-level (`m >= 1`) empty-side sentinels: empty bid -> `(0.0, 0.0)`,
//!   **empty ask -> `(+inf, 0.0)`** so an ask level depleted above the ceiling emits
//!   `+Q_prev` buy OFI rather than a false price drop to `0`.
//! - Intra-session forward-fill then back-fill on empty-bar `avg_depth`, `spread`, `mid`.
//! - Trade filter `in_session(ts_ms) && price > 0.0 && qty > 0.0` (drops SZSE `price == 0`
//!   cancel ticks).

use alfars_contracts::{IntradayBarAxis, L2BarTensorView, SessionSegment};

use crate::error::FactorError;

/// Default numerical stability floor added to mean depth in MLOFI normalization.
const DEFAULT_DEPTH_EPS: f64 = 1e-6;

/// Configuration for [`compute_multilevel_ofi_session`].
#[derive(Debug, Clone, PartialEq)]
pub struct LobOfiConfig {
    pub bar_interval_ms: u32,
    pub segments: Vec<SessionSegment>,
    pub n_levels: usize,
    pub depth_eps: f64,
}

impl LobOfiConfig {
    /// Construct a validated [`LobOfiConfig`] with default `depth_eps = 1e-6`.
    pub fn try_new(
        bar_interval_ms: u32,
        segments: Vec<SessionSegment>,
        n_levels: usize,
    ) -> Result<Self, FactorError> {
        let cfg = Self {
            bar_interval_ms,
            segments,
            n_levels,
            depth_eps: DEFAULT_DEPTH_EPS,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate bar interval, depth levels, depth epsilon, and session segments.
    pub fn validate(&self) -> Result<IntradayBarAxis, FactorError> {
        if self.n_levels == 0 {
            return Err(FactorError::ContractViolation {
                detail: "LobOfiConfig.n_levels must be >= 1".to_string(),
            });
        }
        if !self.depth_eps.is_finite() || self.depth_eps <= 0.0 {
            return Err(FactorError::ContractViolation {
                detail: format!(
                    "LobOfiConfig.depth_eps must be finite > 0 (got {})",
                    self.depth_eps
                ),
            });
        }
        IntradayBarAxis::from_segments(self.bar_interval_ms, self.segments.clone()).map_err(|e| {
            FactorError::ContractViolation {
                detail: e.to_string(),
            }
        })
    }
}

/// Session-segmented multi-level OFI, average depth, spread, and mid-price output on an
/// [`IntradayBarAxis`].
#[derive(Debug, Clone, PartialEq)]
pub struct LobOfiOutput {
    pub axis: IntradayBarAxis,
    pub n_levels: usize,
    /// Row-major `(n_bars, n_levels)` summed order-flow imbalance per bar and level.
    pub ofi: Vec<f64>,
    /// Row-major `(n_bars, n_levels)` bar-mean two-sided depth (intra-session ffill/bfill).
    pub avg_depth: Vec<f64>,
    /// Per-bar last valid mid price (intra-session ffill/bfill; `NaN` if segment has 0 valid snaps).
    pub mid: Vec<f64>,
    /// Per-bar mid-price delta (`bar 0` of each segment uses `first_mid_s`; zero cross-session jump).
    pub dp: Vec<f64>,
    /// Per-bar mid-price return in basis points `1e4 * (mid / prev_mid - 1.0)`.
    pub ret_bps: Vec<f64>,
    /// Per-bar mean bid-ask spread `(ask1 - bid1)` over valid snapshots (intra-session ffill/bfill).
    pub spread: Vec<f64>,
    /// Count of valid L1 snapshots falling into each bar.
    pub snap_counts: Vec<u32>,
    /// Fraction of in-session snapshots satisfying the L1 two-sided validity predicate.
    pub valid_frac: f64,
}

impl LobOfiOutput {
    /// Strictly session-safe downsampling by integer factor `dt_mult >= 1`.
    ///
    /// Per segment `s`, emits `floor(n_s / dt_mult)` bars without ever bridging sessions:
    /// - `sum` for `(ofi, dp, snap_counts)`,
    /// - exact compounded `ret_bps = 1e4 * (mid[hi - 1] / prev_mid_lo - 1.0)` (zero simple-return
    ///   compounding drag vs direct `dt_mult * bar_interval_ms` computation),
    /// - `mean` for `(avg_depth, spread)`,
    /// - `last` for `mid`.
    pub fn resample(&self, dt_mult: usize) -> Result<Self, FactorError> {
        if dt_mult == 0 {
            return Err(FactorError::ContractViolation {
                detail: "LobOfiOutput::resample requires dt_mult >= 1".to_string(),
            });
        }
        if dt_mult == 1 {
            return Ok(self.clone());
        }
        let mult_u32 = u32::try_from(dt_mult).map_err(|_| FactorError::ContractViolation {
            detail: format!("dt_mult {dt_mult} overflows u32"),
        })?;
        let new_interval = self
            .axis
            .bar_interval_ms
            .checked_mul(mult_u32)
            .ok_or_else(|| FactorError::ContractViolation {
                detail: "resampled bar_interval_ms overflows u32".to_string(),
            })?;

        let mut spans: Vec<(usize, usize)> = Vec::new();
        let mut new_ts: Vec<u32> = Vec::new();
        let mut new_sids: Vec<u16> = Vec::new();
        let mut kept_sids: Vec<u16> = Vec::new();

        for (sid, seg_start, seg_end) in self.axis.session_ranges() {
            let n_buckets = seg_end.saturating_sub(seg_start) / dt_mult;
            if n_buckets == 0 {
                continue;
            }
            kept_sids.push(sid);
            for b in 0..n_buckets {
                let lo = seg_start + b * dt_mult;
                spans.push((lo, lo + dt_mult));
                new_ts.push(self.axis.bar_ts_ms[lo]);
                new_sids.push(sid);
            }
        }
        if spans.is_empty() {
            return Err(FactorError::ContractViolation {
                detail: format!("LobOfiOutput::resample(dt_mult={dt_mult}) yields 0 bars"),
            });
        }
        let new_segments: Vec<SessionSegment> = self
            .axis
            .segments
            .iter()
            .copied()
            .filter(|s| kept_sids.contains(&s.session_id))
            .collect();
        let new_axis = IntradayBarAxis::try_new(new_interval, new_segments, new_ts, new_sids)
            .map_err(|e| FactorError::ContractViolation {
                detail: e.to_string(),
            })?;

        let nb = new_axis.n_bars();
        let m = self.n_levels;
        let inv_mult = 1.0 / (dt_mult as f64);

        let mut ofi = vec![0.0_f64; nb * m];
        let mut avg_depth = vec![0.0_f64; nb * m];
        let mut mid = vec![f64::NAN; nb];
        let mut dp = vec![0.0_f64; nb];
        let mut ret_bps = vec![0.0_f64; nb];
        let mut spread = vec![f64::NAN; nb];
        let mut snap_counts = vec![0u32; nb];

        for (b, &(lo, hi)) in spans.iter().enumerate() {
            let end_m = self.mid[hi - 1];
            let prev_m_lo = self.mid[lo] - self.dp[lo];
            mid[b] = end_m;
            let mut sum_dp = 0.0;
            let mut sum_sp = 0.0;
            let mut cnt_sp = 0usize;
            let mut sum_snaps = 0u32;
            for src in lo..hi {
                sum_dp += self.dp[src];
                if self.spread[src].is_finite() {
                    sum_sp += self.spread[src];
                    cnt_sp += 1;
                }
                sum_snaps = sum_snaps.saturating_add(self.snap_counts[src]);
                let dst_row = b * m;
                let src_row = src * m;
                for lv in 0..m {
                    ofi[dst_row + lv] += self.ofi[src_row + lv];
                    avg_depth[dst_row + lv] += self.avg_depth[src_row + lv] * inv_mult;
                }
            }
            dp[b] = sum_dp;
            ret_bps[b] = if prev_m_lo.is_finite() && prev_m_lo > 0.0 && end_m.is_finite() {
                1e4 * (end_m / prev_m_lo - 1.0)
            } else {
                0.0
            };
            if cnt_sp > 0 {
                spread[b] = sum_sp / (cnt_sp as f64);
            }
            snap_counts[b] = sum_snaps;
        }

        Ok(Self {
            axis: new_axis,
            n_levels: m,
            ofi,
            avg_depth,
            mid,
            dp,
            ret_bps,
            spread,
            snap_counts,
            valid_frac: self.valid_frac,
        })
    }
}

/// Sanitize a single bid level `(P^b, Q^b)` — empty/invalid maps to `(0.0, 0.0)`.
#[inline]
fn sanitize_bid_level(p: f64, q: f64) -> (f64, f64) {
    if p.is_finite() && q.is_finite() && p > 0.0 && q > 0.0 {
        (p, q)
    } else {
        (0.0, 0.0)
    }
}

/// Sanitize a single ask level `(P^a, Q^a)` — empty/invalid maps to `(+inf, 0.0)` so
/// depletion above the ceiling emits buy OFI `+Q_prev` instead of a spurious price drop to `0`.
#[inline]
fn sanitize_ask_level(p: f64, q: f64) -> (f64, f64) {
    if p.is_finite() && q.is_finite() && p > 0.0 && q > 0.0 {
        (p, q)
    } else {
        (f64::INFINITY, 0.0)
    }
}

/// Compute multi-level CKS (2014) / CCZ (2023) Order Flow Imbalance over raw order-book
/// snapshots partitioned strictly by [`LobOfiConfig::segments`].
///
/// Inputs `bid_prices`, `bid_vols`, `ask_prices`, `ask_vols` are row-major `(ts_ms.len(), n_levels)`.
pub fn compute_multilevel_ofi_session(
    ts_ms: &[u32],
    bid_prices: &[f64],
    bid_vols: &[f64],
    ask_prices: &[f64],
    ask_vols: &[f64],
    cfg: &LobOfiConfig,
) -> Result<LobOfiOutput, FactorError> {
    let axis = cfg.validate()?;
    let n_snaps = ts_ms.len();
    let m = cfg.n_levels;
    let expected = n_snaps
        .checked_mul(m)
        .ok_or_else(|| FactorError::ResourceLimit {
            detail: "n_snaps * n_levels overflows usize".to_string(),
        })?;
    if bid_prices.len() != expected
        || bid_vols.len() != expected
        || ask_prices.len() != expected
        || ask_vols.len() != expected
    {
        return Err(FactorError::ContractViolation {
            detail: format!(
                "LOB slice lengths must equal n_snaps * n_levels ({expected}), got bid_p={}, bid_v={}, ask_p={}, ask_v={}",
                bid_prices.len(),
                bid_vols.len(),
                ask_prices.len(),
                ask_vols.len()
            ),
        });
    }

    let n_bars = axis.n_bars();
    let mut ofi = vec![0.0_f64; n_bars * m];
    let mut avg_depth = vec![0.0_f64; n_bars * m];
    let mut mid = vec![f64::NAN; n_bars];
    let mut dp = vec![0.0_f64; n_bars];
    let mut ret_bps = vec![0.0_f64; n_bars];
    let mut spread = vec![0.0_f64; n_bars];
    let mut snap_counts = vec![0u32; n_bars];

    let seg_ranges = axis.session_ranges();
    let n_segs = cfg.segments.len();
    let mut seg_buckets: Vec<Vec<usize>> = vec![Vec::new(); n_segs];
    let mut n_in_sessions = 0usize;

    for (r, &t) in ts_ms.iter().enumerate() {
        for (s_idx, seg) in cfg.segments.iter().enumerate() {
            if seg.contains_ms(t) {
                seg_buckets[s_idx].push(r);
                n_in_sessions += 1;
                break;
            }
        }
    }

    let mut n_valid_total = 0usize;
    let mut prev_pb = vec![0.0_f64; m];
    let mut prev_qb = vec![0.0_f64; m];
    let mut prev_pa = vec![f64::INFINITY; m];
    let mut prev_qa = vec![0.0_f64; m];

    for (s_idx, seg) in cfg.segments.iter().enumerate() {
        let (_, bar_lo, bar_hi) = seg_ranges[s_idx];
        let n_s = bar_hi.saturating_sub(bar_lo);
        if n_s == 0 {
            continue;
        }
        let rows = &mut seg_buckets[s_idx];
        // Stable sort preserves original stream order on identical timestamps.
        rows.sort_by_key(|&r| ts_ms[r]);

        let mut seg_valid_count = 0usize;
        let mut first_mid_s: Option<f64> = None;

        for &r in rows.iter() {
            let off = r * m;
            let bp0 = bid_prices[off];
            let ap0 = ask_prices[off];
            // Level-1 two-sided validity predicate (excludes limit-up/down & crossed quotes).
            if !(bp0.is_finite() && ap0.is_finite() && bp0 > 0.0 && ap0 > 0.0 && ap0 > bp0) {
                continue;
            }

            let b_local = ((ts_ms[r].saturating_sub(seg.start_ms)) / cfg.bar_interval_ms) as usize;
            let b = bar_lo + b_local.min(n_s - 1);
            let bar_mid = 0.5 * (bp0 + ap0);
            let bar_spread = ap0 - bp0;

            if seg_valid_count == 0 {
                first_mid_s = Some(bar_mid);
                for lv in 0..m {
                    let (pb, qb) = sanitize_bid_level(bid_prices[off + lv], bid_vols[off + lv]);
                    let (pa, qa) = sanitize_ask_level(ask_prices[off + lv], ask_vols[off + lv]);
                    prev_pb[lv] = pb;
                    prev_qb[lv] = qb;
                    prev_pa[lv] = pa;
                    prev_qa[lv] = qa;
                    avg_depth[b * m + lv] += 0.5 * (qb + qa);
                }
            } else {
                let ofi_row = b * m;
                for lv in 0..m {
                    let (pb, qb) = sanitize_bid_level(bid_prices[off + lv], bid_vols[off + lv]);
                    let (pa, qa) = sanitize_ask_level(ask_prices[off + lv], ask_vols[off + lv]);

                    let dqb = (if pb >= prev_pb[lv] { qb } else { 0.0 })
                        - (if pb <= prev_pb[lv] { prev_qb[lv] } else { 0.0 });
                    let dqa = (if pa <= prev_pa[lv] { qa } else { 0.0 })
                        - (if pa >= prev_pa[lv] { prev_qa[lv] } else { 0.0 });
                    ofi[ofi_row + lv] += dqb - dqa;
                    avg_depth[ofi_row + lv] += 0.5 * (qb + qa);

                    prev_pb[lv] = pb;
                    prev_qb[lv] = qb;
                    prev_pa[lv] = pa;
                    prev_qa[lv] = qa;
                }
            }

            mid[b] = bar_mid;
            spread[b] += bar_spread;
            snap_counts[b] = snap_counts[b].saturating_add(1);
            seg_valid_count += 1;
            n_valid_total += 1;
        }

        if seg_valid_count == 0 {
            spread[bar_lo..bar_hi].fill(f64::NAN);
            continue;
        }

        // Convert bar sums to means for populated bars.
        for b in bar_lo..bar_hi {
            let cnt = snap_counts[b];
            if cnt > 0 {
                let inv = 1.0 / f64::from(cnt);
                spread[b] *= inv;
                let row = b * m;
                for lv in 0..m {
                    avg_depth[row + lv] *= inv;
                }
            } else {
                spread[b] = f64::NAN;
            }
        }

        // Strictly intra-session forward-fill then back-fill for empty bars (snap_counts == 0).
        let mut last_pop: Option<usize> = None;
        for b in bar_lo..bar_hi {
            if snap_counts[b] > 0 {
                last_pop = Some(b);
            } else if let Some(prev_b) = last_pop {
                mid[b] = mid[prev_b];
                spread[b] = spread[prev_b];
                let dst = b * m;
                let src = prev_b * m;
                for lv in 0..m {
                    avg_depth[dst + lv] = avg_depth[src + lv];
                }
            }
        }
        let mut next_pop: Option<usize> = None;
        for b in (bar_lo..bar_hi).rev() {
            if snap_counts[b] > 0 {
                next_pop = Some(b);
            } else if !mid[b].is_finite()
                && let Some(nb) = next_pop
            {
                mid[b] = mid[nb];
                spread[b] = spread[nb];
                let dst = b * m;
                let src = nb * m;
                for lv in 0..m {
                    avg_depth[dst + lv] = avg_depth[src + lv];
                }
            }
        }

        // Compute intra-session dp and ret_bps; bar 0 uses first_mid_s (zero cross-session jump).
        if let Some(first_mid) = first_mid_s {
            for b in bar_lo..bar_hi {
                let prev_m = if b == bar_lo { first_mid } else { mid[b - 1] };
                if mid[b].is_finite() && prev_m.is_finite() && prev_m > 0.0 {
                    dp[b] = mid[b] - prev_m;
                    ret_bps[b] = 1e4 * (mid[b] / prev_m - 1.0);
                }
            }
        }
    }

    let valid_frac = if n_in_sessions > 0 {
        (n_valid_total as f64) / (n_in_sessions as f64)
    } else {
        0.0
    };

    Ok(LobOfiOutput {
        axis,
        n_levels: m,
        ofi,
        avg_depth,
        mid,
        dp,
        ret_bps,
        spread,
        snap_counts,
        valid_frac,
    })
}

/// Convenience adapter computing multi-level OFI directly from an [`L2BarTensorView`].
pub fn compute_multilevel_ofi_from_view(
    view: &L2BarTensorView<'_>,
    depth_eps: f64,
) -> Result<LobOfiOutput, FactorError> {
    view.validate()
        .map_err(|e| FactorError::ContractViolation {
            detail: e.to_string(),
        })?;
    let mut cfg = LobOfiConfig::try_new(
        view.axis.bar_interval_ms,
        view.axis.segments.clone(),
        view.n_levels,
    )?;
    cfg.depth_eps = depth_eps;
    cfg.validate()?;
    compute_multilevel_ofi_session(
        &view.axis.bar_ts_ms,
        view.bid_prices,
        view.bid_vols,
        view.ask_prices,
        view.ask_vols,
        &cfg,
    )
}

/// Normalize multi-level OFI into MLOFI over levels `0..n_levels_use`:
///
/// `mlofi[t, m] = ofi[t, m] / (mean_{j < n_levels_use} depth[t, j] + depth_eps)`
///
/// When `causal_mean_depth` is `Some(cmd)` (slice of length `n_levels_use` or `1` computed
/// strictly on a prior training window), uses `mean(cmd) + depth_eps` as the denominator for
/// every bar `t` (eliminating any contemporaneous depth scaling noise).
pub fn compute_mlofi_normalized(
    ofi: &[f64],
    avg_depth: &[f64],
    n_bars: usize,
    n_levels: usize,
    n_levels_use: usize,
    depth_eps: f64,
    causal_mean_depth: Option<&[f64]>,
) -> Result<Vec<f64>, FactorError> {
    if n_levels == 0 || n_levels_use == 0 || n_levels_use > n_levels {
        return Err(FactorError::ContractViolation {
            detail: format!(
                "compute_mlofi_normalized requires 1 <= n_levels_use ({n_levels_use}) <= n_levels ({n_levels})"
            ),
        });
    }
    if !depth_eps.is_finite() || depth_eps <= 0.0 {
        return Err(FactorError::ContractViolation {
            detail: format!("depth_eps must be finite > 0 (got {depth_eps})"),
        });
    }
    let expected = n_bars
        .checked_mul(n_levels)
        .ok_or_else(|| FactorError::ResourceLimit {
            detail: "n_bars * n_levels overflows usize".to_string(),
        })?;
    if ofi.len() != expected || avg_depth.len() != expected {
        return Err(FactorError::ContractViolation {
            detail: format!(
                "ofi/avg_depth length mismatch: expected {expected}, got ofi={}, avg_depth={}",
                ofi.len(),
                avg_depth.len()
            ),
        });
    }

    let fixed_denom: Option<f64> = match causal_mean_depth {
        Some(cmd) => {
            if cmd.len() != n_levels_use && cmd.len() != 1 {
                return Err(FactorError::ContractViolation {
                    detail: format!(
                        "causal_mean_depth length must be 1 or n_levels_use ({n_levels_use}), got {}",
                        cmd.len()
                    ),
                });
            }
            if cmd.iter().any(|&v| !v.is_finite() || v < 0.0) {
                return Err(FactorError::ContractViolation {
                    detail: "causal_mean_depth entries must be finite and >= 0".to_string(),
                });
            }
            let mean_d = cmd.iter().sum::<f64>() / (cmd.len() as f64);
            Some(mean_d + depth_eps)
        }
        None => None,
    };

    let mut out = vec![0.0_f64; n_bars * n_levels_use];
    let inv_use = 1.0 / (n_levels_use as f64);
    for t in 0..n_bars {
        let src_row = t * n_levels;
        let dst_row = t * n_levels_use;
        let denom = match fixed_denom {
            Some(d) => d,
            None => {
                let mut sum_ad = 0.0;
                for j in 0..n_levels_use {
                    let ad = avg_depth[src_row + j];
                    if ad.is_finite() && ad > 0.0 {
                        sum_ad += ad;
                    }
                }
                sum_ad * inv_use + depth_eps
            }
        };
        let inv_denom = 1.0 / denom;
        for m in 0..n_levels_use {
            out[dst_row + m] = ofi[src_row + m] * inv_denom;
        }
    }
    Ok(out)
}

/// Trade aggressor side for [`compute_trade_imbalance_session`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TradeSide {
    Buy,
    Sell,
    Neutral,
}

/// Session-segmented bar trade imbalance and volume output.
#[derive(Debug, Clone, PartialEq)]
pub struct TradeImbalanceOutput {
    pub axis: IntradayBarAxis,
    pub ti: Vec<f64>,
    pub trade_vol: Vec<f64>,
    pub buy_vol: Vec<f64>,
    pub sell_vol: Vec<f64>,
    pub trade_notional: Vec<f64>,
    pub n_valid_trades: usize,
    pub n_dropped_trades: usize,
}

/// Compute session-segmented Trade Imbalance (`TI`) and volume per bar.
///
/// Strictly enforces `in_session(ts_ms) && price.is_finite() && qty.is_finite() && price > 0.0 && qty > 0.0`,
/// cleanly dropping all zero-price cancel ticks (e.g. SZSE `price == 0`) and out-of-session prints.
pub fn compute_trade_imbalance_session(
    ts_ms: &[u32],
    prices: &[f64],
    qtys: &[f64],
    sides: &[TradeSide],
    bar_interval_ms: u32,
    segments: &[SessionSegment],
) -> Result<TradeImbalanceOutput, FactorError> {
    let n = ts_ms.len();
    if prices.len() != n || qtys.len() != n || sides.len() != n {
        return Err(FactorError::ContractViolation {
            detail: format!(
                "trade slice lengths mismatch: ts={}, prices={}, qtys={}, sides={}",
                n,
                prices.len(),
                qtys.len(),
                sides.len()
            ),
        });
    }
    let axis = IntradayBarAxis::from_segments(bar_interval_ms, segments.to_vec()).map_err(|e| {
        FactorError::ContractViolation {
            detail: e.to_string(),
        }
    })?;
    let n_bars = axis.n_bars();
    let seg_ranges = axis.session_ranges();

    let mut ti = vec![0.0_f64; n_bars];
    let mut trade_vol = vec![0.0_f64; n_bars];
    let mut buy_vol = vec![0.0_f64; n_bars];
    let mut sell_vol = vec![0.0_f64; n_bars];
    let mut trade_notional = vec![0.0_f64; n_bars];
    let mut n_valid_trades = 0usize;
    let mut n_dropped_trades = 0usize;

    for i in 0..n {
        let p = prices[i];
        let q = qtys[i];
        if !(p.is_finite() && q.is_finite() && p > 0.0 && q > 0.0) {
            n_dropped_trades += 1;
            continue;
        }
        let t = ts_ms[i];
        let mut matched_seg: Option<usize> = None;
        for (s_idx, seg) in segments.iter().enumerate() {
            if seg.contains_ms(t) {
                matched_seg = Some(s_idx);
                break;
            }
        }
        let Some(s_idx) = matched_seg else {
            n_dropped_trades += 1;
            continue;
        };
        let seg = segments[s_idx];
        let (_, bar_lo, bar_hi) = seg_ranges[s_idx];
        let n_s = bar_hi.saturating_sub(bar_lo);
        if n_s == 0 {
            n_dropped_trades += 1;
            continue;
        }
        let b_local = ((t.saturating_sub(seg.start_ms)) / bar_interval_ms) as usize;
        let b = bar_lo + b_local.min(n_s - 1);

        trade_vol[b] += q;
        trade_notional[b] += p * q;
        match sides[i] {
            TradeSide::Buy => {
                ti[b] += q;
                buy_vol[b] += q;
            }
            TradeSide::Sell => {
                ti[b] -= q;
                sell_vol[b] += q;
            }
            TradeSide::Neutral => {}
        }
        n_valid_trades += 1;
    }

    Ok(TradeImbalanceOutput {
        axis,
        ti,
        trade_vol,
        buy_vol,
        sell_vol,
        trade_notional,
        n_valid_trades,
        n_dropped_trades,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_session_segments() -> Vec<SessionSegment> {
        vec![
            SessionSegment::new(0, 34_200_000, 34_209_000).unwrap(), // 3 bars @ 3s
            SessionSegment::new(1, 46_800_000, 46_806_000).unwrap(), // 2 bars @ 3s
        ]
    }

    #[test]
    fn empty_deep_ask_sentinel_emits_positive_buy_ofi_on_depletion_and_negative_on_refill() {
        // 2-level book, 1 session (3 bars @ 3s):
        // Snap 0 (bar 0): L1 bid=(10.0, 100), ask=(10.1, 100); L2 bid=(9.9, 50), ask=(10.2, 200)
        // Snap 1 (bar 0): L1 unchanged; L2 ask depleted -> (0.0, 0.0) [sanitized to (+inf, 0.0)]
        //   Expected L2 dq_a = -200 => OFI_2 = +200 (buy pressure!), NOT -200!
        // Snap 2 (bar 1): L1 unchanged; L2 ask still empty (0.0, 0.0) -> dq_a = 0 => OFI_2 = 0 (no NaN!)
        // Snap 3 (bar 2): L1 unchanged; L2 ask refills at (10.2, 150) -> dq_a = +150 => OFI_2 = -150!
        let segs = vec![SessionSegment::new(0, 1_000, 10_000).unwrap()];
        let cfg = LobOfiConfig::try_new(3_000, segs, 2).unwrap();

        let ts = vec![1_500, 2_500, 4_500, 7_500];
        let bid_p = vec![
            10.0, 9.9, // snap 0
            10.0, 9.9, // snap 1
            10.0, 9.9, // snap 2
            10.0, 9.9, // snap 3
        ];
        let bid_v = vec![
            100.0, 50.0, // snap 0
            100.0, 50.0, // snap 1
            100.0, 50.0, // snap 2
            100.0, 50.0, // snap 3
        ];
        let ask_p = vec![
            10.1, 10.2, // snap 0
            10.1, 0.0, // snap 1: deep ask depleted!
            10.1, 0.0, // snap 2: deep ask stays empty
            10.1, 10.2, // snap 3: deep ask refills
        ];
        let ask_v = vec![
            100.0, 200.0, // snap 0
            100.0, 0.0, // snap 1
            100.0, 0.0, // snap 2
            100.0, 150.0, // snap 3
        ];

        let out =
            compute_multilevel_ofi_session(&ts, &bid_p, &bid_v, &ask_p, &ask_v, &cfg).unwrap();
        assert!((out.valid_frac - 1.0).abs() < 1e-12);
        // L1 OFI is 0 across all bars
        assert!((out.ofi[0]).abs() < 1e-12);
        assert!((out.ofi[2]).abs() < 1e-12);
        assert!((out.ofi[4]).abs() < 1e-12);
        // L2 OFI: bar 0 = +200, bar 1 = 0, bar 2 = -150
        assert!((out.ofi[1] - 200.0).abs() < 1e-12, "got {}", out.ofi[1]);
        assert!((out.ofi[3] - 0.0).abs() < 1e-12, "got {}", out.ofi[3]);
        assert!((out.ofi[5] - (-150.0)).abs() < 1e-12, "got {}", out.ofi[5]);
        assert!(out.ofi.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn locked_crossed_books_filtered_and_session_boundaries_isolated() {
        let segs = two_session_segments();
        let cfg = LobOfiConfig::try_new(3_000, segs, 1).unwrap();

        let ts = vec![
            34_199_000, // outside session -> discarded
            34_200_500, // seg 0, bar 0, valid: bid=10.0(100), ask=10.2(100), mid=10.1
            34_201_000, // seg 0, bar 0, limit-up ask=0 -> filtered
            34_201_500, // seg 0, bar 0, crossed bid>=ask -> filtered
            34_206_500, // seg 0, bar 2 (bar 1 empty -> ffill!), bid=10.1(150), ask=10.3(80), mid=10.2
            //   dq_b = +150 (price up), dq_a = -100 (price up) => OFI = +250
            46_800_500, // seg 1, bar 3 (new session!), bid=12.0(500), ask=12.2(500), mid=12.1
            //   MUST NOT emit OFI or dp jump from seg 0 close 10.2 -> 12.1!
            46_803_500, // seg 1, bar 4, bid=12.0(400), ask=12.2(600), mid=12.1
                        //   dq_b = -100, dq_a = +100 => OFI = -200
        ];
        let bid_p = vec![9.0, 10.0, 10.0, 10.3, 10.1, 12.0, 12.0];
        let bid_v = vec![10.0, 100.0, 100.0, 100.0, 150.0, 500.0, 400.0];
        let ask_p = vec![9.1, 10.2, 0.0, 10.2, 10.3, 12.2, 12.2];
        let ask_v = vec![10.0, 100.0, 0.0, 100.0, 80.0, 500.0, 600.0];

        let out =
            compute_multilevel_ofi_session(&ts, &bid_p, &bid_v, &ask_p, &ask_v, &cfg).unwrap();
        // 6 in-session snaps, 4 valid => valid_frac = 4/6
        assert!((out.valid_frac - 4.0 / 6.0).abs() < 1e-12);
        // Bar 0: initial snap only => OFI = 0, dp = 0
        assert!((out.ofi[0]).abs() < 1e-12);
        assert!((out.dp[0]).abs() < 1e-12);
        // Bar 1 (empty): ffilled from bar 0 => mid = 10.1, avg_depth = 100.0, dp = 0
        assert_eq!(out.snap_counts[1], 0);
        assert!((out.mid[1] - 10.1).abs() < 1e-12);
        assert!((out.avg_depth[1] - 100.0).abs() < 1e-12);
        // Bar 2: OFI = +250, dp = +0.1
        assert!((out.ofi[2] - 250.0).abs() < 1e-12);
        assert!((out.dp[2] - 0.1).abs() < 1e-12);
        // Bar 3 (seg 1 start): ZERO cross-session OFI and ZERO cross-session dp jump!
        assert!((out.ofi[3]).abs() < 1e-12);
        assert!((out.dp[3]).abs() < 1e-12);
        assert!((out.ret_bps[3]).abs() < 1e-12);
        // Bar 4: OFI = -200
        assert!((out.ofi[4] - (-200.0)).abs() < 1e-12);

        // MLOFI normalization parity (contemporaneous vs causal fixed denominator)
        let mlofi =
            compute_mlofi_normalized(&out.ofi, &out.avg_depth, 5, 1, 1, 1e-6, None).unwrap();
        let expected_bar2 = 250.0 / (0.5 * (150.0 + 80.0) + 1e-6);
        assert!((mlofi[2] - expected_bar2).abs() < 1e-12);

        let mlofi_causal =
            compute_mlofi_normalized(&out.ofi, &out.avg_depth, 5, 1, 1, 1e-6, Some(&[200.0]))
                .unwrap();
        assert!((mlofi_causal[2] - 250.0 / (200.0 + 1e-6)).abs() < 1e-12);
    }

    #[test]
    fn trade_imbalance_drops_zero_price_cancels_and_out_of_session_ticks() {
        let segs = two_session_segments();
        let ts = vec![
            34_199_999, // pre-open -> dropped
            34_200_100, // bar 0, valid Buy 300 @ 10.0
            34_200_200, // bar 0, SZSE cancel price == 0.0 -> dropped!
            34_200_300, // bar 0, valid Sell 100 @ 10.0
            34_200_400, // bar 0, Neutral 50 @ 10.0 (adds to vol, 0 to ti)
            46_800_500, // bar 3, valid Sell 200 @ 10.5
        ];
        let prices = vec![10.0, 10.0, 0.0, 10.0, 10.0, 10.5];
        let qtys = vec![500.0, 300.0, 999.0, 100.0, 50.0, 200.0];
        let sides = vec![
            TradeSide::Buy,
            TradeSide::Buy,
            TradeSide::Sell,
            TradeSide::Sell,
            TradeSide::Neutral,
            TradeSide::Sell,
        ];

        let out =
            compute_trade_imbalance_session(&ts, &prices, &qtys, &sides, 3_000, &segs).unwrap();
        assert_eq!(out.n_valid_trades, 4);
        assert_eq!(out.n_dropped_trades, 2);
        // Bar 0: ti = +300 - 100 = +200, trade_vol = 450, buy_vol = 300, sell_vol = 100
        assert!((out.ti[0] - 200.0).abs() < 1e-12);
        assert!((out.trade_vol[0] - 450.0).abs() < 1e-12);
        assert!((out.buy_vol[0] - 300.0).abs() < 1e-12);
        assert!((out.sell_vol[0] - 100.0).abs() < 1e-12);
        // Bar 3: ti = -200, trade_notional = 2100.0
        assert!((out.ti[3] - (-200.0)).abs() < 1e-12);
        assert!((out.trade_notional[3] - 2100.0).abs() < 1e-12);
    }

    #[test]
    fn resample_ret_bps_compounds_exactly_matching_direct_k_dt() {
        // Two +10% (+1000 bps) steps in bucket 0 of seg 0 (10.0 -> 11.0 -> 12.1 => exact +2100 bps,
        // NOT naive sum +2000 bps!), followed by a +10% then -10% bucket 1 (12.1 -> 13.31 -> 11.979
        // => exact -100 bps, NOT 0 bps!), plus a disjoint seg 1 starting at 20.0 -> 22.0 -> 24.2 (+2100 bps).
        let segs = vec![
            SessionSegment::new(0, 34_200_000, 34_212_000).unwrap(), // 4 x 3s = 2 x 6s
            SessionSegment::new(1, 46_800_000, 46_806_000).unwrap(), // 2 x 3s = 1 x 6s
        ];
        // Place two snaps in bar 0 so bar 0 itself has a non-zero initial move (first_mid_s = 10.0 -> 11.0),
        // then 1 snap per subsequent 3s bar.
        let ts = vec![
            34_200_100, // bar 0 init: mid = 10.0
            34_201_500, // bar 0 end:  mid = 11.0 (+10%)
            34_204_000, // bar 1:      mid = 12.1 (+10% => bucket 0 exact +2100 bps)
            34_207_000, // bar 2:      mid = 13.31 (+10%)
            34_210_000, // bar 3:      mid = 11.979 (-10% => bucket 1 exact -100 bps)
            46_800_100, // seg 1 bar 0 init: mid = 20.0
            46_801_500, // seg 1 bar 0 end:  mid = 22.0 (+10%)
            46_804_000, // seg 1 bar 1:      mid = 24.2 (+10% => seg 1 bucket 0 exact +2100 bps)
        ];
        let mids = [10.0, 11.0, 12.1, 13.31, 11.979, 20.0, 22.0, 24.2];
        let bid_p: Vec<f64> = mids.iter().map(|&m| m - 0.01).collect();
        let ask_p: Vec<f64> = mids.iter().map(|&m| m + 0.01).collect();
        let bid_v = vec![100.0; mids.len()];
        let ask_v = vec![100.0; mids.len()];

        let cfg_3s = LobOfiConfig::try_new(3_000, segs.clone(), 1).unwrap();
        let cfg_6s = LobOfiConfig::try_new(6_000, segs, 1).unwrap();

        let out_3s =
            compute_multilevel_ofi_session(&ts, &bid_p, &bid_v, &ask_p, &ask_v, &cfg_3s).unwrap();
        let resampled_6s = out_3s.resample(2).unwrap();
        let direct_6s =
            compute_multilevel_ofi_session(&ts, &bid_p, &bid_v, &ask_p, &ask_v, &cfg_6s).unwrap();

        assert_eq!(resampled_6s.axis.n_bars(), 3);
        assert_eq!(direct_6s.axis.n_bars(), 3);
        let expected = [2100.0, -100.0, 2100.0];
        for b in 0..3 {
            assert!(
                (resampled_6s.ret_bps[b] - direct_6s.ret_bps[b]).abs() < 1e-11,
                "bar {b}: resampled {} vs direct {}",
                resampled_6s.ret_bps[b],
                direct_6s.ret_bps[b]
            );
            assert!(
                (resampled_6s.ret_bps[b] - expected[b]).abs() < 1e-11,
                "bar {b}: got {} expected {}",
                resampled_6s.ret_bps[b],
                expected[b]
            );
            assert!((resampled_6s.dp[b] - direct_6s.dp[b]).abs() < 1e-11);
        }
    }
}
