//! Daily-panel microstructure operators (AF-073A):
//! - `crowd_contrast`: cross-sectional within-bucket crowding contrast (optional
//!   equal-frequency discretization matching `cs_qbucket`).
//! - `volume_clock_vpin`: strictly causal per-symbol $O(1)$-spike-safe volume-clock VPIN.
//! - `ekop_pin_mle`: strictly causal rolling EKOP (1996) PIN via deterministic
//!   log-sum-exp Expectation-Maximization on the 3-state Poisson mixture.
#![allow(
    clippy::needless_range_loop,
    reason = "index-heavy rolling microstructure and EM matrix loops"
)]

use alfars_finmath::norm_cdf;

use super::group as group_stats;

/// Cross-sectional crowding contrast on a single date row:
/// `expr - mean(expr | bucket)` strictly over finite active entries.
///
/// When `n_buckets = Some(k)` (`k >= 2`), first discretizes `bucket` into
/// equal-frequency buckets `1..=k` over finite active entries (exact same
/// ranking formula as `cs_qbucket_panel`), then demeans `expr` within each bucket.
pub(crate) fn crowd_contrast_row(
    expr: &[f64],
    bucket: &[f64],
    n_buckets: Option<usize>,
) -> Vec<f64> {
    let n = expr.len();
    if n == 0 || bucket.len() != n {
        return vec![f64::NAN; n];
    }
    match n_buckets {
        None => group_stats::group_demean(expr, bucket),
        Some(k) => {
            if k < 2 {
                return vec![f64::NAN; n];
            }
            let kf = k as f64;
            let max_b = (k - 1) as f64;
            let mut order: Vec<(f64, usize)> = Vec::with_capacity(n);
            for (i, &v) in bucket.iter().enumerate() {
                if v.is_finite() {
                    order.push((if v == 0.0 { 0.0 } else { v }, i));
                }
            }
            let m = order.len();
            if m == 0 {
                return vec![f64::NAN; n];
            }
            order.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let mf = m as f64;
            let mut discretized = vec![f64::NAN; n];
            let mut start = 0;
            while start < m {
                let Some(&(start_val, _)) = order.get(start) else {
                    break;
                };
                let mut end = start + 1;
                while order.get(end).is_some_and(|&(v, _)| v == start_val) {
                    end += 1;
                }
                let rank_avg = 0.5 * ((start + 1 + end) as f64);
                let b_id = (((rank_avg - 1.0) * kf) / mf).floor().clamp(0.0, max_b) + 1.0;
                for &(_, idx) in order.get(start..end).unwrap_or_default() {
                    if let Some(slot) = discretized.get_mut(idx) {
                        *slot = b_id;
                    }
                }
                start = end;
            }
            group_stats::group_demean(expr, &discretized)
        }
    }
}

struct VolumeClockState {
    window_buckets: usize,
    ring: Vec<f64>,
    ring_head: usize,
    ring_len: usize,
    ring_sum: f64,
    total_completed: u64,
    cur_vol: f64,
    cur_buy: f64,
    cur_sell: f64,
}

impl VolumeClockState {
    fn new(window_buckets: usize) -> Self {
        Self {
            window_buckets,
            ring: vec![0.0_f64; window_buckets],
            ring_head: 0,
            ring_len: 0,
            ring_sum: 0.0,
            total_completed: 0,
            cur_vol: 0.0,
            cur_buy: 0.0,
            cur_sell: 0.0,
        }
    }

    #[inline]
    fn push_ring_only(&mut self, imb: f64) {
        if self.ring_len < self.window_buckets {
            if let Some(slot) = self.ring.get_mut(self.ring_len) {
                *slot = imb;
            }
            self.ring_len += 1;
            self.ring_sum += imb;
        } else {
            let old = if let Some(slot) = self.ring.get_mut(self.ring_head) {
                std::mem::replace(slot, imb)
            } else {
                0.0
            };
            self.ring_head = (self.ring_head + 1) % self.window_buckets;
            self.ring_sum = (self.ring_sum - old + imb).max(0.0);
        }
    }

    #[inline]
    fn push_bucket(&mut self, imb: f64) {
        self.total_completed = self.total_completed.saturating_add(1);
        self.push_ring_only(imb);
    }

    fn feed_bar(&mut self, vol: f64, p_buy: f64, vb: f64) {
        if !(vol.is_finite() && vol > 0.0 && vb.is_finite() && vb > 0.0 && p_buy.is_finite()) {
            return;
        }
        let pb = p_buy.clamp(0.0, 1.0);
        let ps = 1.0 - pb;
        let mut rem = vol;

        // 1. Complete any in-progress partial bucket first.
        if self.cur_vol > 0.0 {
            let need = (vb - self.cur_vol).max(0.0);
            if rem < need {
                self.cur_vol += rem;
                self.cur_buy += rem * pb;
                self.cur_sell += rem * ps;
                return;
            }
            self.cur_buy += need * pb;
            self.cur_sell += need * ps;
            let imb = ((self.cur_buy - self.cur_sell).abs() / vb).clamp(0.0, 1.0);
            self.push_bucket(imb);
            self.cur_vol = 0.0;
            self.cur_buy = 0.0;
            self.cur_sell = 0.0;
            rem -= need;
        }

        // 2. O(1) / O(window_buckets) bulk consumption of complete buckets.
        if rem >= vb {
            let n_full_f = (rem / vb).floor();
            let bar_imb = (2.0 * pb - 1.0).abs().clamp(0.0, 1.0);
            let copies = if n_full_f >= self.window_buckets as f64 {
                self.window_buckets
            } else {
                n_full_f as usize
            };
            let n_full_u64 = if n_full_f >= u64::MAX as f64 {
                u64::MAX
            } else {
                n_full_f as u64
            };
            self.total_completed = self.total_completed.saturating_add(n_full_u64);
            if copies == self.window_buckets {
                self.ring.fill(bar_imb);
                self.ring_head = 0;
                self.ring_len = self.window_buckets;
                self.ring_sum = bar_imb * (self.window_buckets as f64);
            } else {
                for _ in 0..copies {
                    self.push_ring_only(bar_imb);
                }
            }
            rem = (rem - n_full_f * vb).max(0.0);
            if rem >= vb {
                rem = 0.0;
            }
        }

        // 3. Carry leftover volume into the new partial bucket.
        if rem > 0.0 {
            self.cur_vol = rem;
            self.cur_buy = rem * pb;
            self.cur_sell = rem * ps;
        }
    }

    #[inline]
    fn current_vpin(&self, min_buckets: usize) -> f64 {
        if self.total_completed < (min_buckets as u64) || self.ring_len == 0 {
            return f64::NAN;
        }
        let sum = if self.ring_len <= 512 {
            self.ring.iter().take(self.ring_len).copied().sum::<f64>()
        } else {
            self.ring_sum
        };
        let mean = sum / (self.ring_len as f64);
        if mean.is_finite() {
            mean.clamp(0.0, 1.0)
        } else {
            f64::NAN
        }
    }
}

/// Strictly causal per-symbol $O(1)$-spike-safe volume-clock VPIN (`tol = 0.0`
/// prefix-truncation invariant).
///
/// - Causal bar price changes `dp_t = P_t - P_{t-1}` and strictly causal RMS
///   scale `sigma_t = sqrt(mean(dp_{<=t}^2))` using only bars `<= t`.
/// - Bulk Volume Classification (BVC): `p_buy_t = norm_cdf(dp_t / sigma_t)`
///   when `sigma_t > 1e-12`, else `0.5`.
/// - Bucket size `V_bucket`: uses explicit positive `bucket_size` if provided,
///   otherwise calibrates strictly causally from the first
///   `cal_n = n_buckets.clamp(2, 10)` positive-volume bars and replays that
///   prefix into the volume clock.
/// - Emits rolling mean bucket imbalance in `[0.0, 1.0]` over the last
///   `window_buckets` completed buckets once `total_completed >= min_buckets`.
pub(crate) fn volume_clock_vpin_series(
    price: &[f64],
    volume: &[f64],
    n_buckets: usize,
    window_buckets: usize,
    min_buckets: usize,
    bucket_size: Option<f64>,
) -> Vec<f64> {
    let n = price.len();
    let mut out = vec![f64::NAN; n];
    if n == 0 || volume.len() != n || n_buckets == 0 || window_buckets == 0 || min_buckets == 0 {
        return out;
    }

    let mut v_bucket = match bucket_size {
        Some(bs) if bs.is_finite() && bs > 0.0 => Some(bs),
        Some(bs) if bs.is_finite() && bs == 0.0 => None,
        Some(_) => return out,
        None => None,
    };

    let cal_n = n_buckets.clamp(2, 10);
    let mut cal_buf: Vec<(f64, f64)> = Vec::with_capacity(cal_n);
    let mut state = VolumeClockState::new(window_buckets);

    let mut prev_price: Option<f64> = None;
    let mut dp_sq_sum = 0.0_f64;
    let mut dp_count = 0usize;

    for (out_slot, (&p, &v)) in out.iter_mut().zip(price.iter().zip(volume.iter())) {
        if !p.is_finite() || !v.is_finite() {
            continue;
        }

        let p_buy = if let Some(pp) = prev_price {
            let dp = p - pp;
            if dp.is_finite() {
                dp_sq_sum += dp * dp;
                dp_count += 1;
                let sigma = (dp_sq_sum / (dp_count as f64)).sqrt();
                if sigma.is_finite() && sigma > 1e-12 {
                    norm_cdf(dp / sigma)
                } else {
                    0.5
                }
            } else {
                0.5
            }
        } else {
            0.5
        };
        prev_price = Some(p);

        if v > 0.0 {
            if let Some(vb) = v_bucket {
                state.feed_bar(v, p_buy, vb);
            } else {
                cal_buf.push((v, p_buy));
                if cal_buf.len() == cal_n {
                    let sum_vol: f64 = cal_buf.iter().map(|(vol, _)| *vol).sum();
                    let vb = sum_vol / (cal_n as f64);
                    if vb.is_finite() && vb > 0.0 {
                        v_bucket = Some(vb);
                        for &(vol_k, pb_k) in &cal_buf {
                            state.feed_bar(vol_k, pb_k, vb);
                        }
                        cal_buf.clear();
                    }
                }
            }
        }

        if v_bucket.is_some() {
            *out_slot = state.current_vpin(min_buckets);
        }
    }

    out
}

/// Strictly causal rolling EKOP (1996) Probability of Informed Trading (PIN) via
/// deterministic log-sum-exp Expectation-Maximization on the 3-state Poisson mixture:
/// - state 0 (no news, weight `1 - alpha`): `(eps_b, eps_s)`
/// - state 1 (good news, weight `alpha * (1 - delta)`): `(eps_b + mu, eps_s)`
/// - state 2 (bad news, weight `alpha * delta`): `(eps_b, eps_s + mu)`
///
/// Uses a scale-invariant normalization `scale = (max_val / 200.0).max(1.0)` so
/// Poisson log-likelihoods never overflow or underflow. Returns
/// `PIN = (alpha * mu) / (alpha * mu + eps_b + eps_s)` in `(0.0, 1.0)` or `NaN`
/// when insufficient valid observations or degenerate inputs occur.
pub(crate) fn ekop_pin_mle_series(
    buy_cnt: &[f64],
    sell_cnt: &[f64],
    window: usize,
    min_samples: usize,
    max_iter: usize,
    symmetric_eps: bool,
) -> Vec<f64> {
    let n = buy_cnt.len();
    let mut out = vec![f64::NAN; n];
    if n == 0 || sell_cnt.len() != n || window < 3 || max_iter == 0 {
        return out;
    }
    let min_obs = min_samples.max(3);
    let mut bs: Vec<f64> = Vec::with_capacity(window);
    let mut ss: Vec<f64> = Vec::with_capacity(window);

    for (t, out_slot) in out.iter_mut().enumerate() {
        let start = t + 1 - window.min(t + 1);
        bs.clear();
        ss.clear();
        let mut max_val = 0.0_f64;
        for (&bv, &sv) in buy_cnt
            .get(start..=t)
            .unwrap_or_default()
            .iter()
            .zip(sell_cnt.get(start..=t).unwrap_or_default().iter())
        {
            if bv.is_finite() && sv.is_finite() && bv >= 0.0 && sv >= 0.0 {
                bs.push(bv);
                ss.push(sv);
                if bv > max_val {
                    max_val = bv;
                }
                if sv > max_val {
                    max_val = sv;
                }
            }
        }
        let nw = bs.len();
        if nw < min_obs || !max_val.is_finite() || max_val <= 0.0 {
            continue;
        }

        // Scale guard keeps scaled counts in [0, 200] while preserving exact PIN invariance.
        let scale = (max_val / 200.0).max(1.0);
        let inv_scale = 1.0 / scale;
        let nf = nw as f64;
        let mut sum_b = 0.0_f64;
        let mut sum_s = 0.0_f64;
        let mut sum_imb = 0.0_f64;
        for (b, s) in bs.iter_mut().zip(ss.iter_mut()) {
            *b *= inv_scale;
            *s *= inv_scale;
            sum_b += *b;
            sum_s += *s;
            sum_imb += (*b - *s).abs();
        }
        let mean_b = sum_b / nf;
        let mean_s = sum_s / nf;
        let mean_imb = sum_imb / nf;

        // Deterministic moment-based initialization (zero RNG).
        let mut alpha = 0.3_f64;
        let mut delta = 0.5_f64;
        let mut mu = (1.5 * mean_imb).max(1e-3);
        let mut eps_b = (mean_b - 0.5 * alpha * mu).max(0.1 * mean_b).max(1e-3);
        let mut eps_s = (mean_s - 0.5 * alpha * mu).max(0.1 * mean_s).max(1e-3);
        if symmetric_eps {
            let e = 0.5 * (eps_b + eps_s);
            eps_b = e;
            eps_s = e;
        }

        let mut prev_pin = f64::NAN;
        let mut ok = true;

        for iter in 0..max_iter {
            let log_w0 = (1.0 - alpha).ln();
            let log_w1 = (alpha * (1.0 - delta)).ln();
            let log_w2 = (alpha * delta).ln();
            let log_eb = eps_b.ln();
            let log_es = eps_s.ln();
            let log_eb_mu = (eps_b + mu).ln();
            let log_es_mu = (eps_s + mu).ln();

            let q_b = eps_b / (eps_b + mu);
            let q_s = eps_s / (eps_s + mu);
            let p_b_inf = 1.0 - q_b;
            let p_s_inf = 1.0 - q_s;

            let mut sum_r1 = 0.0_f64;
            let mut sum_r2 = 0.0_f64;
            let mut sum_b_uninf = 0.0_f64;
            let mut sum_s_uninf = 0.0_f64;
            let mut sum_inf = 0.0_f64;

            for (&b, &s) in bs.iter().zip(ss.iter()) {
                // Common Poisson normalizing constant (-lgamma(b+1) - lgamma(s+1)) cancels in softmax.
                let l0 = log_w0 + b * log_eb - eps_b + s * log_es - eps_s;
                let l1 = log_w1 + b * log_eb_mu - (eps_b + mu) + s * log_es - eps_s;
                let l2 = log_w2 + b * log_eb - eps_b + s * log_es_mu - (eps_s + mu);
                let m = l0.max(l1).max(l2);
                if !m.is_finite() {
                    ok = false;
                    break;
                }
                let e0 = (l0 - m).exp();
                let e1 = (l1 - m).exp();
                let e2 = (l2 - m).exp();
                let z = e0 + e1 + e2;
                if !z.is_finite() || z <= 0.0 {
                    ok = false;
                    break;
                }
                let r0 = e0 / z;
                let r1 = e1 / z;
                let r2 = e2 / z;

                sum_r1 += r1;
                sum_r2 += r2;
                sum_b_uninf += (r0 + r2 + r1 * q_b) * b;
                sum_s_uninf += (r0 + r1 + r2 * q_s) * s;
                sum_inf += r1 * p_b_inf * b + r2 * p_s_inf * s;
            }
            if !ok {
                break;
            }

            let sum_news = sum_r1 + sum_r2;
            alpha = (sum_news / nf).clamp(1e-6, 1.0 - 1e-6);
            delta = if sum_news > 1e-12 {
                (sum_r2 / sum_news).clamp(1e-6, 1.0 - 1e-6)
            } else {
                0.5
            };
            if symmetric_eps {
                let e = (0.5 * (sum_b_uninf + sum_s_uninf) / nf).max(1e-6);
                eps_b = e;
                eps_s = e;
            } else {
                eps_b = (sum_b_uninf / nf).max(1e-6);
                eps_s = (sum_s_uninf / nf).max(1e-6);
            }
            mu = if sum_news > 1e-12 {
                (sum_inf / sum_news).max(1e-6)
            } else {
                1e-6
            };

            let num = alpha * mu;
            let denom = num + eps_b + eps_s;
            if !(num.is_finite() && denom.is_finite() && denom > 0.0) {
                ok = false;
                break;
            }
            let pin = num / denom;
            if iter >= 5 && prev_pin.is_finite() && (pin - prev_pin).abs() < 1e-10 {
                break;
            }
            prev_pin = pin;
        }

        if ok {
            let num = alpha * mu;
            let denom = num + eps_b + eps_s;
            if num.is_finite() && denom.is_finite() && denom > 0.0 {
                let pin = (num / denom).clamp(1e-12, 1.0 - 1e-12);
                if pin.is_finite() {
                    *out_slot = pin;
                }
            }
        }
    }

    out
}
