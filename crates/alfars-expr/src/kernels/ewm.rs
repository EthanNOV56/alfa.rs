//! Causal variable-alpha EMA (`ts_ema_dynamic`) and exponentially weighted
//! moments / bivariate WLS (`ts_ewm_var`, `ts_ewm_std`, `ts_ewm_cov`,
//! `ts_ewm_beta`, `ts_ewm_alpha`, `ts_ewm_resid`) (AF-067).
#![allow(
    clippy::needless_range_loop,
    reason = "index-heavy multi-slice recursive EWM loops"
)]

/// Causal variable-alpha EMA: `state_t = a_t * x_t + (1 - a_t) * state_{t-1}`.
///
/// Initialized at the first jointly valid `(x_t, alpha_t)` with `state = x_t`.
/// When `clamp` is true, finite `alpha_t` is clamped to `[0.0, 1.0]`.
/// When `clamp` is false, `alpha_t` outside `[0.0, 1.0]` is treated as invalid/skipped.
/// Invalid rows emit `NaN` while carrying forward the last finite state.
pub(crate) fn ts_ema_dynamic(
    x: &[f64],
    alpha: &[f64],
    clamp: bool,
    min_samples: usize,
) -> Vec<f64> {
    let n = x.len().min(alpha.len());
    let mut out = vec![f64::NAN; n];
    let min_n = min_samples.max(1);
    let mut state: Option<f64> = None;
    let mut seen = 0usize;

    for (out_slot, (&xt, &at)) in out.iter_mut().zip(x.iter().zip(alpha.iter())) {
        if !xt.is_finite() || !at.is_finite() {
            continue;
        }
        let a = if clamp {
            at.clamp(0.0, 1.0)
        } else if (0.0..=1.0).contains(&at) {
            at
        } else {
            continue;
        };
        seen += 1;
        let next = match state {
            None => xt,
            Some(prev) => a * xt + (1.0 - a) * prev,
        };
        if !next.is_finite() {
            continue;
        }
        state = Some(next);
        if seen >= min_n {
            *out_slot = next;
        }
    }
    out
}

#[inline]
fn alpha_from_halflife(halflife: f64) -> Option<f64> {
    if !halflife.is_finite() || halflife <= 0.0 {
        return None;
    }
    let decay = (-std::f64::consts::LN_2 / halflife).exp();
    let alpha = 1.0 - decay;
    if alpha.is_finite() && alpha > 0.0 && alpha <= 1.0 {
        Some(alpha)
    } else {
        None
    }
}

/// Causal exponentially weighted moving variance or standard deviation matching
/// pandas/Polars `ewm(half_life=hl, adjust=False, ignore_nulls=True)`.
pub(crate) fn ts_ewm_var_or_std(
    x: &[f64],
    halflife: f64,
    min_samples: usize,
    bias: bool,
    take_sqrt: bool,
) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![f64::NAN; n];
    let Some(alpha) = alpha_from_halflife(halflife) else {
        return out;
    };
    let one_m_a = 1.0 - alpha;
    let one_m_a2 = one_m_a * one_m_a;
    let alpha2 = alpha * alpha;
    let min_n = if bias {
        min_samples.max(1)
    } else {
        min_samples.max(2)
    };

    let mut seen = 0usize;
    let mut mean = 0.0_f64;
    let mut biased_var = 0.0_f64;
    let mut sum_w2 = 0.0_f64;

    for (out_slot, &xt) in out.iter_mut().zip(x.iter()) {
        if !xt.is_finite() {
            continue;
        }
        seen += 1;
        if seen == 1 {
            mean = xt;
            biased_var = 0.0;
            sum_w2 = 1.0;
        } else {
            let diff = xt - mean;
            mean += alpha * diff;
            biased_var = one_m_a * (biased_var + alpha * diff * diff);
            sum_w2 = one_m_a2 * sum_w2 + alpha2;
        }
        if seen < min_n {
            continue;
        }
        let val = if bias {
            biased_var.max(0.0)
        } else {
            let denom = 1.0 - sum_w2;
            if denom <= 0.0 || !denom.is_finite() {
                continue;
            }
            (biased_var / denom).max(0.0)
        };
        if val.is_finite() {
            *out_slot = if take_sqrt { val.sqrt() } else { val };
        }
    }
    out
}

/// Causal exponentially weighted moving covariance over jointly finite `(y_t, x_t)`
/// matching pandas/Polars `ewm(half_life=hl, adjust=False, ignore_nulls=True)`.
pub(crate) fn ts_ewm_cov(
    y: &[f64],
    x: &[f64],
    halflife: f64,
    min_samples: usize,
    bias: bool,
) -> Vec<f64> {
    let n = y.len().min(x.len());
    let mut out = vec![f64::NAN; n];
    let Some(alpha) = alpha_from_halflife(halflife) else {
        return out;
    };
    let one_m_a = 1.0 - alpha;
    let one_m_a2 = one_m_a * one_m_a;
    let alpha2 = alpha * alpha;
    let min_n = if bias {
        min_samples.max(1)
    } else {
        min_samples.max(2)
    };

    let mut seen = 0usize;
    let mut mean_y = 0.0_f64;
    let mut mean_x = 0.0_f64;
    let mut biased_cov = 0.0_f64;
    let mut sum_w2 = 0.0_f64;

    for (out_slot, (&yt, &xt)) in out.iter_mut().zip(y.iter().zip(x.iter())) {
        if !yt.is_finite() || !xt.is_finite() {
            continue;
        }
        seen += 1;
        if seen == 1 {
            mean_y = yt;
            mean_x = xt;
            biased_cov = 0.0;
            sum_w2 = 1.0;
        } else {
            let dy = yt - mean_y;
            let dx = xt - mean_x;
            mean_y += alpha * dy;
            mean_x += alpha * dx;
            biased_cov = one_m_a * (biased_cov + alpha * dy * dx);
            sum_w2 = one_m_a2 * sum_w2 + alpha2;
        }
        if seen < min_n {
            continue;
        }
        let val = if bias {
            biased_cov
        } else {
            let denom = 1.0 - sum_w2;
            if denom <= 0.0 || !denom.is_finite() {
                continue;
            }
            biased_cov / denom
        };
        if val.is_finite() {
            *out_slot = val;
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EwmWlsOutput {
    Beta,
    Alpha,
    Resid,
}

/// Causal exponentially weighted bivariate OLS with intercept over jointly finite `(y_t, x_t)`.
pub(crate) fn ts_ewm_wls(
    y: &[f64],
    x: &[f64],
    halflife: f64,
    min_samples: usize,
    output: EwmWlsOutput,
) -> Vec<f64> {
    let n = y.len().min(x.len());
    let mut out = vec![f64::NAN; n];
    let Some(alpha) = alpha_from_halflife(halflife) else {
        return out;
    };
    let one_m_a = 1.0 - alpha;
    let min_n = min_samples.max(2);

    let mut seen = 0usize;
    let mut mean_y = 0.0_f64;
    let mut mean_x = 0.0_f64;
    let mut mean_abs_x = 0.0_f64;
    let mut cov_yx = 0.0_f64;
    let mut var_x = 0.0_f64;

    for (out_slot, (&yt, &xt)) in out.iter_mut().zip(y.iter().zip(x.iter())) {
        if !yt.is_finite() || !xt.is_finite() {
            continue;
        }
        seen += 1;
        if seen == 1 {
            mean_y = yt;
            mean_x = xt;
            mean_abs_x = xt.abs();
            cov_yx = 0.0;
            var_x = 0.0;
        } else {
            let dy = yt - mean_y;
            let dx = xt - mean_x;
            mean_y += alpha * dy;
            mean_x += alpha * dx;
            mean_abs_x = one_m_a * mean_abs_x + alpha * xt.abs();
            cov_yx = one_m_a * (cov_yx + alpha * dy * dx);
            var_x = one_m_a * (var_x + alpha * dx * dx);
        }
        if seen < min_n {
            continue;
        }
        let var_floor = 1e-30_f64.max((1e-12 * mean_abs_x).powi(2));
        if !var_x.is_finite() || var_x <= var_floor || !cov_yx.is_finite() {
            continue;
        }
        let beta = cov_yx / var_x;
        let alpha_hat = mean_y - beta * mean_x;
        let val = match output {
            EwmWlsOutput::Beta => beta,
            EwmWlsOutput::Alpha => alpha_hat,
            EwmWlsOutput::Resid => yt - (alpha_hat + beta * xt),
        };
        if val.is_finite() {
            *out_slot = val;
        }
    }
    out
}
