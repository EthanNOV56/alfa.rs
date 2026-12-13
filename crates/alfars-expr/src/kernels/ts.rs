//! Unified rolling/time-series, elementwise, and vector operator kernels (ADR-010).
//!
//! NaN = missing placeholder; Inf is rejected by the engine hygiene layer
//! (never produced by kernels except where noted).

mod conditional;
mod moments;
mod ols;
mod rank_decay;
mod rolling;

pub(crate) use conditional::{
    CondAggKind, binary_value, elementwise_binary, elementwise_binary_scalar_left,
    elementwise_binary_scalar_right, elementwise_clip, elementwise_cmp_safe, elementwise_fma,
    elementwise_signed_power, elementwise_unary, panel_ts_cond_sliding, quesval, quesval2,
    ts_cond_agg, ts_streak, ts_topk_mean, unary_value, vec_index, vec_reduce,
};
pub(crate) use moments::{
    panel_ts_bivariate, panel_ts_skew_kurt, panel_ts_std, ts_mad, ts_mad_min_samples, ts_var,
    ts_zscore,
};
#[cfg(test)]
pub(crate) use ols::ts_regbeta;
pub(crate) use ols::{
    TsRegKind, panel_ts_regbeta, panel_ts_regresi_1, panel_ts_regression, ts_ols_intercept,
    ts_ols_slope, ts_regresi_min_samples, ts_rsquare_bivariate, ts_slope_min_samples,
};
#[cfg(test)]
pub(crate) use rank_decay::{ema, sma, ts_product, ts_product_sliding_reference, ts_rank};
pub(crate) use rank_decay::{
    finite_product, panel_ts_decay_exp, panel_ts_decay_linear, panel_ts_product, panel_ts_rank,
    panel_ts_sma, source_ewm_mean, ts_mass_selection, ts_rankcorr,
};
pub(crate) use rolling::{
    apply_min_samples_bivariate, apply_min_samples_unary, cumulative_sum, ffill, nanmax, nanmean,
    nanmedian, nanmin, nanquantile, nanstd, nansum, panel_returns, panel_ts_argmax_argmin,
    panel_ts_count, panel_ts_delay, panel_ts_delta, panel_ts_min_max, panel_ts_quantile,
    panel_ts_total, returns_lag, ts_cummax, ts_cummin, ts_cumprod, ts_expanding_mean,
    ts_expanding_std,
};

#[cfg(test)]
use ndarray::{Array2, ArrayView2};

#[cfg(test)]
#[inline]
fn col_view(x: &[f64]) -> ArrayView2<'_, f64> {
    ndarray::ArrayView1::from(x).insert_axis(ndarray::Axis(1))
}

#[cfg(test)]
#[inline]
fn col_vec(panel: Array2<f64>) -> Vec<f64> {
    panel.into_raw_vec_and_offset().0
}

#[cfg(test)]
pub(crate) fn ts_mean(x: &[f64], w: usize) -> Vec<f64> {
    col_vec(panel_ts_total(col_view(x), w, true))
}

#[cfg(test)]
pub(crate) fn ts_sum(x: &[f64], w: usize) -> Vec<f64> {
    col_vec(panel_ts_total(col_view(x), w, false))
}

#[cfg(test)]
pub(crate) fn ts_count(x: &[f64], w: usize) -> Vec<f64> {
    col_vec(panel_ts_count(col_view(x), w))
}

#[cfg(test)]
pub(crate) fn ts_std(x: &[f64], w: usize) -> Vec<f64> {
    col_vec(panel_ts_std(col_view(x), w))
}

#[cfg(test)]
pub(crate) fn ts_delta(x: &[f64], w: usize) -> Vec<f64> {
    col_vec(panel_ts_delta(col_view(x), w))
}

#[cfg(test)]
pub(crate) fn ts_delay(x: &[f64], w: usize) -> Vec<f64> {
    col_vec(panel_ts_delay(col_view(x), w))
}

#[cfg(test)]
pub(crate) fn ts_cov(x: &[f64], y: &[f64], w: usize) -> Vec<f64> {
    let n = x.len().min(y.len());
    col_vec(panel_ts_bivariate(
        col_view(&x[..n]),
        col_view(&y[..n]),
        w,
        false,
    ))
}

#[cfg(test)]
pub(crate) fn ts_corr(x: &[f64], y: &[f64], w: usize) -> Vec<f64> {
    let n = x.len().min(y.len());
    col_vec(panel_ts_bivariate(
        col_view(&x[..n]),
        col_view(&y[..n]),
        w,
        true,
    ))
}

#[cfg(test)]
pub(crate) fn ts_regression(x: &[f64], w: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let v = col_view(x);
    (
        col_vec(panel_ts_regression(v, w, TsRegKind::Slope)),
        col_vec(panel_ts_regression(v, w, TsRegKind::Rsquare)),
        col_vec(panel_ts_regression(v, w, TsRegKind::Resi)),
    )
}

#[cfg(test)]
pub(crate) fn ts_decay_linear(x: &[f64], w: usize) -> Vec<f64> {
    col_vec(panel_ts_decay_linear(col_view(x), w))
}

#[cfg(test)]
pub(crate) fn ts_skew(x: &[f64], w: usize, min_samples: usize) -> Vec<f64> {
    col_vec(panel_ts_skew_kurt(col_view(x), w, min_samples, false))
}

#[cfg(test)]
pub(crate) fn ts_kurt(x: &[f64], w: usize, min_samples: usize) -> Vec<f64> {
    col_vec(panel_ts_skew_kurt(col_view(x), w, min_samples, true))
}
