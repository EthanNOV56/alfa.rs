//! Vectorized elementwise L0 `alfars-finmath` pricing and probability-distribution
//! wrappers (ADR-010; zero duplicated pricing equations, zero `alfars-data` coupling).

use ndarray::{Array2, ArrayView2};

#[inline]
fn opt_contiguous_slice<'a>(view: Option<ArrayView2<'a, f64>>) -> Option<Option<&'a [f64]>> {
    match view {
        None => Some(None),
        Some(v) => v.to_slice().map(Some),
    }
}

/// Elementwise Black-Scholes European call implied volatility solver (AF-050).
///
/// Delegates to [`alfars_finmath::bs_implied_vol_scalar`] and guarantees
/// zero `±Inf` outputs (invalid, arbitrage-violating, out-of-bounds, or
/// non-convergent cells emit `f64::NAN`).
pub(crate) fn elementwise_bs_implied_vol(
    option_price: ArrayView2<'_, f64>,
    spot: ArrayView2<'_, f64>,
    strike: ArrayView2<'_, f64>,
    rf: ArrayView2<'_, f64>,
    tau: ArrayView2<'_, f64>,
    min_vol: Option<ArrayView2<'_, f64>>,
    max_vol: Option<ArrayView2<'_, f64>>,
) -> Result<Array2<f64>, String> {
    use alfars_finmath::{DEFAULT_BS_IV_MAX_VOL, DEFAULT_BS_IV_MIN_VOL, bs_implied_vol_scalar};

    let dim = option_price.dim();
    if spot.dim() != dim || strike.dim() != dim || rf.dim() != dim || tau.dim() != dim {
        return Err(format!(
            "bs_implied_vol operand shape mismatch: option_price={dim:?}, spot={:?}, strike={:?}, rf={:?}, tau={:?}",
            spot.dim(),
            strike.dim(),
            rf.dim(),
            tau.dim(),
        ));
    }
    if let Some(mv) = min_vol
        && mv.dim() != dim
    {
        return Err(format!(
            "bs_implied_vol min_vol shape mismatch: expected {dim:?}, got {:?}",
            mv.dim()
        ));
    }
    if let Some(xv) = max_vol
        && xv.dim() != dim
    {
        return Err(format!(
            "bs_implied_vol max_vol shape mismatch: expected {dim:?}, got {:?}",
            xv.dim()
        ));
    }

    let (rows, cols) = dim;
    if let (Some(sp), Some(ss), Some(sk), Some(sr), Some(st), Some(s_min), Some(s_max)) = (
        option_price.as_slice(),
        spot.as_slice(),
        strike.as_slice(),
        rf.as_slice(),
        tau.as_slice(),
        opt_contiguous_slice(min_vol),
        opt_contiguous_slice(max_vol),
    ) {
        let len = sp.len();
        let mut out = vec![f64::NAN; len];
        const PAR_THRESHOLD: usize = 4_096;
        const PAR_CHUNK: usize = 1_024;
        if len >= PAR_THRESHOLD {
            use rayon::prelude::*;
            out.par_chunks_mut(PAR_CHUNK)
                .enumerate()
                .for_each(|(chunk_idx, chunk)| {
                    let base = chunk_idx * PAR_CHUNK;
                    for (offset, dst) in chunk.iter_mut().enumerate() {
                        let i = base + offset;
                        let lo = s_min.map_or(DEFAULT_BS_IV_MIN_VOL, |s| s[i]);
                        let hi = s_max.map_or(DEFAULT_BS_IV_MAX_VOL, |s| s[i]);
                        let v = bs_implied_vol_scalar(sp[i], ss[i], sk[i], sr[i], st[i], lo, hi);
                        *dst = if v.is_finite() { v } else { f64::NAN };
                    }
                });
        } else {
            for (i, dst) in out.iter_mut().enumerate() {
                let lo = s_min.map_or(DEFAULT_BS_IV_MIN_VOL, |s| s[i]);
                let hi = s_max.map_or(DEFAULT_BS_IV_MAX_VOL, |s| s[i]);
                let v = bs_implied_vol_scalar(sp[i], ss[i], sk[i], sr[i], st[i], lo, hi);
                *dst = if v.is_finite() { v } else { f64::NAN };
            }
        }
        return Array2::from_shape_vec((rows, cols), out)
            .map_err(|err| format!("bs_implied_vol output shape error: {err}"));
    }

    Ok(Array2::from_shape_fn((rows, cols), |idx| {
        let lo = min_vol.map_or(DEFAULT_BS_IV_MIN_VOL, |v| v[idx]);
        let hi = max_vol.map_or(DEFAULT_BS_IV_MAX_VOL, |v| v[idx]);
        let v = bs_implied_vol_scalar(
            option_price[idx],
            spot[idx],
            strike[idx],
            rf[idx],
            tau[idx],
            lo,
            hi,
        );
        if v.is_finite() { v } else { f64::NAN }
    }))
}

/// Elementwise bond Yield-To-Maturity (YTM) solver with optional 6th argument
/// `redemption_inclusive` (AF-051 / AF-070).
///
/// Delegates to [`alfars_finmath::bond_ytm_scalar_with_inclusive`] with defaults
/// `avg_coupon = 1.0`, `continuous = false`, and `redemption_inclusive = false`.
/// Guarantees zero `±Inf` outputs (invalid or non-convergent cells emit `f64::NAN`).
pub(crate) fn elementwise_bond_ytm_with_inclusive(
    price: ArrayView2<'_, f64>,
    remain_years: ArrayView2<'_, f64>,
    redemption: ArrayView2<'_, f64>,
    avg_coupon: Option<ArrayView2<'_, f64>>,
    continuous: Option<ArrayView2<'_, f64>>,
    redemption_inclusive: Option<ArrayView2<'_, f64>>,
) -> Result<Array2<f64>, String> {
    use alfars_finmath::bond_ytm_scalar_with_inclusive;

    const DEFAULT_AVG_COUPON: f64 = 1.0;

    #[inline]
    fn eval_cell(
        p: f64,
        t: f64,
        r: f64,
        c: f64,
        cont_raw: Option<f64>,
        incl_raw: Option<f64>,
    ) -> f64 {
        let cont = match cont_raw {
            None => false,
            Some(v) => {
                if !v.is_finite() {
                    return f64::NAN;
                }
                v != 0.0
            }
        };
        let incl = match incl_raw {
            None => false,
            Some(v) => {
                if !v.is_finite() {
                    return f64::NAN;
                }
                v != 0.0
            }
        };
        let y = bond_ytm_scalar_with_inclusive(p, t, r, c, cont, incl);
        if y.is_finite() { y } else { f64::NAN }
    }

    let dim = price.dim();
    if remain_years.dim() != dim || redemption.dim() != dim {
        return Err(format!(
            "bond_ytm operand shape mismatch: price={dim:?}, remain_years={:?}, redemption={:?}",
            remain_years.dim(),
            redemption.dim(),
        ));
    }
    if let Some(c) = avg_coupon
        && c.dim() != dim
    {
        return Err(format!(
            "bond_ytm avg_coupon shape mismatch: expected {dim:?}, got {:?}",
            c.dim()
        ));
    }
    if let Some(cont) = continuous
        && cont.dim() != dim
    {
        return Err(format!(
            "bond_ytm continuous shape mismatch: expected {dim:?}, got {:?}",
            cont.dim()
        ));
    }
    if let Some(incl) = redemption_inclusive
        && incl.dim() != dim
    {
        return Err(format!(
            "bond_ytm redemption_inclusive shape mismatch: expected {dim:?}, got {:?}",
            incl.dim()
        ));
    }

    let (rows, cols) = dim;
    if let (Some(sp), Some(st), Some(sr), Some(sc), Some(scont), Some(sincl)) = (
        price.as_slice(),
        remain_years.as_slice(),
        redemption.as_slice(),
        opt_contiguous_slice(avg_coupon),
        opt_contiguous_slice(continuous),
        opt_contiguous_slice(redemption_inclusive),
    ) {
        let len = sp.len();
        let mut out = vec![f64::NAN; len];
        let eval_idx = |i: usize| -> f64 {
            let c = sc.map_or(DEFAULT_AVG_COUPON, |s| {
                s.get(i).copied().unwrap_or(f64::NAN)
            });
            let cont_raw = scont.and_then(|s| s.get(i).copied());
            let incl_raw = sincl.and_then(|s| s.get(i).copied());
            eval_cell(
                sp.get(i).copied().unwrap_or(f64::NAN),
                st.get(i).copied().unwrap_or(f64::NAN),
                sr.get(i).copied().unwrap_or(f64::NAN),
                c,
                cont_raw,
                incl_raw,
            )
        };
        const PAR_THRESHOLD: usize = 4_096;
        const PAR_CHUNK: usize = 1_024;
        if len >= PAR_THRESHOLD {
            use rayon::prelude::*;
            out.par_chunks_mut(PAR_CHUNK)
                .enumerate()
                .for_each(|(chunk_idx, chunk)| {
                    let base = chunk_idx * PAR_CHUNK;
                    for (offset, dst) in chunk.iter_mut().enumerate() {
                        *dst = eval_idx(base + offset);
                    }
                });
        } else {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = eval_idx(i);
            }
        }
        return Array2::from_shape_vec((rows, cols), out)
            .map_err(|err| format!("bond_ytm output shape error: {err}"));
    }

    Ok(Array2::from_shape_fn((rows, cols), |idx| {
        let c = avg_coupon.map_or(DEFAULT_AVG_COUPON, |v| {
            v.get(idx).copied().unwrap_or(f64::NAN)
        });
        let cont_raw = continuous.and_then(|v| v.get(idx).copied());
        let incl_raw = redemption_inclusive.and_then(|v| v.get(idx).copied());
        eval_cell(
            price.get(idx).copied().unwrap_or(f64::NAN),
            remain_years.get(idx).copied().unwrap_or(f64::NAN),
            redemption.get(idx).copied().unwrap_or(f64::NAN),
            c,
            cont_raw,
            incl_raw,
        )
    }))
}

/// Elementwise variadic cashflow IRR solver (AF-070).
///
/// Expects `dirty_price` followed by `m >= 1` `(cf_k, t_k)` panel pairs.
/// Delegates to [`alfars_finmath::cashflow_irr_scalar`].
pub(crate) fn elementwise_cashflow_irr(
    dirty_price: ArrayView2<'_, f64>,
    pair_panels: &[ArrayView2<'_, f64>],
) -> Result<Array2<f64>, String> {
    use alfars_finmath::{
        DEFAULT_CASHFLOW_IRR_HIGH, DEFAULT_CASHFLOW_IRR_LOW, cashflow_irr_scalar,
    };

    if pair_panels.len() < 2 || !pair_panels.len().is_multiple_of(2) {
        return Err(format!(
            "cashflow_irr requires 1+ (cf_k, t_k) pairs, got {} pair operands",
            pair_panels.len()
        ));
    }
    let dim = dirty_price.dim();
    for (idx, p) in pair_panels.iter().enumerate() {
        if p.dim() != dim {
            return Err(format!(
                "cashflow_irr arg {} shape mismatch: expected {dim:?}, got {:?}",
                idx + 2,
                p.dim()
            ));
        }
    }
    let m = pair_panels.len() / 2;
    let (rows, cols) = dim;

    let all_slices: Option<Vec<&[f64]>> = pair_panels.iter().map(|p| p.as_slice()).collect();
    if let (Some(sp), Some(slices)) = (dirty_price.as_slice(), all_slices) {
        let len = sp.len();
        let mut out = vec![f64::NAN; len];
        let eval_idx = |i: usize, cfs: &mut [f64], ts: &mut [f64]| -> f64 {
            for (([cf_s, t_s], cf_dst), t_dst) in slices
                .as_chunks::<2>()
                .0
                .iter()
                .zip(cfs.iter_mut())
                .zip(ts.iter_mut())
            {
                *cf_dst = cf_s.get(i).copied().unwrap_or(f64::NAN);
                *t_dst = t_s.get(i).copied().unwrap_or(f64::NAN);
            }
            let y = cashflow_irr_scalar(
                sp.get(i).copied().unwrap_or(f64::NAN),
                cfs,
                ts,
                DEFAULT_CASHFLOW_IRR_LOW,
                DEFAULT_CASHFLOW_IRR_HIGH,
            );
            if y.is_finite() { y } else { f64::NAN }
        };
        const PAR_THRESHOLD: usize = 4_096;
        const PAR_CHUNK: usize = 1_024;
        if len >= PAR_THRESHOLD {
            use rayon::prelude::*;
            out.par_chunks_mut(PAR_CHUNK)
                .enumerate()
                .for_each(|(chunk_idx, chunk)| {
                    let base = chunk_idx * PAR_CHUNK;
                    let mut cfs = vec![0.0_f64; m];
                    let mut ts = vec![0.0_f64; m];
                    for (offset, dst) in chunk.iter_mut().enumerate() {
                        *dst = eval_idx(base + offset, &mut cfs, &mut ts);
                    }
                });
        } else {
            let mut cfs = vec![0.0_f64; m];
            let mut ts = vec![0.0_f64; m];
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = eval_idx(i, &mut cfs, &mut ts);
            }
        }
        return Array2::from_shape_vec((rows, cols), out)
            .map_err(|err| format!("cashflow_irr output shape error: {err}"));
    }

    let mut cfs = vec![0.0_f64; m];
    let mut ts = vec![0.0_f64; m];
    let mut out = Array2::from_elem((rows, cols), f64::NAN);
    for ((r, c), dst) in out.indexed_iter_mut() {
        for (([cf_p, t_p], cf_dst), t_dst) in pair_panels
            .as_chunks::<2>()
            .0
            .iter()
            .zip(cfs.iter_mut())
            .zip(ts.iter_mut())
        {
            *cf_dst = cf_p.get((r, c)).copied().unwrap_or(f64::NAN);
            *t_dst = t_p.get((r, c)).copied().unwrap_or(f64::NAN);
        }
        let y = cashflow_irr_scalar(
            dirty_price.get((r, c)).copied().unwrap_or(f64::NAN),
            &cfs,
            &ts,
            DEFAULT_CASHFLOW_IRR_LOW,
            DEFAULT_CASHFLOW_IRR_HIGH,
        );
        *dst = if y.is_finite() { y } else { f64::NAN };
    }
    Ok(out)
}

/// Elementwise Tsiveriotis-Fernandes (1998) CB binomial pricer (AF-071).
///
/// Expects 8 to 16 scalar panels matching:
/// `(S, K_conv, face, redemp, T, rf, vol, cs[, n_steps=50, call_trigger_cv=0.0,
///   call_start_time=0.0, call_price=NaN, put_start_time=0.0, put_price=NaN,
///   coupon=0.0, final_coupon_included=0.0])`.
pub(crate) fn elementwise_tf_binomial_cb(
    args: &[ArrayView2<'_, f64>],
) -> Result<Array2<f64>, String> {
    use alfars_finmath::{TfBinomialCbParams, tf_binomial_cb_scalar};

    let Some(first_arg) = args.first() else {
        return Err("tf_binomial_cb expects 8 to 16 arguments, got 0".to_string());
    };
    if !(8..=16).contains(&args.len()) {
        return Err(format!(
            "tf_binomial_cb expects 8 to 16 arguments, got {}",
            args.len()
        ));
    }
    let dim = first_arg.dim();
    for (idx, p) in args.iter().enumerate().skip(1) {
        if p.dim() != dim {
            return Err(format!(
                "tf_binomial_cb arg {} shape mismatch: expected {dim:?}, got {:?}",
                idx + 1,
                p.dim()
            ));
        }
    }

    #[inline]
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors Tsiveriotis-Fernandes 16-operand DSL signature"
    )]
    fn eval_cell(
        spot: f64,
        conv_price: f64,
        face: f64,
        redemp: f64,
        tau: f64,
        rf: f64,
        vol: f64,
        credit_spread: f64,
        n_steps_raw: Option<f64>,
        call_trigger_cv: f64,
        call_start_time: f64,
        call_price: f64,
        put_start_time: f64,
        put_price: f64,
        coupon: f64,
        final_coupon_raw: Option<f64>,
    ) -> f64 {
        let n_steps = match n_steps_raw {
            None => 50usize,
            Some(v) => {
                if !v.is_finite() || v < 1.0 || v > 2000.0 || v.fract() != 0.0 {
                    return f64::NAN;
                }
                v as usize
            }
        };
        let final_coupon_included = match final_coupon_raw {
            None => false,
            Some(v) => {
                if !v.is_finite() {
                    return f64::NAN;
                }
                v != 0.0
            }
        };
        let px = tf_binomial_cb_scalar(TfBinomialCbParams {
            spot,
            conv_price,
            face,
            redemp,
            tau,
            rf,
            vol,
            credit_spread,
            n_steps,
            call_trigger_cv,
            call_start_time,
            call_price,
            put_start_time,
            put_price,
            coupon,
            final_coupon_included,
        });
        if px.is_finite() { px } else { f64::NAN }
    }

    let (rows, cols) = dim;
    let all_slices: Option<Vec<&[f64]>> = args.iter().map(|p| p.as_slice()).collect();
    if let Some(slices) = all_slices {
        let len = slices.first().map_or(0, |s| s.len());
        let mut out = vec![f64::NAN; len];
        let s_at = |arg_idx: usize, i: usize| -> f64 {
            slices
                .get(arg_idx)
                .and_then(|s| s.get(i))
                .copied()
                .unwrap_or(f64::NAN)
        };
        let s_opt = |arg_idx: usize, i: usize| -> Option<f64> {
            slices.get(arg_idx).and_then(|s| s.get(i)).copied()
        };
        let eval_idx = |i: usize| -> f64 {
            eval_cell(
                s_at(0, i),
                s_at(1, i),
                s_at(2, i),
                s_at(3, i),
                s_at(4, i),
                s_at(5, i),
                s_at(6, i),
                s_at(7, i),
                s_opt(8, i),
                s_opt(9, i).unwrap_or(0.0),
                s_opt(10, i).unwrap_or(0.0),
                s_opt(11, i).unwrap_or(f64::NAN),
                s_opt(12, i).unwrap_or(0.0),
                s_opt(13, i).unwrap_or(f64::NAN),
                s_opt(14, i).unwrap_or(0.0),
                s_opt(15, i),
            )
        };
        const PAR_THRESHOLD: usize = 512;
        const PAR_CHUNK: usize = 256;
        if len >= PAR_THRESHOLD {
            use rayon::prelude::*;
            out.par_chunks_mut(PAR_CHUNK)
                .enumerate()
                .for_each(|(chunk_idx, chunk)| {
                    let base = chunk_idx * PAR_CHUNK;
                    for (offset, dst) in chunk.iter_mut().enumerate() {
                        *dst = eval_idx(base + offset);
                    }
                });
        } else {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = eval_idx(i);
            }
        }
        return Array2::from_shape_vec((rows, cols), out)
            .map_err(|err| format!("tf_binomial_cb output shape error: {err}"));
    }

    let p_at = |arg_idx: usize, idx: (usize, usize)| -> f64 {
        args.get(arg_idx)
            .and_then(|p| p.get(idx))
            .copied()
            .unwrap_or(f64::NAN)
    };
    let p_opt = |arg_idx: usize, idx: (usize, usize)| -> Option<f64> {
        args.get(arg_idx).and_then(|p| p.get(idx)).copied()
    };
    Ok(Array2::from_shape_fn((rows, cols), |idx| {
        eval_cell(
            p_at(0, idx),
            p_at(1, idx),
            p_at(2, idx),
            p_at(3, idx),
            p_at(4, idx),
            p_at(5, idx),
            p_at(6, idx),
            p_at(7, idx),
            p_opt(8, idx),
            p_opt(9, idx).unwrap_or(0.0),
            p_opt(10, idx).unwrap_or(0.0),
            p_opt(11, idx).unwrap_or(f64::NAN),
            p_opt(12, idx).unwrap_or(0.0),
            p_opt(13, idx).unwrap_or(f64::NAN),
            p_opt(14, idx).unwrap_or(0.0),
            p_opt(15, idx),
        )
    }))
}

/// Elementwise analytical Black-Scholes European option prices & Greeks (AF-071):
/// `bs_call`, `bs_put`, `bs_delta`, `bs_gamma`, `bs_vega`, `bs_theta`.
pub(crate) fn elementwise_bs_metric(
    op: &str,
    spot: ArrayView2<'_, f64>,
    strike: ArrayView2<'_, f64>,
    tau: ArrayView2<'_, f64>,
    vol: ArrayView2<'_, f64>,
    rf: ArrayView2<'_, f64>,
    q: Option<ArrayView2<'_, f64>>,
) -> Result<Array2<f64>, String> {
    use alfars_finmath::{
        bs_call_scalar, bs_delta_scalar, bs_gamma_scalar, bs_put_scalar, bs_theta_scalar,
        bs_vega_scalar,
    };

    let func: fn(f64, f64, f64, f64, f64, f64) -> f64 = match op {
        "bs_call" => bs_call_scalar,
        "bs_put" => bs_put_scalar,
        "bs_delta" => bs_delta_scalar,
        "bs_gamma" => bs_gamma_scalar,
        "bs_vega" => bs_vega_scalar,
        "bs_theta" => bs_theta_scalar,
        _ => return Err(format!("unknown Black-Scholes metric '{op}'")),
    };

    let dim = spot.dim();
    if strike.dim() != dim || tau.dim() != dim || vol.dim() != dim || rf.dim() != dim {
        return Err(format!("{op} operand shape mismatch"));
    }
    if let Some(qv) = q
        && qv.dim() != dim
    {
        return Err(format!("{op} q shape mismatch"));
    }
    let (rows, cols) = dim;
    if let (Some(ss), Some(sk), Some(st), Some(sv), Some(sr), Some(sq)) = (
        spot.as_slice(),
        strike.as_slice(),
        tau.as_slice(),
        vol.as_slice(),
        rf.as_slice(),
        opt_contiguous_slice(q),
    ) {
        let len = ss.len();
        let mut out = vec![f64::NAN; len];
        let eval_idx = |i: usize| -> f64 {
            let qv = sq.map_or(0.0, |s| s.get(i).copied().unwrap_or(f64::NAN));
            let v = func(
                ss.get(i).copied().unwrap_or(f64::NAN),
                sk.get(i).copied().unwrap_or(f64::NAN),
                st.get(i).copied().unwrap_or(f64::NAN),
                sv.get(i).copied().unwrap_or(f64::NAN),
                sr.get(i).copied().unwrap_or(f64::NAN),
                qv,
            );
            if v.is_finite() { v } else { f64::NAN }
        };
        const PAR_THRESHOLD: usize = 8_192;
        const PAR_CHUNK: usize = 2_048;
        if len >= PAR_THRESHOLD {
            use rayon::prelude::*;
            out.par_chunks_mut(PAR_CHUNK)
                .enumerate()
                .for_each(|(chunk_idx, chunk)| {
                    let base = chunk_idx * PAR_CHUNK;
                    for (offset, dst) in chunk.iter_mut().enumerate() {
                        *dst = eval_idx(base + offset);
                    }
                });
        } else {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = eval_idx(i);
            }
        }
        return Array2::from_shape_vec((rows, cols), out)
            .map_err(|err| format!("{op} output shape error: {err}"));
    }

    Ok(Array2::from_shape_fn((rows, cols), |idx| {
        let qv = q.map_or(0.0, |p| p.get(idx).copied().unwrap_or(f64::NAN));
        let v = func(
            spot.get(idx).copied().unwrap_or(f64::NAN),
            strike.get(idx).copied().unwrap_or(f64::NAN),
            tau.get(idx).copied().unwrap_or(f64::NAN),
            vol.get(idx).copied().unwrap_or(f64::NAN),
            rf.get(idx).copied().unwrap_or(f64::NAN),
            qv,
        );
        if v.is_finite() { v } else { f64::NAN }
    }))
}

/// Elementwise discounted Black (1976) forward option implied volatility (AF-071).
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors Black-76 8-operand DSL signature"
)]
pub(crate) fn elementwise_black76_iv(
    option_price: ArrayView2<'_, f64>,
    forward: ArrayView2<'_, f64>,
    strike: ArrayView2<'_, f64>,
    tau: ArrayView2<'_, f64>,
    rf: ArrayView2<'_, f64>,
    is_call: ArrayView2<'_, f64>,
    min_vol: Option<ArrayView2<'_, f64>>,
    max_vol: Option<ArrayView2<'_, f64>>,
) -> Result<Array2<f64>, String> {
    use alfars_finmath::{
        Black76IvParams, DEFAULT_BS_IV_MAX_VOL, DEFAULT_BS_IV_MIN_VOL, black76_iv_scalar,
    };

    let dim = option_price.dim();
    if forward.dim() != dim
        || strike.dim() != dim
        || tau.dim() != dim
        || rf.dim() != dim
        || is_call.dim() != dim
    {
        return Err("black76_iv operand shape mismatch".to_string());
    }
    if let Some(lo) = min_vol
        && lo.dim() != dim
    {
        return Err("black76_iv min_vol shape mismatch".to_string());
    }
    if let Some(hi) = max_vol
        && hi.dim() != dim
    {
        return Err("black76_iv max_vol shape mismatch".to_string());
    }

    #[inline]
    #[allow(
        clippy::too_many_arguments,
        reason = "scalar adapter mirroring Black76IvParams fields"
    )]
    fn eval_cell(px: f64, f: f64, k: f64, t: f64, r: f64, call_flag: f64, lo: f64, hi: f64) -> f64 {
        if !call_flag.is_finite() {
            return f64::NAN;
        }
        let v = black76_iv_scalar(Black76IvParams {
            option_price: px,
            forward: f,
            strike: k,
            tau: t,
            rf: r,
            is_call: call_flag != 0.0,
            min_vol: lo,
            max_vol: hi,
        });
        if v.is_finite() { v } else { f64::NAN }
    }

    let (rows, cols) = dim;
    if let (Some(sp), Some(sf), Some(sk), Some(st), Some(sr), Some(sc), Some(slo), Some(shi)) = (
        option_price.as_slice(),
        forward.as_slice(),
        strike.as_slice(),
        tau.as_slice(),
        rf.as_slice(),
        is_call.as_slice(),
        opt_contiguous_slice(min_vol),
        opt_contiguous_slice(max_vol),
    ) {
        let len = sp.len();
        let mut out = vec![f64::NAN; len];
        let eval_idx = |i: usize| -> f64 {
            let lo = slo.map_or(DEFAULT_BS_IV_MIN_VOL, |s| {
                s.get(i).copied().unwrap_or(f64::NAN)
            });
            let hi = shi.map_or(DEFAULT_BS_IV_MAX_VOL, |s| {
                s.get(i).copied().unwrap_or(f64::NAN)
            });
            eval_cell(
                sp.get(i).copied().unwrap_or(f64::NAN),
                sf.get(i).copied().unwrap_or(f64::NAN),
                sk.get(i).copied().unwrap_or(f64::NAN),
                st.get(i).copied().unwrap_or(f64::NAN),
                sr.get(i).copied().unwrap_or(f64::NAN),
                sc.get(i).copied().unwrap_or(f64::NAN),
                lo,
                hi,
            )
        };
        const PAR_THRESHOLD: usize = 4_096;
        const PAR_CHUNK: usize = 1_024;
        if len >= PAR_THRESHOLD {
            use rayon::prelude::*;
            out.par_chunks_mut(PAR_CHUNK)
                .enumerate()
                .for_each(|(chunk_idx, chunk)| {
                    let base = chunk_idx * PAR_CHUNK;
                    for (offset, dst) in chunk.iter_mut().enumerate() {
                        *dst = eval_idx(base + offset);
                    }
                });
        } else {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = eval_idx(i);
            }
        }
        return Array2::from_shape_vec((rows, cols), out)
            .map_err(|err| format!("black76_iv output shape error: {err}"));
    }

    Ok(Array2::from_shape_fn((rows, cols), |idx| {
        let lo = min_vol.map_or(DEFAULT_BS_IV_MIN_VOL, |p| {
            p.get(idx).copied().unwrap_or(f64::NAN)
        });
        let hi = max_vol.map_or(DEFAULT_BS_IV_MAX_VOL, |p| {
            p.get(idx).copied().unwrap_or(f64::NAN)
        });
        eval_cell(
            option_price.get(idx).copied().unwrap_or(f64::NAN),
            forward.get(idx).copied().unwrap_or(f64::NAN),
            strike.get(idx).copied().unwrap_or(f64::NAN),
            tau.get(idx).copied().unwrap_or(f64::NAN),
            rf.get(idx).copied().unwrap_or(f64::NAN),
            is_call.get(idx).copied().unwrap_or(f64::NAN),
            lo,
            hi,
        )
    }))
}

/// Elementwise discounted Bachelier (normal) forward option implied volatility (AF-071).
pub(crate) fn elementwise_bachelier_iv(
    option_price: ArrayView2<'_, f64>,
    forward: ArrayView2<'_, f64>,
    strike: ArrayView2<'_, f64>,
    tau: ArrayView2<'_, f64>,
    rf: ArrayView2<'_, f64>,
    is_call: ArrayView2<'_, f64>,
) -> Result<Array2<f64>, String> {
    use alfars_finmath::bachelier_iv_scalar;

    let dim = option_price.dim();
    if forward.dim() != dim
        || strike.dim() != dim
        || tau.dim() != dim
        || rf.dim() != dim
        || is_call.dim() != dim
    {
        return Err("bachelier_iv operand shape mismatch".to_string());
    }

    #[inline]
    fn eval_cell(px: f64, f: f64, k: f64, t: f64, r: f64, call_flag: f64) -> f64 {
        if !call_flag.is_finite() {
            return f64::NAN;
        }
        let v = bachelier_iv_scalar(px, f, k, t, r, call_flag != 0.0);
        if v.is_finite() { v } else { f64::NAN }
    }

    let (rows, cols) = dim;
    if let (Some(sp), Some(sf), Some(sk), Some(st), Some(sr), Some(sc)) = (
        option_price.as_slice(),
        forward.as_slice(),
        strike.as_slice(),
        tau.as_slice(),
        rf.as_slice(),
        is_call.as_slice(),
    ) {
        let len = sp.len();
        let mut out = vec![f64::NAN; len];
        let eval_idx = |i: usize| -> f64 {
            eval_cell(
                sp.get(i).copied().unwrap_or(f64::NAN),
                sf.get(i).copied().unwrap_or(f64::NAN),
                sk.get(i).copied().unwrap_or(f64::NAN),
                st.get(i).copied().unwrap_or(f64::NAN),
                sr.get(i).copied().unwrap_or(f64::NAN),
                sc.get(i).copied().unwrap_or(f64::NAN),
            )
        };
        const PAR_THRESHOLD: usize = 4_096;
        const PAR_CHUNK: usize = 1_024;
        if len >= PAR_THRESHOLD {
            use rayon::prelude::*;
            out.par_chunks_mut(PAR_CHUNK)
                .enumerate()
                .for_each(|(chunk_idx, chunk)| {
                    let base = chunk_idx * PAR_CHUNK;
                    for (offset, dst) in chunk.iter_mut().enumerate() {
                        *dst = eval_idx(base + offset);
                    }
                });
        } else {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = eval_idx(i);
            }
        }
        return Array2::from_shape_vec((rows, cols), out)
            .map_err(|err| format!("bachelier_iv output shape error: {err}"));
    }

    Ok(Array2::from_shape_fn((rows, cols), |idx| {
        eval_cell(
            option_price.get(idx).copied().unwrap_or(f64::NAN),
            forward.get(idx).copied().unwrap_or(f64::NAN),
            strike.get(idx).copied().unwrap_or(f64::NAN),
            tau.get(idx).copied().unwrap_or(f64::NAN),
            rf.get(idx).copied().unwrap_or(f64::NAN),
            is_call.get(idx).copied().unwrap_or(f64::NAN),
        )
    }))
}

/// Elementwise Merton (1974) / KMV structural credit Distance-to-Default (AF-071).
pub(crate) fn elementwise_merton_dd(
    equity: ArrayView2<'_, f64>,
    debt: ArrayView2<'_, f64>,
    equity_vol: ArrayView2<'_, f64>,
    rf: ArrayView2<'_, f64>,
    horizon: Option<ArrayView2<'_, f64>>,
) -> Result<Array2<f64>, String> {
    use alfars_finmath::merton_dd_scalar;

    let dim = equity.dim();
    if debt.dim() != dim || equity_vol.dim() != dim || rf.dim() != dim {
        return Err("merton_dd operand shape mismatch".to_string());
    }
    if let Some(h) = horizon
        && h.dim() != dim
    {
        return Err("merton_dd horizon shape mismatch".to_string());
    }

    let (rows, cols) = dim;
    if let (Some(se), Some(sd), Some(sv), Some(sr), Some(sh)) = (
        equity.as_slice(),
        debt.as_slice(),
        equity_vol.as_slice(),
        rf.as_slice(),
        opt_contiguous_slice(horizon),
    ) {
        let len = se.len();
        let mut out = vec![f64::NAN; len];
        let eval_idx = |i: usize| -> f64 {
            let h = sh.map_or(1.0, |s| s.get(i).copied().unwrap_or(f64::NAN));
            let v = merton_dd_scalar(
                se.get(i).copied().unwrap_or(f64::NAN),
                sd.get(i).copied().unwrap_or(f64::NAN),
                sv.get(i).copied().unwrap_or(f64::NAN),
                sr.get(i).copied().unwrap_or(f64::NAN),
                h,
            );
            if v.is_finite() { v } else { f64::NAN }
        };
        const PAR_THRESHOLD: usize = 4_096;
        const PAR_CHUNK: usize = 1_024;
        if len >= PAR_THRESHOLD {
            use rayon::prelude::*;
            out.par_chunks_mut(PAR_CHUNK)
                .enumerate()
                .for_each(|(chunk_idx, chunk)| {
                    let base = chunk_idx * PAR_CHUNK;
                    for (offset, dst) in chunk.iter_mut().enumerate() {
                        *dst = eval_idx(base + offset);
                    }
                });
        } else {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = eval_idx(i);
            }
        }
        return Array2::from_shape_vec((rows, cols), out)
            .map_err(|err| format!("merton_dd output shape error: {err}"));
    }

    Ok(Array2::from_shape_fn((rows, cols), |idx| {
        let h = horizon.map_or(1.0, |p| p.get(idx).copied().unwrap_or(f64::NAN));
        let v = merton_dd_scalar(
            equity.get(idx).copied().unwrap_or(f64::NAN),
            debt.get(idx).copied().unwrap_or(f64::NAN),
            equity_vol.get(idx).copied().unwrap_or(f64::NAN),
            rf.get(idx).copied().unwrap_or(f64::NAN),
            h,
        );
        if v.is_finite() { v } else { f64::NAN }
    }))
}

/// Elementwise Student-t cumulative distribution function `t_cdf(x, df)` (AF-072).
pub(crate) fn elementwise_t_cdf(
    x: ArrayView2<'_, f64>,
    df: ArrayView2<'_, f64>,
) -> Result<Array2<f64>, String> {
    use alfars_finmath::student_t_cdf_scalar;

    let dim = x.dim();
    if df.dim() != dim {
        return Err(format!(
            "t_cdf operand shape mismatch: x={dim:?}, df={:?}",
            df.dim()
        ));
    }
    let (rows, cols) = dim;
    if let (Some(sx), Some(sdf)) = (x.as_slice(), df.as_slice()) {
        let len = sx.len();
        let mut out = vec![f64::NAN; len];
        const PAR_THRESHOLD: usize = 8_192;
        const PAR_CHUNK: usize = 2_048;
        if len >= PAR_THRESHOLD {
            use rayon::prelude::*;
            out.par_chunks_mut(PAR_CHUNK)
                .zip(sx.par_chunks(PAR_CHUNK))
                .zip(sdf.par_chunks(PAR_CHUNK))
                .for_each(|((chunk, cx), cdf)| {
                    for ((dst, &xv), &dfv) in chunk.iter_mut().zip(cx.iter()).zip(cdf.iter()) {
                        let v = student_t_cdf_scalar(xv, dfv);
                        *dst = if v.is_finite() { v } else { f64::NAN };
                    }
                });
        } else {
            for ((dst, &xv), &dfv) in out.iter_mut().zip(sx.iter()).zip(sdf.iter()) {
                let v = student_t_cdf_scalar(xv, dfv);
                *dst = if v.is_finite() { v } else { f64::NAN };
            }
        }
        return Array2::from_shape_vec((rows, cols), out)
            .map_err(|err| format!("t_cdf output shape error: {err}"));
    }

    Ok(Array2::from_shape_fn((rows, cols), |idx| {
        let v = student_t_cdf_scalar(
            x.get(idx).copied().unwrap_or(f64::NAN),
            df.get(idx).copied().unwrap_or(f64::NAN),
        );
        if v.is_finite() { v } else { f64::NAN }
    }))
}

/// Elementwise standard normal inverse CDF `norm_inv(p)` (AF-072).
pub(crate) fn elementwise_norm_inv(p: ArrayView2<'_, f64>) -> Result<Array2<f64>, String> {
    use alfars_finmath::norm_inv_scalar;

    let (rows, cols) = p.dim();
    if let Some(sp) = p.as_slice() {
        let len = sp.len();
        let mut out = vec![f64::NAN; len];
        const PAR_THRESHOLD: usize = 16_384;
        const PAR_CHUNK: usize = 4_096;
        if len >= PAR_THRESHOLD {
            use rayon::prelude::*;
            out.par_chunks_mut(PAR_CHUNK)
                .zip(sp.par_chunks(PAR_CHUNK))
                .for_each(|(chunk, cp)| {
                    for (dst, &pv) in chunk.iter_mut().zip(cp.iter()) {
                        let v = norm_inv_scalar(pv);
                        *dst = if v.is_finite() { v } else { f64::NAN };
                    }
                });
        } else {
            for (dst, &pv) in out.iter_mut().zip(sp.iter()) {
                let v = norm_inv_scalar(pv);
                *dst = if v.is_finite() { v } else { f64::NAN };
            }
        }
        return Array2::from_shape_vec((rows, cols), out)
            .map_err(|err| format!("norm_inv output shape error: {err}"));
    }

    Ok(Array2::from_shape_fn((rows, cols), |idx| {
        let v = norm_inv_scalar(p.get(idx).copied().unwrap_or(f64::NAN));
        if v.is_finite() { v } else { f64::NAN }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use alfars_finmath::bs_call_price_and_vega;

    #[test]
    fn large_parallel_and_strided_kernel_paths_match_scalar_oracle() {
        // 80 x 64 = 5,120 cells >= PAR_THRESHOLD (4,096) exercises rayon par_chunks_mut path.
        let rows = 80;
        let cols = 64;
        let mut opt_px = Array2::zeros((rows, cols));
        let mut spot = Array2::zeros((rows, cols));
        let mut strike = Array2::zeros((rows, cols));
        let mut rf = Array2::zeros((rows, cols));
        let mut tau = Array2::zeros((rows, cols));
        let mut true_vols = Array2::zeros((rows, cols));

        let mut bond_px = Array2::zeros((rows, cols));
        let mut redemp = Array2::zeros((rows, cols));
        let mut coupon = Array2::zeros((rows, cols));
        let mut cont_flag = Array2::zeros((rows, cols));

        for r in 0..rows {
            for c in 0..cols {
                let s = 100.0 + (c as f64) * 0.5;
                let k = 105.0;
                let r_rate = 0.025;
                let t = 1.0 + (r as f64) * 0.05;
                let vol = 0.15 + ((r + c) % 40) as f64 * 0.01;
                let (px, _) = bs_call_price_and_vega(s, k, r_rate, t, vol);
                opt_px[[r, c]] = px;
                spot[[r, c]] = s;
                strike[[r, c]] = k;
                rf[[r, c]] = r_rate;
                tau[[r, c]] = t;
                true_vols[[r, c]] = vol;

                bond_px[[r, c]] = 100.0;
                redemp[[r, c]] = 100.0;
                coupon[[r, c]] = 3.0 + (c % 5) as f64;
                cont_flag[[r, c]] = if r == 0 && c == 0 { f64::NAN } else { 0.0 };
            }
        }

        // Parallel contiguous path for bs_implied_vol
        let iv = elementwise_bs_implied_vol(
            opt_px.view(),
            spot.view(),
            strike.view(),
            rf.view(),
            tau.view(),
            None,
            None,
        )
        .unwrap();
        for r in 0..rows {
            for c in 0..cols {
                assert!((iv[[r, c]] - true_vols[[r, c]]).abs() < 1e-8);
            }
        }

        // Non-contiguous (transposed) fallback path for bs_implied_vol
        let iv_t = elementwise_bs_implied_vol(
            opt_px.t(),
            spot.t(),
            strike.t(),
            rf.t(),
            tau.t(),
            None,
            None,
        )
        .unwrap();
        for r in 0..rows {
            for c in 0..cols {
                assert_eq!(iv_t[[c, r]].to_bits(), iv[[r, c]].to_bits());
            }
        }

        // Parallel contiguous path for bond_ytm (including NaN continuous flag hygiene at (0, 0))
        let ytm = elementwise_bond_ytm_with_inclusive(
            bond_px.view(),
            tau.view(),
            redemp.view(),
            Some(coupon.view()),
            Some(cont_flag.view()),
            None,
        )
        .unwrap();
        assert!(ytm[[0, 0]].is_nan(), "NaN continuous flag must yield NaN");
        for r in 0..rows {
            for c in 0..cols {
                if r == 0 && c == 0 {
                    continue;
                }
                if r % 20 == 0 {
                    let expected = coupon[[r, c]] / 100.0;
                    assert!(
                        (ytm[[r, c]] - expected).abs() < 1e-10,
                        "r={r} c={c} got={} expected={expected}",
                        ytm[[r, c]]
                    );
                } else {
                    assert!(ytm[[r, c]].is_finite());
                }
            }
        }

        // Non-contiguous (transposed) fallback path for bond_ytm
        let ytm_t = elementwise_bond_ytm_with_inclusive(
            bond_px.t(),
            tau.t(),
            redemp.t(),
            Some(coupon.t()),
            Some(cont_flag.t()),
            None,
        )
        .unwrap();
        for r in 0..rows {
            for c in 0..cols {
                assert_eq!(ytm_t[[c, r]].to_bits(), ytm[[r, c]].to_bits());
            }
        }
    }
}
