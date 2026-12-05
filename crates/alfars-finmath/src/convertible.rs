//! Convertible bond binomial tree pricer (Tsiveriotis-Fernandes split discounting).

/// Tsiveriotis-Fernandes (1998) split-discounting convertible bond binomial pricer inputs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TfBinomialCbParams {
    pub spot: f64,
    pub conv_price: f64,
    pub face: f64,
    pub redemp: f64,
    pub tau: f64,
    pub rf: f64,
    pub vol: f64,
    pub credit_spread: f64,
    pub n_steps: usize,
    pub call_trigger_cv: f64,
    pub call_start_time: f64,
    pub call_price: f64,
    pub put_start_time: f64,
    pub put_price: f64,
    pub coupon: f64,
    pub final_coupon_included: bool,
}

/// Evaluate Tsiveriotis-Fernandes (1998) split-discounting convertible bond value.
#[must_use]
pub fn tf_binomial_cb_scalar(p: TfBinomialCbParams) -> f64 {
    if !(p.spot.is_finite()
        && p.conv_price.is_finite()
        && p.face.is_finite()
        && p.redemp.is_finite()
        && p.tau.is_finite()
        && p.rf.is_finite()
        && p.vol.is_finite()
        && p.credit_spread.is_finite()
        && p.coupon.is_finite())
    {
        return f64::NAN;
    }
    if p.spot <= 0.0
        || p.conv_price <= 0.0
        || p.face <= 0.0
        || p.redemp <= 0.0
        || p.tau < 0.0
        || p.vol <= 0.0
        || p.credit_spread < 0.0
        || p.coupon < 0.0
        || p.n_steps == 0
        || p.n_steps > 2000
    {
        return f64::NAN;
    }

    let conv_ratio = p.face / p.conv_price;
    if p.tau == 0.0 {
        let out = (conv_ratio * p.spot).max(p.redemp);
        return if out.is_finite() { out } else { f64::NAN };
    }

    let n = p.n_steps;
    let Ok(n_i32) = i32::try_from(n) else {
        return f64::NAN;
    };
    let dt = p.tau / f64::from(n_i32);
    let sqrt_dt = dt.sqrt();
    let vol_sqrt_dt = p.vol * sqrt_dt;
    let u = vol_sqrt_dt.exp();
    let d = (-vol_sqrt_dt).exp();
    let er_dt = (p.rf * dt).exp();
    let prob = (er_dt - d) / (u - d);
    if !(prob.is_finite() && prob > 0.0 && prob < 1.0) {
        return f64::NAN;
    }

    let df_rf = (-p.rf * dt).exp();
    let df_cs = (-(p.rf + p.credit_spread) * dt).exp();
    if !(df_rf.is_finite() && df_cs.is_finite()) {
        return f64::NAN;
    }

    let has_call = p.call_price.is_finite() && p.call_price > 0.0;
    let call_trig = if p.call_trigger_cv.is_finite() {
        p.call_trigger_cv
    } else {
        0.0
    };
    let call_start = if p.call_start_time.is_finite() {
        p.call_start_time
    } else {
        0.0
    };
    let has_put = p.put_price.is_finite() && p.put_price > 0.0;
    let put_start = if p.put_start_time.is_finite() {
        p.put_start_time
    } else {
        0.0
    };

    let base_cv = conv_ratio * p.spot;
    let mut eq = vec![0.0_f64; n + 1];
    let mut bd = vec![0.0_f64; n + 1];

    // Terminal boundary i = n
    for (j, (eq_j, bd_j)) in eq.iter_mut().zip(bd.iter_mut()).enumerate() {
        let Ok(j_i32) = i32::try_from(j) else {
            return f64::NAN;
        };
        let expo = (f64::from(2 * j_i32 - n_i32) * vol_sqrt_dt).clamp(-700.0, 700.0);
        let cv = base_cv * expo.exp();
        if cv >= p.redemp {
            *eq_j = cv;
            *bd_j = 0.0;
        } else {
            *eq_j = 0.0;
            *bd_j = p.redemp;
        }
    }

    let one_minus_p = 1.0 - prob;
    for i in (0..n).rev() {
        let Ok(i_i32) = i32::try_from(i) else {
            return f64::NAN;
        };
        let t_i = f64::from(i_i32) * dt;
        let step_cpn = if p.final_coupon_included && t_i > p.tau - 1.0 {
            0.0
        } else {
            p.face * p.coupon * dt * df_cs
        };
        for j in 0..=i {
            let Ok(j_i32) = i32::try_from(j) else {
                return f64::NAN;
            };
            let (Some(&eq_lo), Some(&eq_hi), Some(&bd_lo), Some(&bd_hi)) =
                (eq.get(j), eq.get(j + 1), bd.get(j), bd.get(j + 1))
            else {
                return f64::NAN;
            };
            let mut e = df_rf * (prob * eq_hi + one_minus_p * eq_lo);
            let mut b = df_cs * (prob * bd_hi + one_minus_p * bd_lo) + step_cpn;
            let expo = (f64::from(2 * j_i32 - i_i32) * vol_sqrt_dt).clamp(-700.0, 700.0);
            let cv = base_cv * expo.exp();

            // 1. Soft-trigger / windowed Call
            if has_call && t_i >= call_start && cv >= call_trig && (e + b) > p.call_price {
                if cv >= p.call_price {
                    e = cv;
                    b = 0.0;
                } else {
                    e = 0.0;
                    b = p.call_price;
                }
            }
            // 2. Windowed Put
            if has_put && t_i >= put_start && (e + b) < p.put_price && p.put_price >= cv {
                e = 0.0;
                b = p.put_price;
            }
            // 3. American Conversion
            if cv > (e + b) {
                e = cv;
                b = 0.0;
            }
            if let (Some(eq_slot), Some(bd_slot)) = (eq.get_mut(j), bd.get_mut(j)) {
                *eq_slot = e;
                *bd_slot = b;
            }
        }
    }

    let out = match (eq.first(), bd.first()) {
        (Some(&e0), Some(&b0)) => e0 + b0,
        _ => f64::NAN,
    };
    if out.is_finite() { out } else { f64::NAN }
}
