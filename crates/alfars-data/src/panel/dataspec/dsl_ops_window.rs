//! Stage-1 DSL quantitative pricing, fixed-income, and probability distribution operators (L1).
//!
//! Companion module to `dsl_ops`, delegating scalar math strictly to L0 `alfars-finmath`.

use alfars_finmath::{
    Black76IvParams, DEFAULT_BS_IV_MAX_VOL, DEFAULT_BS_IV_MIN_VOL, DEFAULT_CASHFLOW_IRR_HIGH,
    DEFAULT_CASHFLOW_IRR_LOW, TfBinomialCbParams, bachelier_iv_scalar, black76_iv_scalar,
    bond_ytm_scalar_with_inclusive, bs_call_scalar, bs_delta_scalar, bs_gamma_scalar,
    bs_implied_vol_scalar, bs_put_scalar, bs_theta_scalar, bs_vega_scalar, cashflow_irr_scalar,
    merton_dd_scalar, norm_inv_scalar, student_t_cdf_scalar, tf_binomial_cb_scalar,
};
use rayon::prelude::*;

use crate::DataError;

use super::dsl::{EvalVal, Evaluator};
use super::dsl_ops::{opt_f64_at, unpack_args, valid_f64_at};
use super::dsl_parse::DslAst;

impl<'a> Evaluator<'a> {
    pub(super) fn eval_bs_implied_vol(&self, args: &[DslAst]) -> Result<EvalVal, DataError> {
        let [a0, a1, a2, a3, a4, opt @ ..] = args else {
            return Err(DataError::Contract {
                detail: format!(
                    "bs_implied_vol() expects 5 to 7 arguments \
                     (option_price, spot, strike, rf, tau[, min_vol, max_vol]), got {}",
                    args.len()
                ),
            });
        };
        if opt.len() > 2 {
            return Err(DataError::Contract {
                detail: format!(
                    "bs_implied_vol() expects 5 to 7 arguments \
                     (option_price, spot, strike, rf, tau[, min_vol, max_vol]), got {}",
                    args.len()
                ),
            });
        }
        let n = self.n();
        let (px, px_m) = self.eval(a0)?.as_f64_vec(n);
        let (spot, spot_m) = self.eval(a1)?.as_f64_vec(n);
        let (strike, strike_m) = self.eval(a2)?.as_f64_vec(n);
        let (rf, rf_m) = self.eval(a3)?.as_f64_vec(n);
        let (tau, tau_m) = self.eval(a4)?.as_f64_vec(n);
        let (min_v, min_m) = if let Some(a5) = opt.first() {
            self.eval(a5)?.as_f64_vec(n)
        } else {
            (vec![DEFAULT_BS_IV_MIN_VOL; n], vec![1u8; n])
        };
        let (max_v, max_m) = if let Some(a6) = opt.get(1) {
            self.eval(a6)?.as_f64_vec(n)
        } else {
            (vec![DEFAULT_BS_IV_MAX_VOL; n], vec![1u8; n])
        };

        let eval_row = |i: usize| -> (f64, u8) {
            let (
                Some(px_i),
                Some(spot_i),
                Some(strike_i),
                Some(rf_i),
                Some(tau_i),
                Some(min_i),
                Some(max_i),
            ) = (
                valid_f64_at(&px, &px_m, i),
                valid_f64_at(&spot, &spot_m, i),
                valid_f64_at(&strike, &strike_m, i),
                valid_f64_at(&rf, &rf_m, i),
                valid_f64_at(&tau, &tau_m, i),
                valid_f64_at(&min_v, &min_m, i),
                valid_f64_at(&max_v, &max_m, i),
            )
            else {
                return (f64::NAN, 0);
            };
            let res = bs_implied_vol_scalar(px_i, spot_i, strike_i, rf_i, tau_i, min_i, max_i);
            if res.is_finite() {
                (res, 1)
            } else {
                (f64::NAN, 0)
            }
        };

        let (out_v, out_m): (Vec<f64>, Vec<u8>) = if n >= 4096 {
            (0..n).into_par_iter().map(eval_row).unzip()
        } else {
            (0..n).map(eval_row).unzip()
        };
        let any_null = out_m.contains(&0);
        Ok(EvalVal::ColF64(
            out_v,
            if any_null { Some(out_m) } else { None },
        ))
    }

    pub(super) fn eval_bond_ytm(&self, args: &[DslAst]) -> Result<EvalVal, DataError> {
        let [a0, a1, a2, opt @ ..] = args else {
            return Err(DataError::Contract {
                detail: format!(
                    "bond_ytm() expects 3 to 6 arguments \
                     (price, remain_years, redemption[, avg_coupon[, continuous[, redemption_inclusive]]]), got {}",
                    args.len()
                ),
            });
        };
        if opt.len() > 3 {
            return Err(DataError::Contract {
                detail: format!(
                    "bond_ytm() expects 3 to 6 arguments \
                     (price, remain_years, redemption[, avg_coupon[, continuous[, redemption_inclusive]]]), got {}",
                    args.len()
                ),
            });
        }
        let n = self.n();
        let (px, px_m) = self.eval(a0)?.as_f64_vec(n);
        let (rem, rem_m) = self.eval(a1)?.as_f64_vec(n);
        let (red, red_m) = self.eval(a2)?.as_f64_vec(n);
        let (coup, coup_m) = if let Some(a3) = opt.first() {
            self.eval(a3)?.as_f64_vec(n)
        } else {
            (vec![1.0; n], vec![1u8; n])
        };
        let (cont, cont_m) = if let Some(a4) = opt.get(1) {
            self.eval(a4)?.as_f64_vec(n)
        } else {
            (vec![0.0; n], vec![1u8; n])
        };
        let (incl, incl_m) = if let Some(a5) = opt.get(2) {
            self.eval(a5)?.as_f64_vec(n)
        } else {
            (vec![0.0; n], vec![1u8; n])
        };

        let eval_row = |i: usize| -> (f64, u8) {
            let (Some(px_i), Some(rem_i), Some(red_i), Some(coup_i), Some(cont_i), Some(incl_i)) = (
                valid_f64_at(&px, &px_m, i),
                valid_f64_at(&rem, &rem_m, i),
                valid_f64_at(&red, &red_m, i),
                valid_f64_at(&coup, &coup_m, i),
                valid_f64_at(&cont, &cont_m, i),
                valid_f64_at(&incl, &incl_m, i),
            ) else {
                return (f64::NAN, 0);
            };
            if !cont_i.is_finite() || !incl_i.is_finite() {
                return (f64::NAN, 0);
            }
            let res = bond_ytm_scalar_with_inclusive(
                px_i,
                rem_i,
                red_i,
                coup_i,
                cont_i != 0.0,
                incl_i != 0.0,
            );
            if res.is_finite() {
                (res, 1)
            } else {
                (f64::NAN, 0)
            }
        };

        let (out_v, out_m): (Vec<f64>, Vec<u8>) = if n >= 4096 {
            (0..n).into_par_iter().map(eval_row).unzip()
        } else {
            (0..n).map(eval_row).unzip()
        };
        let any_null = out_m.contains(&0);
        Ok(EvalVal::ColF64(
            out_v,
            if any_null { Some(out_m) } else { None },
        ))
    }

    pub(super) fn eval_cashflow_irr(&self, args: &[DslAst]) -> Result<EvalVal, DataError> {
        let [dp_arg, rest @ ..] = args else {
            return Err(DataError::Contract {
                detail: format!(
                    "cashflow_irr() expects odd arity >= 3 \
                     (dirty_price, cf_1, t_1, ..., cf_m, t_m), got {}",
                    args.len()
                ),
            });
        };
        if rest.len() < 2 || !rest.len().is_multiple_of(2) {
            return Err(DataError::Contract {
                detail: format!(
                    "cashflow_irr() expects odd arity >= 3 \
                     (dirty_price, cf_1, t_1, ..., cf_m, t_m), got {}",
                    args.len()
                ),
            });
        }
        let n = self.n();
        let m = rest.len() / 2;
        let (dp, dp_m) = self.eval(dp_arg)?.as_f64_vec(n);
        let mut cf_cols: Vec<(Vec<f64>, Vec<u8>)> = Vec::with_capacity(m);
        let mut t_cols: Vec<(Vec<f64>, Vec<u8>)> = Vec::with_capacity(m);
        for [cf_arg, t_arg] in rest.as_chunks::<2>().0 {
            cf_cols.push(self.eval(cf_arg)?.as_f64_vec(n));
            t_cols.push(self.eval(t_arg)?.as_f64_vec(n));
        }

        let eval_row = |i: usize| -> (f64, u8) {
            let Some(dp_i) = valid_f64_at(&dp, &dp_m, i) else {
                return (f64::NAN, 0);
            };
            let res = if m <= 64 {
                let mut row_cf = [f64::NAN; 64];
                let mut row_t = [f64::NAN; 64];
                for (((cf_slot, t_slot), (cf_v, cf_m)), (t_v, t_m)) in
                    row_cf.iter_mut().zip(&mut row_t).zip(&cf_cols).zip(&t_cols)
                {
                    if let Some(v) = valid_f64_at(cf_v, cf_m, i) {
                        *cf_slot = v;
                    }
                    if let Some(v) = valid_f64_at(t_v, t_m, i) {
                        *t_slot = v;
                    }
                }
                let cf_slice = row_cf.get(..m).unwrap_or(&[]);
                let t_slice = row_t.get(..m).unwrap_or(&[]);
                cashflow_irr_scalar(
                    dp_i,
                    cf_slice,
                    t_slice,
                    DEFAULT_CASHFLOW_IRR_LOW,
                    DEFAULT_CASHFLOW_IRR_HIGH,
                )
            } else {
                let mut row_cf = Vec::with_capacity(m);
                let mut row_t = Vec::with_capacity(m);
                for ((cf_v, cf_m), (t_v, t_m)) in cf_cols.iter().zip(&t_cols) {
                    row_cf.push(opt_f64_at(cf_v, cf_m, i));
                    row_t.push(opt_f64_at(t_v, t_m, i));
                }
                cashflow_irr_scalar(
                    dp_i,
                    &row_cf,
                    &row_t,
                    DEFAULT_CASHFLOW_IRR_LOW,
                    DEFAULT_CASHFLOW_IRR_HIGH,
                )
            };
            if res.is_finite() {
                (res, 1)
            } else {
                (f64::NAN, 0)
            }
        };

        let (out_v, out_m): (Vec<f64>, Vec<u8>) = if n >= 4096 {
            (0..n).into_par_iter().map(eval_row).unzip()
        } else {
            (0..n).map(eval_row).unzip()
        };
        let any_null = out_m.contains(&0);
        Ok(EvalVal::ColF64(
            out_v,
            if any_null { Some(out_m) } else { None },
        ))
    }

    pub(super) fn eval_tf_binomial_cb(&self, args: &[DslAst]) -> Result<EvalVal, DataError> {
        let [a0, a1, a2, a3, a4, a5, a6, a7, opt @ ..] = args else {
            return Err(DataError::Contract {
                detail: format!(
                    "tf_binomial_cb() expects 8 to 16 arguments \
                     (S, K_conv, face, redemp, T, rf, vol, cs[, n_steps, call_trigger_cv, \
                      call_start_time, call_price, put_start_time, put_price, coupon, \
                      final_coupon_included]), got {}",
                    args.len()
                ),
            });
        };
        if opt.len() > 8 {
            return Err(DataError::Contract {
                detail: format!(
                    "tf_binomial_cb() expects 8 to 16 arguments \
                     (S, K_conv, face, redemp, T, rf, vol, cs[, n_steps, call_trigger_cv, \
                      call_start_time, call_price, put_start_time, put_price, coupon, \
                      final_coupon_included]), got {}",
                    args.len()
                ),
            });
        }
        let n = self.n();
        let (s, s_m) = self.eval(a0)?.as_f64_vec(n);
        let (k_conv, k_m) = self.eval(a1)?.as_f64_vec(n);
        let (face, face_m) = self.eval(a2)?.as_f64_vec(n);
        let (redemp, red_m) = self.eval(a3)?.as_f64_vec(n);
        let (tau, tau_m) = self.eval(a4)?.as_f64_vec(n);
        let (rf, rf_m) = self.eval(a5)?.as_f64_vec(n);
        let (vol, vol_m) = self.eval(a6)?.as_f64_vec(n);
        let (cs, cs_m) = self.eval(a7)?.as_f64_vec(n);

        let opt_arg = |idx: usize, default: f64| -> Result<(Vec<f64>, Vec<u8>), DataError> {
            if let Some(arg) = opt.get(idx) {
                Ok(self.eval(arg)?.as_f64_vec(n))
            } else {
                Ok((vec![default; n], vec![1u8; n]))
            }
        };
        let (n_steps_v, n_steps_m) = opt_arg(0, 50.0)?;
        // Optional call/put clauses accept NaN/null as disabled clause
        let (call_trig_v, call_trig_m) = opt_arg(1, f64::NAN)?;
        let (call_start_v, call_start_m) = opt_arg(2, f64::NAN)?;
        let (call_px_v, call_px_m) = opt_arg(3, f64::NAN)?;
        let (put_start_v, put_start_m) = opt_arg(4, f64::NAN)?;
        let (put_px_v, put_px_m) = opt_arg(5, f64::NAN)?;
        let (coupon_v, coupon_m) = opt_arg(6, 0.0)?;
        let (fci_v, fci_m) = opt_arg(7, 0.0)?;

        let eval_row = |i: usize| -> (f64, u8) {
            let (
                Some(s_i),
                Some(k_i),
                Some(face_i),
                Some(redemp_i),
                Some(tau_i),
                Some(rf_i),
                Some(vol_i),
                Some(cs_i),
                Some(n_steps_i),
                Some(coupon_i),
                Some(fci_i),
            ) = (
                valid_f64_at(&s, &s_m, i),
                valid_f64_at(&k_conv, &k_m, i),
                valid_f64_at(&face, &face_m, i),
                valid_f64_at(&redemp, &red_m, i),
                valid_f64_at(&tau, &tau_m, i),
                valid_f64_at(&rf, &rf_m, i),
                valid_f64_at(&vol, &vol_m, i),
                valid_f64_at(&cs, &cs_m, i),
                valid_f64_at(&n_steps_v, &n_steps_m, i),
                valid_f64_at(&coupon_v, &coupon_m, i),
                valid_f64_at(&fci_v, &fci_m, i),
            )
            else {
                return (f64::NAN, 0);
            };
            if !n_steps_i.is_finite() || !(1.0..=2000.0).contains(&n_steps_i) || !fci_i.is_finite()
            {
                return (f64::NAN, 0);
            }
            let res = tf_binomial_cb_scalar(TfBinomialCbParams {
                spot: s_i,
                conv_price: k_i,
                face: face_i,
                redemp: redemp_i,
                tau: tau_i,
                rf: rf_i,
                vol: vol_i,
                credit_spread: cs_i,
                n_steps: n_steps_i.round() as usize,
                call_trigger_cv: opt_f64_at(&call_trig_v, &call_trig_m, i),
                call_start_time: opt_f64_at(&call_start_v, &call_start_m, i),
                call_price: opt_f64_at(&call_px_v, &call_px_m, i),
                put_start_time: opt_f64_at(&put_start_v, &put_start_m, i),
                put_price: opt_f64_at(&put_px_v, &put_px_m, i),
                coupon: coupon_i,
                final_coupon_included: fci_i != 0.0,
            });
            if res.is_finite() {
                (res, 1)
            } else {
                (f64::NAN, 0)
            }
        };

        let (out_v, out_m): (Vec<f64>, Vec<u8>) = if n >= 1024 {
            (0..n).into_par_iter().map(eval_row).unzip()
        } else {
            (0..n).map(eval_row).unzip()
        };
        let any_null = out_m.contains(&0);
        Ok(EvalVal::ColF64(
            out_v,
            if any_null { Some(out_m) } else { None },
        ))
    }

    pub(super) fn eval_bs_analytical(
        &self,
        op: &str,
        args: &[DslAst],
    ) -> Result<EvalVal, DataError> {
        let [a0, a1, a2, a3, a4, opt @ ..] = args else {
            return Err(DataError::Contract {
                detail: format!(
                    "{op}() expects 5 or 6 arguments (spot, strike, tau, vol, rf[, q]), got {}",
                    args.len()
                ),
            });
        };
        if opt.len() > 1 {
            return Err(DataError::Contract {
                detail: format!(
                    "{op}() expects 5 or 6 arguments (spot, strike, tau, vol, rf[, q]), got {}",
                    args.len()
                ),
            });
        }
        let n = self.n();
        let (spot, spot_m) = self.eval(a0)?.as_f64_vec(n);
        let (strike, strike_m) = self.eval(a1)?.as_f64_vec(n);
        let (tau, tau_m) = self.eval(a2)?.as_f64_vec(n);
        let (vol, vol_m) = self.eval(a3)?.as_f64_vec(n);
        let (rf, rf_m) = self.eval(a4)?.as_f64_vec(n);
        let (q, q_m) = if let Some(a5) = opt.first() {
            self.eval(a5)?.as_f64_vec(n)
        } else {
            (vec![0.0; n], vec![1u8; n])
        };

        let eval_row = |i: usize| -> (f64, u8) {
            let (Some(spot_i), Some(strike_i), Some(tau_i), Some(vol_i), Some(rf_i), Some(q_i)) = (
                valid_f64_at(&spot, &spot_m, i),
                valid_f64_at(&strike, &strike_m, i),
                valid_f64_at(&tau, &tau_m, i),
                valid_f64_at(&vol, &vol_m, i),
                valid_f64_at(&rf, &rf_m, i),
                valid_f64_at(&q, &q_m, i),
            ) else {
                return (f64::NAN, 0);
            };
            let res = match op {
                "bs_call" => bs_call_scalar(spot_i, strike_i, tau_i, vol_i, rf_i, q_i),
                "bs_put" => bs_put_scalar(spot_i, strike_i, tau_i, vol_i, rf_i, q_i),
                "bs_delta" => bs_delta_scalar(spot_i, strike_i, tau_i, vol_i, rf_i, q_i),
                "bs_gamma" => bs_gamma_scalar(spot_i, strike_i, tau_i, vol_i, rf_i, q_i),
                "bs_vega" => bs_vega_scalar(spot_i, strike_i, tau_i, vol_i, rf_i, q_i),
                "bs_theta" => bs_theta_scalar(spot_i, strike_i, tau_i, vol_i, rf_i, q_i),
                _ => f64::NAN,
            };
            if res.is_finite() {
                (res, 1)
            } else {
                (f64::NAN, 0)
            }
        };

        let (out_v, out_m): (Vec<f64>, Vec<u8>) = if n >= 4096 {
            (0..n).into_par_iter().map(eval_row).unzip()
        } else {
            (0..n).map(eval_row).unzip()
        };
        let any_null = out_m.contains(&0);
        Ok(EvalVal::ColF64(
            out_v,
            if any_null { Some(out_m) } else { None },
        ))
    }

    pub(super) fn eval_black76_iv(&self, args: &[DslAst]) -> Result<EvalVal, DataError> {
        let [a0, a1, a2, a3, a4, a5, opt @ ..] = args else {
            return Err(DataError::Contract {
                detail: format!(
                    "black76_iv() expects 6 to 8 arguments \
                     (option_price, forward, strike, tau, rf, is_call[, min_vol, max_vol]), got {}",
                    args.len()
                ),
            });
        };
        if opt.len() > 2 {
            return Err(DataError::Contract {
                detail: format!(
                    "black76_iv() expects 6 to 8 arguments \
                     (option_price, forward, strike, tau, rf, is_call[, min_vol, max_vol]), got {}",
                    args.len()
                ),
            });
        }
        let n = self.n();
        let (px, px_m) = self.eval(a0)?.as_f64_vec(n);
        let (fwd, fwd_m) = self.eval(a1)?.as_f64_vec(n);
        let (strike, strike_m) = self.eval(a2)?.as_f64_vec(n);
        let (tau, tau_m) = self.eval(a3)?.as_f64_vec(n);
        let (rf, rf_m) = self.eval(a4)?.as_f64_vec(n);
        let (is_call, ic_m) = self.eval(a5)?.as_f64_vec(n);
        let (min_v, min_m) = if let Some(a6) = opt.first() {
            self.eval(a6)?.as_f64_vec(n)
        } else {
            (vec![DEFAULT_BS_IV_MIN_VOL; n], vec![1u8; n])
        };
        let (max_v, max_m) = if let Some(a7) = opt.get(1) {
            self.eval(a7)?.as_f64_vec(n)
        } else {
            (vec![DEFAULT_BS_IV_MAX_VOL; n], vec![1u8; n])
        };

        let eval_row = |i: usize| -> (f64, u8) {
            let (
                Some(px_i),
                Some(fwd_i),
                Some(strike_i),
                Some(tau_i),
                Some(rf_i),
                Some(ic_i),
                Some(min_i),
                Some(max_i),
            ) = (
                valid_f64_at(&px, &px_m, i),
                valid_f64_at(&fwd, &fwd_m, i),
                valid_f64_at(&strike, &strike_m, i),
                valid_f64_at(&tau, &tau_m, i),
                valid_f64_at(&rf, &rf_m, i),
                valid_f64_at(&is_call, &ic_m, i),
                valid_f64_at(&min_v, &min_m, i),
                valid_f64_at(&max_v, &max_m, i),
            )
            else {
                return (f64::NAN, 0);
            };
            if !ic_i.is_finite() {
                return (f64::NAN, 0);
            }
            let res = black76_iv_scalar(Black76IvParams {
                option_price: px_i,
                forward: fwd_i,
                strike: strike_i,
                tau: tau_i,
                rf: rf_i,
                is_call: ic_i != 0.0,
                min_vol: min_i,
                max_vol: max_i,
            });
            if res.is_finite() {
                (res, 1)
            } else {
                (f64::NAN, 0)
            }
        };

        let (out_v, out_m): (Vec<f64>, Vec<u8>) = if n >= 4096 {
            (0..n).into_par_iter().map(eval_row).unzip()
        } else {
            (0..n).map(eval_row).unzip()
        };
        let any_null = out_m.contains(&0);
        Ok(EvalVal::ColF64(
            out_v,
            if any_null { Some(out_m) } else { None },
        ))
    }

    pub(super) fn eval_bachelier_iv(&self, args: &[DslAst]) -> Result<EvalVal, DataError> {
        let [a0, a1, a2, a3, a4, a5] = unpack_args("bachelier_iv", args)?;
        let n = self.n();
        let (px, px_m) = self.eval(a0)?.as_f64_vec(n);
        let (fwd, fwd_m) = self.eval(a1)?.as_f64_vec(n);
        let (strike, strike_m) = self.eval(a2)?.as_f64_vec(n);
        let (tau, tau_m) = self.eval(a3)?.as_f64_vec(n);
        let (rf, rf_m) = self.eval(a4)?.as_f64_vec(n);
        let (is_call, ic_m) = self.eval(a5)?.as_f64_vec(n);

        let eval_row = |i: usize| -> (f64, u8) {
            let (Some(px_i), Some(fwd_i), Some(strike_i), Some(tau_i), Some(rf_i), Some(ic_i)) = (
                valid_f64_at(&px, &px_m, i),
                valid_f64_at(&fwd, &fwd_m, i),
                valid_f64_at(&strike, &strike_m, i),
                valid_f64_at(&tau, &tau_m, i),
                valid_f64_at(&rf, &rf_m, i),
                valid_f64_at(&is_call, &ic_m, i),
            ) else {
                return (f64::NAN, 0);
            };
            if !ic_i.is_finite() {
                return (f64::NAN, 0);
            }
            let res = bachelier_iv_scalar(px_i, fwd_i, strike_i, tau_i, rf_i, ic_i != 0.0);
            if res.is_finite() {
                (res, 1)
            } else {
                (f64::NAN, 0)
            }
        };

        let (out_v, out_m): (Vec<f64>, Vec<u8>) = if n >= 4096 {
            (0..n).into_par_iter().map(eval_row).unzip()
        } else {
            (0..n).map(eval_row).unzip()
        };
        let any_null = out_m.contains(&0);
        Ok(EvalVal::ColF64(
            out_v,
            if any_null { Some(out_m) } else { None },
        ))
    }

    pub(super) fn eval_merton_dd(&self, args: &[DslAst]) -> Result<EvalVal, DataError> {
        let [a0, a1, a2, a3, opt @ ..] = args else {
            return Err(DataError::Contract {
                detail: format!(
                    "merton_dd() expects 4 or 5 arguments (equity, debt, equity_vol, rf[, horizon]), got {}",
                    args.len()
                ),
            });
        };
        if opt.len() > 1 {
            return Err(DataError::Contract {
                detail: format!(
                    "merton_dd() expects 4 or 5 arguments (equity, debt, equity_vol, rf[, horizon]), got {}",
                    args.len()
                ),
            });
        }
        let n = self.n();
        let (eq, eq_m) = self.eval(a0)?.as_f64_vec(n);
        let (debt, debt_m) = self.eval(a1)?.as_f64_vec(n);
        let (evol, evol_m) = self.eval(a2)?.as_f64_vec(n);
        let (rf, rf_m) = self.eval(a3)?.as_f64_vec(n);
        let (hor, hor_m) = if let Some(a4) = opt.first() {
            self.eval(a4)?.as_f64_vec(n)
        } else {
            (vec![1.0; n], vec![1u8; n])
        };

        let eval_row = |i: usize| -> (f64, u8) {
            let (Some(eq_i), Some(debt_i), Some(evol_i), Some(rf_i), Some(hor_i)) = (
                valid_f64_at(&eq, &eq_m, i),
                valid_f64_at(&debt, &debt_m, i),
                valid_f64_at(&evol, &evol_m, i),
                valid_f64_at(&rf, &rf_m, i),
                valid_f64_at(&hor, &hor_m, i),
            ) else {
                return (f64::NAN, 0);
            };
            let res = merton_dd_scalar(eq_i, debt_i, evol_i, rf_i, hor_i);
            if res.is_finite() {
                (res, 1)
            } else {
                (f64::NAN, 0)
            }
        };

        let (out_v, out_m): (Vec<f64>, Vec<u8>) = if n >= 4096 {
            (0..n).into_par_iter().map(eval_row).unzip()
        } else {
            (0..n).map(eval_row).unzip()
        };
        let any_null = out_m.contains(&0);
        Ok(EvalVal::ColF64(
            out_v,
            if any_null { Some(out_m) } else { None },
        ))
    }

    pub(super) fn eval_t_cdf(&self, args: &[DslAst]) -> Result<EvalVal, DataError> {
        let [a0, a1] = unpack_args("t_cdf", args)?;
        let n = self.n();
        let (x, x_m) = self.eval(a0)?.as_f64_vec(n);
        let (df, df_m) = self.eval(a1)?.as_f64_vec(n);

        let eval_row = |i: usize| -> (f64, u8) {
            let (Some(x_i), Some(df_i)) = (valid_f64_at(&x, &x_m, i), valid_f64_at(&df, &df_m, i))
            else {
                return (f64::NAN, 0);
            };
            let res = student_t_cdf_scalar(x_i, df_i);
            if res.is_finite() {
                (res, 1)
            } else {
                (f64::NAN, 0)
            }
        };

        let (out_v, out_m): (Vec<f64>, Vec<u8>) = if n >= 4096 {
            (0..n).into_par_iter().map(eval_row).unzip()
        } else {
            (0..n).map(eval_row).unzip()
        };
        let any_null = out_m.contains(&0);
        Ok(EvalVal::ColF64(
            out_v,
            if any_null { Some(out_m) } else { None },
        ))
    }

    pub(super) fn eval_norm_inv(&self, args: &[DslAst]) -> Result<EvalVal, DataError> {
        let [a0] = unpack_args("norm_inv", args)?;
        let n = self.n();
        let (p, p_m) = self.eval(a0)?.as_f64_vec(n);

        let eval_row = |i: usize| -> (f64, u8) {
            let Some(p_i) = valid_f64_at(&p, &p_m, i) else {
                return (f64::NAN, 0);
            };
            let res = norm_inv_scalar(p_i);
            if res.is_finite() {
                (res, 1)
            } else {
                (f64::NAN, 0)
            }
        };

        let (out_v, out_m): (Vec<f64>, Vec<u8>) = if n >= 4096 {
            (0..n).into_par_iter().map(eval_row).unzip()
        } else {
            (0..n).map(eval_row).unzip()
        };
        let any_null = out_m.contains(&0);
        Ok(EvalVal::ColF64(
            out_v,
            if any_null { Some(out_m) } else { None },
        ))
    }
}
