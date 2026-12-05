//! Unit tests for `alfars-finmath` covering all 5 solver families and NaN/no-Inf boundary contracts.

use std::f64::consts::PI;

use crate::option::{bachelier_price_and_vega, black76_price_and_vega};
use crate::*;

#[test]
fn bs_iv_roundtrip_itm_atm_otm() {
    for &(spot, strike, rf, tau, true_vol) in &[
        (100.0, 100.0, 0.025, 3.0, 0.25),
        (100.0, 110.0, 0.025, 3.0, 0.35),
        (120.0, 100.0, 0.03, 0.5, 0.18),
        (80.0, 110.0, 0.02, 5.0, 0.65),
        (100.0, 100.0, 0.0, 0.05, 0.04),
        (100.0, 100.0, 0.02, 2.0, 1.85),
    ] {
        let (px, _) = bs_call_price_and_vega(spot, strike, rf, tau, true_vol);
        let solved = bs_implied_vol_scalar(
            px,
            spot,
            strike,
            rf,
            tau,
            DEFAULT_BS_IV_MIN_VOL,
            DEFAULT_BS_IV_MAX_VOL,
        );
        assert!(
            (solved - true_vol).abs() < 1e-8,
            "spot={spot} strike={strike} tau={tau} true={true_vol} solved={solved}"
        );
    }
}

#[test]
fn bs_iv_rejects_invalid_and_arbitrage_bounds() {
    assert!(bs_implied_vol_scalar(10.0, 0.0, 100.0, 0.02, 1.0, 0.05, 2.0).is_nan());
    assert!(bs_implied_vol_scalar(10.0, 100.0, 100.0, 0.02, 0.0, 0.05, 2.0).is_nan());
    // Below intrinsic
    assert!(bs_implied_vol_scalar(15.0, 120.0, 100.0, 0.0, 1.0, 0.05, 2.0).is_nan());
    // Above spot
    assert!(bs_implied_vol_scalar(100.0, 100.0, 100.0, 0.02, 1.0, 0.05, 2.0).is_nan());
    // Strictly outside explicit [0.10, 0.50]
    let (px_hi, _) = bs_call_price_and_vega(100.0, 100.0, 0.02, 1.0, 0.80);
    assert!(bs_implied_vol_scalar(px_hi, 100.0, 100.0, 0.02, 1.0, 0.10, 0.50).is_nan());
}

#[test]
fn bs_option_iv_roundtrip_and_put_call_parity_with_dividend_yield() {
    for &(spot, strike, rf, q, tau, true_vol) in &[
        (100.0, 100.0, 0.03, 0.02, 1.0, 0.25),
        (100.0, 115.0, 0.025, 0.015, 0.5, 0.35),
        (120.0, 100.0, 0.04, 0.03, 2.0, 0.20),
        (85.0, 100.0, 0.02, 0.045, 3.0, 0.55),
        (2.85, 3.00, 0.02, 0.018, 0.25, 0.22),
        (4000.0, 3800.0, 0.025, 0.02, 0.75, 0.19),
        (100.0, 100.0, 0.01, 0.0, 0.05, 0.04),
        (100.0, 100.0, 0.02, 0.01, 1.5, 1.85),
    ] {
        let call_px = bs_call_scalar(spot, strike, tau, true_vol, rf, q);
        let put_px = bs_put_scalar(spot, strike, tau, true_vol, rf, q);
        let parity_diff =
            (call_px - put_px) - (spot * (-q * tau).exp() - strike * (-rf * tau).exp());
        assert!(parity_diff.abs() < 1e-11, "parity_diff={parity_diff}");

        let iv_call = bs_implied_vol_option_scalar(BsOptionIvParams {
            option_price: call_px,
            spot,
            strike,
            rf,
            q,
            tau,
            is_call: true,
            min_vol: DEFAULT_BS_IV_MIN_VOL,
            max_vol: DEFAULT_BS_IV_MAX_VOL,
        });
        let iv_put = bs_implied_vol_option_scalar(BsOptionIvParams {
            option_price: put_px,
            spot,
            strike,
            rf,
            q,
            tau,
            is_call: false,
            min_vol: DEFAULT_BS_IV_MIN_VOL,
            max_vol: DEFAULT_BS_IV_MAX_VOL,
        });
        assert!(
            (iv_call - true_vol).abs() < 1e-9,
            "call spot={spot} K={strike} q={q} true={true_vol} iv={iv_call}"
        );
        assert!(
            (iv_put - true_vol).abs() < 1e-9,
            "put spot={spot} K={strike} q={q} true={true_vol} iv={iv_put}"
        );
        assert!(
            (iv_call - iv_put).abs() < 1e-9,
            "put-call IV mismatch: iv_call={iv_call} iv_put={iv_put}"
        );
    }

    // Backward compatibility with q=0 bs_implied_vol_scalar
    let c_q0 = bs_call_scalar(105.0, 100.0, 1.2, 0.31, 0.025, 0.0);
    let iv_old = bs_implied_vol_scalar(
        c_q0,
        105.0,
        100.0,
        0.025,
        1.2,
        DEFAULT_BS_IV_MIN_VOL,
        DEFAULT_BS_IV_MAX_VOL,
    );
    let iv_new = bs_implied_vol_option_scalar(BsOptionIvParams {
        option_price: c_q0,
        spot: 105.0,
        strike: 100.0,
        rf: 0.025,
        q: 0.0,
        tau: 1.2,
        is_call: true,
        min_vol: DEFAULT_BS_IV_MIN_VOL,
        max_vol: DEFAULT_BS_IV_MAX_VOL,
    });
    assert!((iv_old - iv_new).abs() < 1e-10);
}

#[test]
fn bs_option_iv_enforces_call_and_put_arbitrage_bounds() {
    let (spot, strike, rf, q, tau) = (100.0_f64, 100.0_f64, 0.05_f64, 0.08_f64, 1.0_f64);
    let pv_spot = spot * (-q * tau).exp();
    let pv_strike = strike * (-rf * tau).exp();

    let call = |option_price, s, q_in, min_vol, max_vol| {
        bs_implied_vol_option_scalar(BsOptionIvParams {
            option_price,
            spot: s,
            strike,
            rf,
            q: q_in,
            tau,
            is_call: true,
            min_vol,
            max_vol,
        })
    };
    let put = |option_price, s, min_vol, max_vol| {
        bs_implied_vol_option_scalar(BsOptionIvParams {
            option_price,
            spot: s,
            strike,
            rf,
            q,
            tau,
            is_call: false,
            min_vol,
            max_vol,
        })
    };

    // Call upper bound is spot * e^{-q*tau} (< spot when q > 0)
    assert!(call(pv_spot, spot, q, 1e-4, 5.0).is_nan());
    assert!(call(pv_spot + 0.5, spot, q, 1e-4, 5.0).is_nan());
    // Call lower bound for ITM call with dividend yield
    let call_intrinsic = (120.0 * (-q * tau).exp() - pv_strike).max(0.0);
    assert!(call(call_intrinsic, 120.0, q, 1e-4, 5.0).is_nan());
    assert!(call(call_intrinsic - 0.1, 120.0, q, 1e-4, 5.0).is_nan());

    // Put upper bound is strike * e^{-rf*tau} (< strike when rf > 0)
    assert!(put(pv_strike, spot, 1e-4, 5.0).is_nan());
    assert!(put(pv_strike + 0.5, spot, 1e-4, 5.0).is_nan());
    // Put lower bound is (strike * e^{-rf*tau} - spot * e^{-q*tau}).max(0.0)
    let put_intrinsic = (pv_strike - pv_spot).max(0.0);
    assert!(put_intrinsic > 0.0);
    assert!(put(put_intrinsic, spot, 1e-4, 5.0).is_nan());
    assert!(put(put_intrinsic - 0.1, spot, 1e-4, 5.0).is_nan());

    // Invalid domain / non-finite / out-of-bracket
    assert!(put(5.0, 0.0, 1e-4, 5.0).is_nan());
    assert!(call(5.0, spot, f64::NAN, 1e-4, 5.0).is_nan());
    let p_hi = bs_put_scalar(spot, strike, tau, 0.80, rf, q);
    assert!(put(p_hi, spot, 0.10, 0.50).is_nan());
}

#[test]
fn bs_option_delta_signs_parity_and_finite_difference() {
    for &(spot, strike, tau, vol, rf, q) in &[
        (100.0, 100.0, 1.0, 0.25, 0.03, 0.02),
        (120.0, 100.0, 0.5, 0.20, 0.025, 0.0),
        (80.0, 100.0, 2.0, 0.40, 0.04, 0.035),
        (250.0, 100.0, 0.25, 0.15, 0.02, 0.01),
        (40.0, 100.0, 0.25, 0.15, 0.02, 0.01),
    ] {
        let dc = bs_option_delta_scalar(spot, strike, tau, vol, rf, q, true);
        let dp = bs_option_delta_scalar(spot, strike, tau, vol, rf, q, false);
        let dc_legacy = bs_delta_scalar(spot, strike, tau, vol, rf, q);

        assert!((dc - dc_legacy).abs() < 1e-15);
        assert!(dc > 0.0 && dc < 1.0, "call delta out of (0,1): dc={dc}");
        assert!(dp > -1.0 && dp < 0.0, "put delta out of (-1,0): dp={dp}");

        let expected_parity = (-q * tau).exp();
        assert!(
            ((dc - dp) - expected_parity).abs() < 1e-12,
            "delta parity failed: dc={dc} dp={dp} exp(-qT)={expected_parity}"
        );

        // Central finite-difference check against bs_call_scalar / bs_put_scalar
        let h = spot * 1e-5;
        let fd_c = (bs_call_scalar(spot + h, strike, tau, vol, rf, q)
            - bs_call_scalar(spot - h, strike, tau, vol, rf, q))
            / (2.0 * h);
        let fd_p = (bs_put_scalar(spot + h, strike, tau, vol, rf, q)
            - bs_put_scalar(spot - h, strike, tau, vol, rf, q))
            / (2.0 * h);
        assert!((dc - fd_c).abs() < 1e-6, "dc={dc} fd_c={fd_c}");
        assert!((dp - fd_p).abs() < 1e-6, "dp={dp} fd_p={fd_p}");
    }

    // Invalid inputs -> NaN
    assert!(bs_option_delta_scalar(100.0, 100.0, 0.0, 0.2, 0.02, 0.01, false).is_nan());
    assert!(bs_option_delta_scalar(100.0, 100.0, 1.0, 0.0, 0.02, 0.01, true).is_nan());
    assert!(bs_option_delta_scalar(-1.0, 100.0, 1.0, 0.2, 0.02, 0.01, false).is_nan());
    assert!(bs_option_delta_scalar(100.0, 100.0, 1.0, 0.2, 0.02, f64::NAN, true).is_nan());
}

#[test]
fn bond_ytm_zero_coupon_and_par_bond() {
    // Zero-coupon continuous
    let y_cont = bond_ytm_scalar_with_inclusive(95.0, 3.0, 110.0, 0.0, true, false);
    let expected_cont = (110.0_f64 / 95.0).ln() / 3.0;
    assert!((y_cont - expected_cont).abs() < 1e-12);

    // Zero-coupon discrete annual (default)
    let y_ann = bond_ytm_scalar_with_inclusive(95.0, 3.0, 110.0, 0.0, false, false);
    let expected_ann = (110.0_f64 / 95.0).powf(1.0 / 3.0) - 1.0;
    assert!((y_ann - expected_ann).abs() < 1e-12);

    // Exact par bond identity under standard annual compounding
    let par_y = bond_ytm_scalar_with_inclusive(100.0, 3.0, 100.0, 5.0, false, false);
    assert!((par_y - 0.05).abs() < 1e-10, "par_y={par_y}");

    // Fractional-year dirty price identity (T=2.5, y=5%)
    let dirty_px = 100.0 * 1.05_f64.powf(0.5);
    let frac_y = bond_ytm_scalar_with_inclusive(dirty_px, 2.5, 100.0, 5.0, false, false);
    assert!((frac_y - 0.05).abs() < 1e-10, "frac_y={frac_y}");

    // Extreme maturity (> 256 coupons) triggers closed-form geometric series
    let long_par_y = bond_ytm_scalar_with_inclusive(100.0, 300.0, 100.0, 4.0, false, false);
    assert!((long_par_y - 0.04).abs() < 1e-9, "long_par_y={long_par_y}");

    // Distressed CB (negative price vs high redemption) & high premium CB (negative YTM)
    let neg_y = bond_ytm_scalar_with_inclusive(140.0, 3.0, 110.0, 1.0, false, false);
    assert!(neg_y.is_finite() && neg_y < 0.0, "neg_y={neg_y}");

    // Invalid inputs -> NaN
    assert!(bond_ytm_scalar_with_inclusive(0.0, 3.0, 110.0, 1.0, false, false).is_nan());
    assert!(bond_ytm_scalar_with_inclusive(100.0, 0.0, 110.0, 1.0, false, false).is_nan());
    assert!(bond_ytm_scalar_with_inclusive(100.0, 3.0, 110.0, -1.0, false, false).is_nan());
}

#[test]
fn bond_ytm_inclusive_and_cashflow_irr_match_af070_oracles() {
    // AF-070 Case 1: 2y coupon-inclusive put price 103.0, cpn=1.35, P=96.0 -> 0.042872
    let y_incl = bond_ytm_scalar_with_inclusive(96.0, 2.0, 103.0, 1.35, false, true);
    let irr_incl = cashflow_irr_scalar(
        96.0,
        &[1.35, 103.0, f64::NAN],
        &[1.0, 2.0, f64::NAN],
        DEFAULT_CASHFLOW_IRR_LOW,
        DEFAULT_CASHFLOW_IRR_HIGH,
    );
    assert!(
        (y_incl - irr_incl).abs() < 1e-11,
        "y_incl={y_incl} irr_incl={irr_incl}"
    );
    assert!((y_incl - 0.042872).abs() < 1e-5, "y_incl={y_incl}");

    // AF-070 Case 2: 6y stepped CB [0.3, 0.5, 1.0, 1.5, 2.0, 110.0] at P=98 -> 0.027955
    let irr_step6 = cashflow_irr_scalar(
        98.0,
        &[0.3, 0.5, 1.0, 1.5, 2.0, 110.0],
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        DEFAULT_CASHFLOW_IRR_LOW,
        DEFAULT_CASHFLOW_IRR_HIGH,
    );
    assert!((irr_step6 - 0.027955).abs() < 1e-5, "irr_step6={irr_step6}");

    // Invalid / non-monotonic / half-finite / unbracketed -> NaN
    assert!(cashflow_irr_scalar(0.0, &[105.0], &[1.0], -0.95, 5.0).is_nan());
    assert!(cashflow_irr_scalar(100.0, &[2.0, 102.0], &[2.0, 1.0], -0.95, 5.0).is_nan());
    assert!(cashflow_irr_scalar(100.0, &[100.0, 5.0], &[1.0, f64::NAN], -0.95, 5.0).is_nan());
    assert!(cashflow_irr_scalar(500.0, &[10.0], &[1.0], -0.95, 5.0).is_nan());
}

#[test]
fn tf_binomial_bs_greeks_black76_bachelier_and_merton_match_af071_oracles() {
    let tf_px = tf_binomial_cb_scalar(TfBinomialCbParams {
        spot: 12.0,
        conv_price: 10.0,
        face: 100.0,
        redemp: 110.0,
        tau: 3.0,
        rf: 0.025,
        vol: 0.35,
        credit_spread: 0.02,
        n_steps: 50,
        call_trigger_cv: 130.0,
        call_start_time: 0.0,
        call_price: 103.0,
        put_start_time: 1.0,
        put_price: 103.0,
        coupon: 0.015,
        final_coupon_included: true,
    });
    assert!((tf_px - 125.998000).abs() < 1e-4, "tf_px={tf_px}");

    let bs_c = bs_call_scalar(12.0, 10.0, 3.0, 0.35, 0.025, 0.0);
    let bs_p = bs_put_scalar(12.0, 10.0, 3.0, 0.35, 0.025, 0.0);
    let delta = bs_delta_scalar(12.0, 10.0, 3.0, 0.35, 0.025, 0.0);
    let gamma = bs_gamma_scalar(12.0, 10.0, 3.0, 0.35, 0.025, 0.0);
    let vega = bs_vega_scalar(12.0, 10.0, 3.0, 0.35, 0.025, 0.0);
    let theta = bs_theta_scalar(12.0, 10.0, 3.0, 0.35, 0.025, 0.0);
    assert!((bs_c - 4.111977).abs() < 1e-5, "bs_c={bs_c}");
    assert!((delta - 0.766564).abs() < 1e-5, "delta={delta}");
    // Put-call parity
    assert!(((bs_c - bs_p) - (12.0 - 10.0 * (-0.025 * 3.0_f64).exp())).abs() < 1e-12);
    assert!(gamma > 0.0 && vega > 0.0 && theta < 0.0);
    assert!((bs_call_scalar(12.0, 10.0, 0.0, 0.35, 0.025, 0.0) - 2.0).abs() < 1e-12);
    assert!(bs_delta_scalar(12.0, 10.0, 0.0, 0.35, 0.025, 0.0).is_nan());

    let b76_iv = black76_iv_scalar(Black76IvParams {
        option_price: 2.5,
        forward: 12.0,
        strike: 10.0,
        tau: 1.0,
        rf: 0.025,
        is_call: true,
        min_vol: 1e-4,
        max_vol: 5.0,
    });
    assert!(b76_iv.is_finite() && b76_iv > 0.0, "b76_iv={b76_iv}");
    let (reprice_b76, _) = black76_price_and_vega(12.0, 10.0, 1.0, 0.025, true, b76_iv);
    assert!((reprice_b76 - 2.5).abs() < 1e-9);

    // Bachelier including negative forward/strike
    let bach_iv = bachelier_iv_scalar(2.5, 12.0, 10.0, 1.0, 0.025, true);
    let (reprice_bach, _) = bachelier_price_and_vega(12.0, 10.0, 1.0, 0.025, true, bach_iv);
    assert!((reprice_bach - 2.5).abs() < 1e-9);
    let bach_neg = bachelier_iv_scalar(1.5, -2.0, -3.0, 1.0, 0.01, true);
    assert!(bach_neg.is_finite() && bach_neg > 0.0);

    // Merton DD
    let dd = merton_dd_scalar(100.0, 60.0, 0.35, 0.025, 1.0);
    assert!(dd.is_finite() && dd > 3.0 && dd < 6.0, "dd={dd}");
    assert!(merton_dd_scalar(0.0, 60.0, 0.35, 0.025, 1.0).is_nan());
}

#[test]
fn norm_inv_and_student_t_cdf_match_scipy_precision() {
    for &p in &[
        1e-12,
        1e-9,
        1e-6,
        0.01,
        0.05,
        0.25,
        0.5,
        0.75,
        0.95,
        0.99,
        1.0 - 1e-6,
        1.0 - 1e-9,
        1.0 - 1e-12,
    ] {
        let z = norm_inv_scalar(p);
        let tail_err = if p <= 0.5 {
            (norm_cdf(z) - p).abs()
        } else {
            ((1.0 - p) - norm_cdf(-z)).abs()
        };
        assert!(tail_err < 1e-14, "p={p} z={z} tail_err={tail_err}");
        // Exact symmetry Phi^{-1}(1 - q) == -Phi^{-1}(q) using exact IEEE-754 complement q = 1 - p
        let q = 1.0 - p;
        if (1.0 - q - p).abs() == 0.0 {
            let z_sym = norm_inv_scalar(q);
            assert!(
                (z + z_sym).abs() < 1e-13,
                "asymmetry at p={p}: z={z} z_sym={z_sym}"
            );
        }
    }
    assert!(norm_inv_scalar(0.0).is_nan());
    assert!(norm_inv_scalar(1.0).is_nan());
    assert!(norm_inv_scalar(f64::NAN).is_nan());

    // Student-t exact checks: df=1 (Cauchy): 0.5 + atan(x)/pi
    for &x in &[-3.0, -1.0, 0.0, 1.0, 3.0] {
        let got = student_t_cdf_scalar(x, 1.0);
        let expected = 0.5 + x.atan() / PI;
        assert!(
            (got - expected).abs() < 1e-12,
            "x={x} got={got} expected={expected}"
        );
    }
    // df=2 exact closed form: 0.5 + x / (2 * sqrt(2 + x^2))
    for &x in &[-2.5, -0.5, 0.0, 1.5, 4.0] {
        let got = student_t_cdf_scalar(x, 2.0);
        let expected = 0.5 + x / (2.0 * (2.0 + x * x).sqrt());
        assert!(
            (got - expected).abs() < 1e-12,
            "x={x} got={got} expected={expected}"
        );
    }
    assert!((student_t_cdf_scalar(0.0, 5.0) - 0.5).abs() < 1e-14);
    assert!(student_t_cdf_scalar(1.0, 0.0).is_nan());
    assert!(student_t_cdf_scalar(f64::NAN, 5.0).is_nan());
}

#[test]
fn non_finite_inputs_never_produce_infinity_or_panic() {
    for &bad in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(norm_inv_scalar(bad).is_nan());
        assert!(student_t_cdf_scalar(bad, 5.0).is_nan());
        assert!(student_t_cdf_scalar(1.0, bad).is_nan());
        assert!(bs_call_scalar(bad, 100.0, 1.0, 0.2, 0.02, 0.0).is_nan());
        assert!(bs_put_scalar(100.0, bad, 1.0, 0.2, 0.02, 0.0).is_nan());
        assert!(bs_delta_scalar(100.0, 100.0, bad, 0.2, 0.02, 0.0).is_nan());
        assert!(bs_gamma_scalar(100.0, 100.0, 1.0, bad, 0.02, 0.0).is_nan());
        assert!(bs_vega_scalar(100.0, 100.0, 1.0, 0.2, bad, 0.0).is_nan());
        assert!(bs_theta_scalar(100.0, 100.0, 1.0, 0.2, 0.02, bad).is_nan());
        assert!(bs_implied_vol_scalar(bad, 100.0, 100.0, 0.02, 1.0, 1e-4, 5.0).is_nan());
        assert!(bachelier_iv_scalar(bad, 10.0, 10.0, 1.0, 0.02, true).is_nan());
        assert!(bond_ytm_scalar_with_inclusive(bad, 3.0, 100.0, 2.0, false, false).is_nan());
        assert!(cashflow_irr_scalar(bad, &[105.0], &[1.0], -0.95, 5.0).is_nan());
        assert!(merton_dd_scalar(bad, 60.0, 0.3, 0.02, 1.0).is_nan());
        assert!(
            tf_binomial_cb_scalar(TfBinomialCbParams {
                spot: bad,
                conv_price: 10.0,
                face: 100.0,
                redemp: 110.0,
                tau: 3.0,
                rf: 0.025,
                vol: 0.35,
                credit_spread: 0.02,
                n_steps: 20,
                call_trigger_cv: 130.0,
                call_start_time: 0.0,
                call_price: 103.0,
                put_start_time: 1.0,
                put_price: 103.0,
                coupon: 0.015,
                final_coupon_included: true,
            })
            .is_nan()
        );
    }
}
