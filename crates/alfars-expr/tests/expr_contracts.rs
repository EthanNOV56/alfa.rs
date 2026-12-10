use alfars_expr::kernels::{cs_regresi_f64, ema, ffill, ts_kurt, ts_regbeta, ts_skew, unary_value};
use alfars_expr::{OperatorRegistry, parse_checked_program};

#[test]
fn af004_safe_log_exp_and_nan_predicates() {
    assert!(unary_value(0.0, "log").unwrap().is_nan());
    assert!(unary_value(-1.0, "log").unwrap().is_nan());
    assert!(unary_value(0.0, "log10").unwrap().is_nan());
    assert!(unary_value(1000.0, "exp").unwrap().is_nan());
    assert_eq!(unary_value(f64::NAN, "isnan").unwrap(), 1.0);
    assert_eq!(unary_value(1.0, "isnan").unwrap(), 0.0);
    assert_eq!(unary_value(1.0, "isfinite").unwrap(), 1.0);
    assert_eq!(unary_value(f64::NAN, "isfinite").unwrap(), 0.0);
    assert_eq!(unary_value(f64::INFINITY, "isfinite").unwrap(), 0.0);

    let reg = OperatorRegistry::platform();
    for expr in [
        "if(isnan(cb_close), nan, 1)",
        "if(isfinite(cb_close), 1, NaN)",
        "ts_regbeta(cb_ret, stock_ret, 5)",
        "ts_regbeta(cb_ret, stock_ret, 5, 4)",
        "norm_cdf(cb_ret)",
        "norm_pdf(cb_ret)",
        "ts_skew(cb_ret, 5)",
        "ts_skew(cb_ret, 5, 4)",
        "ts_kurt(cb_ret, 5)",
        "ema(cb_close, 5)",
        "ema(cb_close, 5, 3)",
        "ffill(cb_close)",
        "ffill(cb_close, 3)",
        "cs_regresi(conv_prem, [conv_val, power(conv_val, 2)])",
        "cs_regresi(conv_prem, [conv_val, power(conv_val, 2)], 10)",
        "ts_mean(cb_close, 5, 4)",
        "ts_std(cb_close, 5, 4)",
        "ts_corr(cb_ret, stock_ret, 5, 4)",
        "ts_quantile(cb_close, 5, 0.5, 4)",
        "sma(cb_close, 5, 2, 3)",
    ] {
        parse_checked_program(expr, &reg).unwrap_or_else(|e| panic!("failed {expr}: {e:?}"));
    }
}

#[test]
fn af005_kernel_numeric_sanity() {
    // ts_regbeta exact slope y = 2 * x + 1 with NaN gap
    let x = [1.0, 2.0, f64::NAN, 4.0, 5.0];
    let y = [3.0, 5.0, 99.0, 9.0, 11.0];
    let b = ts_regbeta(&y, &x, 5, 3);
    assert!(b[0].is_nan() && b[1].is_nan() && b[2].is_nan());
    assert!((b[3] - 2.0).abs() < 1e-12);
    assert!((b[4] - 2.0).abs() < 1e-12);

    // ffill with and without limit
    let s = [f64::NAN, 10.0, f64::NAN, f64::NAN, 20.0, f64::NAN];
    let u = ffill(&s, None);
    assert!(u[0].is_nan());
    assert_eq!(u[1..6], [10.0, 10.0, 10.0, 20.0, 20.0]);
    let lim = ffill(&s, Some(1));
    assert!(lim[0].is_nan());
    assert_eq!(lim[1], 10.0);
    assert_eq!(lim[2], 10.0);
    assert!(lim[3].is_nan());
    assert_eq!(lim[4], 20.0);
    assert_eq!(lim[5], 20.0);

    // ema min_samples
    let e = ema(&[1.0, f64::NAN, 2.0, 3.0], 3, 2);
    assert!(e[0].is_nan() && e[1].is_nan());
    assert!((e[2] - 1.5).abs() < 1e-12);
    assert!((e[3] - 2.25).abs() < 1e-12);

    // ts_skew / ts_kurt finite & zero for symmetric normal-like
    let sk = ts_skew(&[1.0, 2.0, 3.0, 4.0, 10.0], 5, 3);
    assert!(sk[0].is_nan() && sk[1].is_nan());
    assert!(sk[2].abs() < 1e-12);
    assert!(sk[4] > 1.0);

    let ku = ts_kurt(&[1.0, 2.0, 3.0, 4.0, 10.0], 5, 4);
    assert!(ku[0].is_nan() && ku[1].is_nan() && ku[2].is_nan());
    assert!(ku[3].is_finite() && ku[4].is_finite());

    // cs_regresi with NaN row
    let y_cs = [1.0, 2.0, 5.0, 10.0, 17.0, f64::NAN];
    let x1 = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let x2 = [0.0, 1.0, 4.0, 9.0, 16.0, 25.0];
    let res = cs_regresi_f64(&y_cs, &[&x1, &x2], None);
    for r in &res[..5] {
        assert!(r.abs() < 1e-11, "exact quadratic fit residual={r}");
    }
    assert!(res[5].is_nan());
}
