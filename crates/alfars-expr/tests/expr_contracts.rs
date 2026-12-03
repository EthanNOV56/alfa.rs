use std::path::Path;

use alfars_expr::fast_rolling::{certified_near_one_log_dd, certified_small_exp_dd};
use alfars_expr::kernels::{cs_regresi_f64, ema, ffill, ts_kurt, ts_regbeta, ts_skew, unary_value};
use alfars_expr::{OperatorRegistry, parse_checked_program};

#[test]
fn dd_near_one_log_matches_all_golden_real_operands_bit_exact() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let path = root.join("tests/golden/expr_corpus/near_one_log_real.json");
    if !path.exists() {
        return;
    }
    let fixture: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let mut certified = 0usize;
    let mut dd_hits = 0usize;
    for case in fixture["cases"].as_array().unwrap() {
        let value = |key: &str| {
            f64::from_bits(u64::from_str_radix(case[key].as_str().unwrap(), 16).unwrap())
        };
        let input = value("input_bits");
        let expected = value("expected_bits");
        let actual = unary_value(input, "log").unwrap();
        if (0.5..=2.0).contains(&input) {
            assert_eq!(actual.to_bits(), expected.to_bits(), "input={input:?}");
            if let Some(fast) = certified_near_one_log_dd(input) {
                assert_eq!(
                    fast.to_bits(),
                    expected.to_bits(),
                    "dd fast input={input:?}"
                );
                dd_hits += 1;
            }
            certified += 1;
        } else {
            assert!(certified_near_one_log_dd(input).is_none());
            assert_eq!(actual.to_bits(), input.ln().to_bits());
        }
    }
    assert!(certified > 0);
    assert!(
        dd_hits * 100 >= certified * 99,
        "expected >=99% DD fast-path hit rate, got {dd_hits}/{certified}"
    );
}

#[test]
fn dd_small_exp_matches_all_34056_golden_real_operands_bit_exact() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let path = root.join("tests/golden/expr_corpus/small_exp_real.json");
    if !path.exists() {
        return;
    }
    let fixture: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let small = fixture["small"].as_array().unwrap();
    let mut dd_hits = 0usize;
    for cell in small {
        let bits = |key: &str| u64::from_str_radix(cell[key].as_str().unwrap(), 16).unwrap();
        let input = f64::from_bits(bits("input_bits"));
        let expected = bits("expected_bits");
        assert_eq!(
            unary_value(input, "exp").unwrap().to_bits(),
            expected,
            "input={input:?}"
        );
        if let Some(fast) = certified_small_exp_dd(input) {
            assert_eq!(fast.to_bits(), expected, "dd fast input={input:?}");
            dd_hits += 1;
        }
    }
    assert!(
        dd_hits * 100 >= small.len() * 99,
        "expected >=99% DD fast-path hit rate, got {dd_hits}/{}",
        small.len()
    );
}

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
