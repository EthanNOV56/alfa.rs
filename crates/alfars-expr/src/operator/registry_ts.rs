//! Time-series, rolling regression, EWM, and conditional window operator registrations.

use crate::ast::ValueType;

use super::spec::{
    BoundarySemantics, DomainSemantics, OperatorRegistry, RankSemantics, ValueDomain, b_partial,
    platform_semantics,
};

pub(super) fn register_ts_core(registry: &mut OperatorRegistry) {
    use ValueDomain::Numeric;
    use ValueType::Scalar;

    let sem = platform_semantics();
    let b_plain = sem.b_plain;
    let b_window = sem.b_window;
    let b_count = sem.b_count;
    let b_window2 = sem.b_window2;
    let d_general = sem.d_general;
    let r_avg = sem.r_avg;
    let mut add = |name: &str,
                   aliases: &[&str],
                   args: &[(&str, ValueType, bool, bool)],
                   out: ValueType,
                   out_domain: ValueDomain,
                   boundary: BoundarySemantics,
                   domain: DomainSemantics,
                   rank: RankSemantics| {
        registry.add_platform_op(name, aliases, args, out, out_domain, boundary, domain, rank);
    };

    // --- timeseries (appendix A §3.2) ---
    for name in [
        "ts_mean",
        "ts_sum",
        "ts_count",
        "ts_std",
        "ts_max",
        "ts_min",
        "ts_rank",
        "ts_delta",
        "ts_delay",
        "ts_product",
        "ts_slope",
        "ts_rsquare",
        "ts_resi",
        "ts_decay_linear",
        "ts_wma",
    ] {
        let aliases: &[&str] = if name == "ts_delay" { &["delay"] } else { &[] };
        let boundary = if name == "ts_count" {
            b_count.clone()
        } else if matches!(name, "ts_delta" | "ts_delay") {
            b_plain.clone()
        } else if matches!(name, "ts_std" | "ts_slope" | "ts_rsquare" | "ts_resi") {
            b_window2.clone()
        } else {
            b_window.clone()
        };
        let supports_min_samples = matches!(
            name,
            "ts_mean"
                | "ts_sum"
                | "ts_std"
                | "ts_max"
                | "ts_min"
                | "ts_rank"
                | "ts_product"
                | "ts_slope"
                | "ts_rsquare"
                | "ts_resi"
                | "ts_decay_linear"
                | "ts_wma"
        );
        let args: &[(&str, ValueType, bool, bool)] = if supports_min_samples {
            &[
                ("x", Scalar, false, false),
                ("w", Scalar, true, false),
                ("min_samples", Scalar, true, true),
            ]
        } else {
            &[("x", Scalar, false, false), ("w", Scalar, true, false)]
        };
        add(
            name,
            aliases,
            args,
            Scalar,
            Numeric,
            boundary,
            d_general.clone(),
            r_avg.clone(),
        );
    }
    add(
        "ts_argmax",
        &["highday"],
        &[
            ("x", Scalar, false, false),
            ("w", Scalar, true, false),
            ("min_samples", Scalar, true, true),
        ],
        Scalar,
        Numeric,
        b_window.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "ts_argmin",
        &["lowday"],
        &[
            ("x", Scalar, false, false),
            ("w", Scalar, true, false),
            ("min_samples", Scalar, true, true),
        ],
        Scalar,
        Numeric,
        b_window.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "ts_correlation",
        &["ts_corr"],
        &[
            ("x", Scalar, false, false),
            ("y", Scalar, false, false),
            ("w", Scalar, true, false),
            ("min_samples", Scalar, true, true),
        ],
        Scalar,
        Numeric,
        b_window2.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "ts_cov",
        &["ts_covariance"],
        &[
            ("x", Scalar, false, false),
            ("y", Scalar, false, false),
            ("w", Scalar, true, false),
            ("min_samples", Scalar, true, true),
        ],
        Scalar,
        Numeric,
        b_window2.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "ts_quantile",
        &[],
        &[
            ("x", Scalar, false, false),
            ("w", Scalar, true, false),
            ("q", Scalar, true, false),
            ("min_samples", Scalar, true, true),
        ],
        Scalar,
        Numeric,
        b_window.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "sma",
        &["ts_sma"],
        &[
            ("x", Scalar, false, false),
            ("w", Scalar, true, false),
            ("m", Scalar, true, true),
            ("min_samples", Scalar, true, true),
        ],
        Scalar,
        Numeric,
        b_window.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "ts_ema_var",
        &[],
        &[("x", Scalar, false, false), ("alpha", Scalar, true, false)],
        Scalar,
        Numeric,
        b_window.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "cumsum",
        &[],
        &[("x", Scalar, false, false)],
        Scalar,
        Numeric,
        b_window.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
}

pub(super) fn register_ts_rolling_reg(registry: &mut OperatorRegistry) {
    use ValueDomain::Numeric;
    use ValueType::Scalar;

    let sem = platform_semantics();
    let d_general = sem.d_general;
    let r_avg = sem.r_avg;
    let mut add = |name: &str,
                   aliases: &[&str],
                   args: &[(&str, ValueType, bool, bool)],
                   out: ValueType,
                   out_domain: ValueDomain,
                   boundary: BoundarySemantics,
                   domain: DomainSemantics,
                   rank: RankSemantics| {
        registry.add_platform_op(name, aliases, args, out, out_domain, boundary, domain, rank);
    };

    // L1: exact rolling multivariate regression.
    add(
        "ts_regresi",
        &[],
        &[
            ("y", Scalar, false, false),
            ("x", Scalar, false, false),
            ("w", Scalar, true, false),
            ("min_samples", Scalar, true, true),
        ],
        Scalar,
        Numeric,
        b_partial(2),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "ts_regresi2",
        &[],
        &[
            ("y", Scalar, false, false),
            ("x1", Scalar, false, false),
            ("x2", Scalar, false, false),
            ("w", Scalar, true, false),
        ],
        Scalar,
        Numeric,
        b_partial(3),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "ts_regresi3",
        &[],
        &[
            ("y", Scalar, false, false),
            ("x1", Scalar, false, false),
            ("x2", Scalar, false, false),
            ("x3", Scalar, false, false),
            ("w", Scalar, true, false),
        ],
        Scalar,
        Numeric,
        b_partial(4),
        d_general.clone(),
        r_avg.clone(),
    );
    // CR-202 review M5: single-X `ts_regbeta(y,x,w)` is a definition-layer
    // desugar to the existing `ts_ols_slope`, not a new kernel row. Only
    // the multi-X coefficient forms are registered here.
    for (name, arguments) in [
        (
            "ts_regbeta2",
            &[
                ("y", Scalar, false, false),
                ("x1", Scalar, false, false),
                ("x2", Scalar, false, false),
                ("w", Scalar, true, false),
            ][..],
        ),
        (
            "ts_regbeta3",
            &[
                ("y", Scalar, false, false),
                ("x1", Scalar, false, false),
                ("x2", Scalar, false, false),
                ("x3", Scalar, false, false),
                ("w", Scalar, true, false),
            ][..],
        ),
    ] {
        add(
            name,
            &[],
            arguments,
            Scalar,
            Numeric,
            b_partial(arguments.len() - 1),
            d_general.clone(),
            r_avg.clone(),
        );
    }
}

pub(super) fn register_ts_ols_and_ema(registry: &mut OperatorRegistry) {
    use ValueDomain::{Boolean, Numeric};
    use ValueType::Scalar;

    let sem = platform_semantics();
    let b_plain = sem.b_plain;
    let b_window = sem.b_window;
    let b_zero = sem.b_zero;
    let b_one = sem.b_one;
    let b_window2 = sem.b_window2;
    let d_general = sem.d_general;
    let r_avg = sem.r_avg;
    let mut add = |name: &str,
                   aliases: &[&str],
                   args: &[(&str, ValueType, bool, bool)],
                   out: ValueType,
                   out_domain: ValueDomain,
                   boundary: BoundarySemantics,
                   domain: DomainSemantics,
                   rank: RankSemantics| {
        registry.add_platform_op(name, aliases, args, out, out_domain, boundary, domain, rank);
    };

    // v0.5.2 (AF-004 / AF-005): missingness predicates, standard normal
    // CDF/PDF, rolling OLS beta / higher moments / EMA / causal ffill, and
    // variadic cross-sectional OLS residual.
    add(
        "isnan",
        &["is_nan"],
        &[("x", Scalar, false, false)],
        Scalar,
        Boolean,
        b_one.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "isfinite",
        &["is_finite"],
        &[("x", Scalar, false, false)],
        Scalar,
        Boolean,
        b_zero.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "norm_cdf",
        &[],
        &[("x", Scalar, false, false)],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "norm_pdf",
        &[],
        &[("x", Scalar, false, false)],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "ts_regbeta",
        &[],
        &[
            ("y", Scalar, false, false),
            ("x", Scalar, false, false),
            ("w", Scalar, true, false),
            ("min_samples", Scalar, true, true),
        ],
        Scalar,
        Numeric,
        b_window2.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "ts_skew",
        &[],
        &[
            ("x", Scalar, false, false),
            ("w", Scalar, true, false),
            ("min_samples", Scalar, true, true),
        ],
        Scalar,
        Numeric,
        b_partial(3),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "ts_kurt",
        &[],
        &[
            ("x", Scalar, false, false),
            ("w", Scalar, true, false),
            ("min_samples", Scalar, true, true),
        ],
        Scalar,
        Numeric,
        b_partial(4),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "ema",
        &["ts_ema"],
        &[
            ("x", Scalar, false, false),
            ("span", Scalar, true, false),
            ("min_samples", Scalar, true, true),
        ],
        Scalar,
        Numeric,
        b_window.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "ffill",
        &["ts_ffill"],
        &[("x", Scalar, false, false), ("limit", Scalar, true, true)],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "cs_regresi",
        &[],
        &[("y", Scalar, false, false), ("x1", Scalar, false, false)],
        Scalar,
        Numeric,
        b_partial(3),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "cs_regresi_min",
        &[],
        &[
            ("y", Scalar, false, false),
            ("min_obs", Scalar, true, false),
            ("x1", Scalar, false, false),
        ],
        Scalar,
        Numeric,
        b_partial(3),
        d_general.clone(),
        r_avg.clone(),
    );
}

pub(super) fn register_ts_cond_and_multi_ols(registry: &mut OperatorRegistry) {
    use ValueDomain::{Boolean, Numeric};
    use ValueType::Scalar;

    let sem = platform_semantics();
    let b_plain = sem.b_plain;
    let b_window = sem.b_window;
    let b_count = sem.b_count;
    let b_zero = sem.b_zero;
    let b_window2 = sem.b_window2;
    let d_general = sem.d_general;
    let r_avg = sem.r_avg;
    let mut add = |name: &str,
                   aliases: &[&str],
                   args: &[(&str, ValueType, bool, bool)],
                   out: ValueType,
                   out_domain: ValueDomain,
                   boundary: BoundarySemantics,
                   domain: DomainSemantics,
                   rank: RankSemantics| {
        registry.add_platform_op(name, aliases, args, out, out_domain, boundary, domain, rank);
    };

    // v0.9.0 (AF-066): core TS, conditional rolling, cumulative/expanding,
    // calendar, elementwise, and NaN-safe / 3-valued comparison ops.
    for name in ["ts_var", "ts_zscore"] {
        add(
            name,
            &[],
            &[
                ("x", Scalar, false, false),
                ("w", Scalar, true, false),
                ("min_samples", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_window2.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
    }
    add(
        "ts_rankcorr",
        &[],
        &[
            ("y", Scalar, false, false),
            ("x", Scalar, false, false),
            ("w", Scalar, true, false),
            ("min_samples", Scalar, true, true),
        ],
        Scalar,
        Numeric,
        b_window2.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "ts_streak",
        &[],
        &[("cond", Scalar, false, false)],
        Scalar,
        Numeric,
        b_zero.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    for name in [
        "ts_cond_mean",
        "ts_cond_sum",
        "ts_cond_std",
        "ts_cond_count",
        "ts_cond_max",
        "ts_cond_min",
    ] {
        let boundary = match name {
            "ts_cond_count" => b_count.clone(),
            "ts_cond_std" => b_window2.clone(),
            _ => b_window.clone(),
        };
        add(
            name,
            &[],
            &[
                ("val", Scalar, false, false),
                ("cond", Scalar, false, false),
                ("w", Scalar, true, false),
                ("min_samples", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            boundary,
            d_general.clone(),
            r_avg.clone(),
        );
    }
    add(
        "ts_topk_mean",
        &[],
        &[
            ("x", Scalar, false, false),
            ("w", Scalar, true, false),
            ("k", Scalar, true, false),
            ("largest", Scalar, true, true),
            ("min_samples", Scalar, true, true),
        ],
        Scalar,
        Numeric,
        b_window.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    for (name, aliases) in [
        ("ts_cumprod", &["cumprod"][..]),
        ("ts_cummax", &["cummax"][..]),
        ("ts_cummin", &["cummin"][..]),
    ] {
        add(
            name,
            aliases,
            &[("x", Scalar, false, false)],
            Scalar,
            Numeric,
            b_window.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
    }
    add(
        "ts_expanding_mean",
        &[],
        &[
            ("x", Scalar, false, false),
            ("min_samples", Scalar, true, true),
        ],
        Scalar,
        Numeric,
        b_window.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "ts_expanding_std",
        &[],
        &[
            ("x", Scalar, false, false),
            ("min_samples", Scalar, true, true),
        ],
        Scalar,
        Numeric,
        b_window2.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "clip",
        &["clamp"],
        &[
            ("x", Scalar, false, false),
            ("lo", Scalar, false, false),
            ("hi", Scalar, false, false),
        ],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "signed_power",
        &[],
        &[("x", Scalar, false, false), ("p", Scalar, false, false)],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "cal_trading_days_between",
        &[],
        &[
            ("start_date", Scalar, false, false),
            ("end_date", Scalar, false, false),
        ],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "ne_safe",
        &[],
        &[
            ("left", Scalar, false, false),
            ("right", Scalar, false, false),
        ],
        Scalar,
        Boolean,
        b_zero.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    for name in ["eq3", "ne3", "gt3", "ge3", "lt3", "le3"] {
        add(
            name,
            &[],
            &[
                ("left", Scalar, false, false),
                ("right", Scalar, false, false),
            ],
            Scalar,
            Boolean,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
    }

    // v0.9.0 (AF-067): variable-alpha causal EMA & EWM moments / WLS.
    add(
        "ts_ema_dynamic",
        &[],
        &[
            ("x", Scalar, false, false),
            ("alpha", Scalar, false, false),
            ("clamp", Scalar, true, true),
            ("min_samples", Scalar, true, true),
        ],
        Scalar,
        Numeric,
        b_window.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    for name in ["ts_ewm_var", "ts_ewm_std"] {
        add(
            name,
            &[],
            &[
                ("x", Scalar, false, false),
                ("halflife", Scalar, true, false),
                ("min_samples", Scalar, true, true),
                ("bias", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_window2.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
    }
    add(
        "ts_ewm_cov",
        &[],
        &[
            ("y", Scalar, false, false),
            ("x", Scalar, false, false),
            ("halflife", Scalar, true, false),
            ("min_samples", Scalar, true, true),
            ("bias", Scalar, true, true),
        ],
        Scalar,
        Numeric,
        b_window2.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    for name in ["ts_ewm_beta", "ts_ewm_alpha", "ts_ewm_resid"] {
        add(
            name,
            &[],
            &[
                ("y", Scalar, false, false),
                ("x", Scalar, false, false),
                ("halflife", Scalar, true, false),
                ("min_samples", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_partial(3),
            d_general.clone(),
            r_avg.clone(),
        );
    }

    // v0.9.0 (AF-068): causal rolling multivariate OLS/WLS & rescaled polynomial OLS.
    // Normalized call layout places fixed parameters before variadic regressors x1..xk.
    add(
        "ts_multi_ols_beta",
        &[],
        &[
            ("y", Scalar, false, false),
            ("w", Scalar, true, false),
            ("coef_idx", Scalar, true, false),
            ("min_samples", Scalar, true, false),
            ("add_intercept", Scalar, true, false),
            ("x1", Scalar, false, false),
        ],
        Scalar,
        Numeric,
        b_partial(3),
        d_general.clone(),
        r_avg.clone(),
    );
    for name in ["ts_multi_ols_resid", "ts_multi_ols_rsquare"] {
        add(
            name,
            &[],
            &[
                ("y", Scalar, false, false),
                ("w", Scalar, true, false),
                ("min_samples", Scalar, true, false),
                ("add_intercept", Scalar, true, false),
                ("x1", Scalar, false, false),
            ],
            Scalar,
            Numeric,
            b_partial(3),
            d_general.clone(),
            r_avg.clone(),
        );
    }
    add(
        "ts_multi_wls_beta",
        &[],
        &[
            ("y", Scalar, false, false),
            ("weights", Scalar, false, false),
            ("w", Scalar, true, false),
            ("coef_idx", Scalar, true, false),
            ("min_samples", Scalar, true, false),
            ("add_intercept", Scalar, true, false),
            ("x1", Scalar, false, false),
        ],
        Scalar,
        Numeric,
        b_partial(3),
        d_general.clone(),
        r_avg.clone(),
    );
    for name in ["ts_multi_wls_resid", "ts_multi_wls_rsquare"] {
        add(
            name,
            &[],
            &[
                ("y", Scalar, false, false),
                ("weights", Scalar, false, false),
                ("w", Scalar, true, false),
                ("min_samples", Scalar, true, false),
                ("add_intercept", Scalar, true, false),
                ("x1", Scalar, false, false),
            ],
            Scalar,
            Numeric,
            b_partial(3),
            d_general.clone(),
            r_avg.clone(),
        );
    }
    add(
        "ts_poly_coef",
        &[],
        &[
            ("y", Scalar, false, false),
            ("w", Scalar, true, false),
            ("degree", Scalar, true, false),
            ("coef_idx", Scalar, true, false),
            ("min_samples", Scalar, true, true),
        ],
        Scalar,
        Numeric,
        b_partial(3),
        d_general.clone(),
        r_avg.clone(),
    );
    for name in ["ts_poly_resid", "ts_poly_rsquare", "ts_poly_ols"] {
        add(
            name,
            &[],
            &[
                ("y", Scalar, false, false),
                ("w", Scalar, true, false),
                ("degree", Scalar, true, false),
                ("min_samples", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_partial(3),
            d_general.clone(),
            r_avg.clone(),
        );
    }
}

pub(super) fn register_ts_v014(registry: &mut OperatorRegistry) {
    use ValueDomain::Numeric;
    use ValueType::Scalar;

    let sem = platform_semantics();
    registry.add_platform_op(
        "ts_decay_exp",
        &[],
        &[
            ("x", Scalar, false, false),
            ("w", Scalar, true, false),
            ("decay", Scalar, true, false),
            ("min_samples", Scalar, true, true),
        ],
        Scalar,
        Numeric,
        sem.b_window,
        sem.d_general,
        sem.r_avg,
    );
}
