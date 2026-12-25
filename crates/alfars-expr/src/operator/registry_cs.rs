//! Cross-sectional, grouped, neutralization, and CS regression operator registrations.

use crate::ast::ValueType;

use super::spec::{
    BoundarySemantics, DomainSemantics, OperatorRegistry, RankSemantics, RankStability, TieRule,
    ValueDomain, b_partial, platform_semantics,
};

pub(super) fn register_cs_core(registry: &mut OperatorRegistry) {
    use ValueDomain::Numeric;
    use ValueType::Scalar;

    let sem = platform_semantics();
    let b_plain = sem.b_plain;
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

    // --- cross-sectional (appendix A §3.3) ---
    add(
        "cs_rank",
        &["rank"],
        &[("x", Scalar, false, false)],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "cs_scale",
        &[],
        &[("x", Scalar, false, false)],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "cs_zscore",
        &["zscore"],
        &[("x", Scalar, false, false)],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "cs_winsor",
        &["winsor"],
        &[("x", Scalar, false, false), ("n", Scalar, true, true)],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "cs_cap_neu",
        &["cap_neu"],
        &[("x", Scalar, false, false), ("cap", Scalar, false, false)],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    for name in ["cs_mean", "cs_sum", "cs_max", "cs_min", "cs_median"] {
        add(
            name,
            &[],
            &[("x", Scalar, false, false)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
    }
    add(
        "cs_quantile",
        &[],
        &[("x", Scalar, false, false), ("q", Scalar, true, false)],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "cs_neighbor_agg",
        &[],
        &[("x", Scalar, false, false)],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
}

pub(super) fn register_cs_grouped_and_reg(registry: &mut OperatorRegistry) {
    use ValueDomain::Numeric;
    use ValueType::Scalar;

    let sem = platform_semantics();
    let b_plain = sem.b_plain;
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

    // L2: exact grouped cross-sectional statistics.
    for (name, aliases) in [
        ("group_zscore", &[][..]),
        ("group_pct", &["group_pct_rank"][..]),
        ("group_median", &[][..]),
    ] {
        add(
            name,
            aliases,
            &[("x", Scalar, false, false), ("key", Scalar, false, false)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
    }
    // L4: exact cross-sectional regression.
    add(
        "cs_regresi_w",
        &[],
        &[
            ("y", Scalar, false, false),
            ("x", Scalar, false, false),
            ("wgt", Scalar, false, false),
        ],
        Scalar,
        Numeric,
        b_partial(3),
        d_general.clone(),
        r_avg.clone(),
    );
    for (name, predictors, min_periods) in [
        ("cs_regresi2", 2usize, 4usize),
        ("cs_regresi3", 3, 5),
        ("cs_regresi4", 4, 6),
    ] {
        let mut arguments = vec![("y".to_string(), Scalar, false, false)];
        for index in 1..=predictors {
            arguments.push((format!("x{index}"), Scalar, false, false));
        }
        arguments.push(("group".to_string(), Scalar, false, true));
        let borrowed = arguments
            .iter()
            .map(|(name, dtype, parameter, optional)| {
                (name.as_str(), *dtype, *parameter, *optional)
            })
            .collect::<Vec<_>>();
        add(
            name,
            &[],
            &borrowed,
            Scalar,
            Numeric,
            b_partial(min_periods),
            d_general.clone(),
            r_avg.clone(),
        );
    }
    for name in ["cs_regbeta3_1", "cs_regbeta3_2", "cs_regbeta3_3"] {
        add(
            name,
            &[],
            &[
                ("y", Scalar, false, false),
                ("x1", Scalar, false, false),
                ("x2", Scalar, false, false),
                ("x3", Scalar, false, false),
                ("group", Scalar, false, true),
            ],
            Scalar,
            Numeric,
            b_partial(3),
            d_general.clone(),
            r_avg.clone(),
        );
    }
}

pub(super) fn register_cs_transforms_and_group(registry: &mut OperatorRegistry) {
    use ValueDomain::{Boolean, Numeric};
    use ValueType::Scalar;

    let sem = platform_semantics();
    let b_plain = sem.b_plain;
    let b_zero = sem.b_zero;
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

    // v0.5.5 (AF-016): causal cross-sectional transforms reusable in both
    // factor evaluation and strat feature/label expressions.
    add(
        "cs_rank_gauss",
        &[],
        &[("x", Scalar, false, false)],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "cs_winsorize_q",
        &[],
        &[
            ("x", Scalar, false, false),
            ("lo", Scalar, true, false),
            ("hi", Scalar, true, false),
        ],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "cs_winsorize_mad",
        &[],
        &[("x", Scalar, false, false), ("k", Scalar, true, true)],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "cs_winsorize_sigma",
        &[],
        &[("x", Scalar, false, false), ("k", Scalar, true, true)],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "cs_demean",
        &[],
        &[("x", Scalar, false, false)],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "cs_neutralize",
        &[],
        &[("y", Scalar, false, false), ("x1", Scalar, false, false)],
        Scalar,
        Numeric,
        b_partial(3),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "cs_orth",
        &[],
        &[
            ("y", Scalar, false, false),
            ("group_key", Scalar, false, false),
            ("x1", Scalar, false, true),
        ],
        Scalar,
        Numeric,
        b_partial(3),
        d_general.clone(),
        r_avg.clone(),
    );
    // v0.7.0 (AF-031): zero-glue raw data derivation primitives — NaN-safe
    // conditionals/coalesce, ts_median, cs_rank_pct, string metadata
    // predicates/str_slice, and piecewise-linear curve interpolation.
    add(
        "where",
        &["if_else"],
        &[
            ("cond", Scalar, false, false),
            ("a", Scalar, false, false),
            ("b", Scalar, false, false),
        ],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "fill_nan",
        &[],
        &[
            ("x", Scalar, false, false),
            ("fallback", Scalar, false, false),
        ],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "coalesce",
        &[],
        &[("a", Scalar, false, false), ("b", Scalar, false, false)],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "ts_median",
        &[],
        &[
            ("x", Scalar, false, false),
            ("w", Scalar, true, false),
            ("min_samples", Scalar, true, true),
        ],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "cs_rank_pct",
        &[],
        &[("x", Scalar, false, false)],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "eq_str",
        &[],
        &[("x", Scalar, false, false), ("lit", Scalar, true, false)],
        Scalar,
        Boolean,
        b_zero.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "in_str",
        &[],
        &[("x", Scalar, false, false), ("lit1", Scalar, true, false)],
        Scalar,
        Boolean,
        b_zero.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "startswith",
        &[],
        &[("x", Scalar, false, false), ("prefix", Scalar, true, false)],
        Scalar,
        Boolean,
        b_zero.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "endswith",
        &[],
        &[("x", Scalar, false, false), ("suffix", Scalar, true, false)],
        Scalar,
        Boolean,
        b_zero.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "contains_str",
        &[],
        &[("x", Scalar, false, false), ("sub", Scalar, true, false)],
        Scalar,
        Boolean,
        b_zero.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "str_slice",
        &[],
        &[
            ("x", Scalar, false, false),
            ("start", Scalar, true, false),
            ("len", Scalar, true, false),
        ],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "interp_curve",
        &[],
        &[
            ("x", Scalar, false, false),
            ("k1", Scalar, false, false),
            ("y1", Scalar, false, false),
        ],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    // v0.8.0 (AF-050 / AF-051): pure-Rust Black-Scholes implied volatility
    // and bond Yield-To-Maturity elementwise pricing solvers.
    add(
        "bs_implied_vol",
        &[],
        &[
            ("option_price", Scalar, false, false),
            ("spot", Scalar, false, false),
            ("strike", Scalar, false, false),
            ("rf", Scalar, false, false),
            ("tau", Scalar, false, false),
            ("min_vol", Scalar, false, true),
            ("max_vol", Scalar, false, true),
        ],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "bond_ytm",
        &[],
        &[
            ("price", Scalar, false, false),
            ("remain_years", Scalar, false, false),
            ("redemption", Scalar, false, false),
            ("avg_coupon", Scalar, false, true),
            ("continuous", Scalar, false, true),
            ("redemption_inclusive", Scalar, false, true),
        ],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );

    // v0.9.0 (AF-065): complete group_* aggregations, cs_std, and cs_wmean.
    for name in [
        "group_mean",
        "group_sum",
        "group_count",
        "group_rank",
        "group_rank_desc",
        "group_demean",
        "group_neutralize",
    ] {
        add(
            name,
            &[],
            &[("x", Scalar, false, false), ("key", Scalar, false, false)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
    }
    add(
        "group_std",
        &[],
        &[
            ("x", Scalar, false, false),
            ("key", Scalar, false, false),
            ("ddof", Scalar, true, true),
        ],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "cs_std",
        &[],
        &[("x", Scalar, false, false), ("ddof", Scalar, true, true)],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "cs_wmean",
        &[],
        &[("x", Scalar, false, false), ("w", Scalar, false, false)],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
}

pub(super) fn register_cs_multi_ols(registry: &mut OperatorRegistry) {
    use ValueDomain::Numeric;
    use ValueType::Scalar;

    let sem = platform_semantics();
    let b_plain = sem.b_plain;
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

    // v0.9.0 (AF-069): cross-sectional multi-OLS betas, inline industry+size
    // neutralize, equal-frequency bucket, peer leave-one-out, and corr-graph ops.
    add(
        "cs_regbetas",
        &[],
        &[
            ("y", Scalar, false, false),
            ("coef_idx", Scalar, true, false),
            ("min_obs", Scalar, true, false),
            ("add_intercept", Scalar, true, false),
            ("x1", Scalar, false, false),
        ],
        Scalar,
        Numeric,
        b_partial(3),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "cs_ind_cap_neu",
        &[],
        &[
            ("y", Scalar, false, false),
            ("cap", Scalar, false, false),
            ("ind", Scalar, false, false),
            ("log_cap", Scalar, true, true),
            ("min_obs", Scalar, true, true),
        ],
        Scalar,
        Numeric,
        b_partial(3),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "cs_qbucket",
        &[],
        &[("x", Scalar, false, false), ("k", Scalar, true, false)],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "cs_peer_wmean",
        &[],
        &[
            ("val", Scalar, false, false),
            ("grp", Scalar, false, false),
            ("w", Scalar, false, true),
            ("exclude_self", Scalar, true, true),
        ],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "cs_mean_abs_tscorr",
        &[],
        &[
            ("ret", Scalar, false, false),
            ("w", Scalar, true, false),
            ("min_samples", Scalar, true, true),
        ],
        Scalar,
        Numeric,
        b_window2.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    for name in ["cs_topk_corr_mean", "cs_topk_corr_csad"] {
        add(
            name,
            &[],
            &[
                ("ret", Scalar, false, false),
                ("w", Scalar, true, false),
                ("k", Scalar, true, false),
                ("min_samples", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_window2.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
    }

    // v0.9.0 (AF-070): variadic cashflow IRR solver.
    add(
        "cashflow_irr",
        &[],
        &[
            ("dirty_price", Scalar, false, false),
            ("cf_1", Scalar, false, false),
            ("t_1", Scalar, false, false),
        ],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );

    // v0.9.0 (AF-071): Tsiveriotis-Fernandes CB binomial pricer, analytical BS
    // prices/Greeks, Black-76 & Bachelier IV, and Merton structural credit DD.
    add(
        "tf_binomial_cb",
        &[],
        &[
            ("S", Scalar, false, false),
            ("K_conv", Scalar, false, false),
            ("face", Scalar, false, false),
            ("redemp", Scalar, false, false),
            ("T", Scalar, false, false),
            ("rf", Scalar, false, false),
            ("vol", Scalar, false, false),
            ("cs", Scalar, false, false),
            ("n_steps", Scalar, false, true),
            ("call_trigger_cv", Scalar, false, true),
            ("call_start_time", Scalar, false, true),
            ("call_price", Scalar, false, true),
            ("put_start_time", Scalar, false, true),
            ("put_price", Scalar, false, true),
            ("coupon", Scalar, false, true),
            ("final_coupon_included", Scalar, false, true),
        ],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    for name in [
        "bs_call", "bs_put", "bs_delta", "bs_gamma", "bs_vega", "bs_theta",
    ] {
        add(
            name,
            &[],
            &[
                ("S", Scalar, false, false),
                ("K", Scalar, false, false),
                ("T", Scalar, false, false),
                ("vol", Scalar, false, false),
                ("rf", Scalar, false, false),
                ("q", Scalar, false, true),
            ],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
    }
    add(
        "black76_iv",
        &[],
        &[
            ("option_price", Scalar, false, false),
            ("F", Scalar, false, false),
            ("K", Scalar, false, false),
            ("T", Scalar, false, false),
            ("rf", Scalar, false, false),
            ("is_call", Scalar, false, false),
            ("min_vol", Scalar, false, true),
            ("max_vol", Scalar, false, true),
        ],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "bachelier_iv",
        &[],
        &[
            ("option_price", Scalar, false, false),
            ("F", Scalar, false, false),
            ("K", Scalar, false, false),
            ("T", Scalar, false, false),
            ("rf", Scalar, false, false),
            ("is_call", Scalar, false, false),
        ],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "merton_dd",
        &[],
        &[
            ("equity", Scalar, false, false),
            ("debt", Scalar, false, false),
            ("equity_vol", Scalar, false, false),
            ("rf", Scalar, false, false),
            ("horizon", Scalar, false, true),
        ],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
}

pub(super) fn register_cs_v013(registry: &mut OperatorRegistry) {
    use ValueDomain::{Boolean, Numeric};
    use ValueType::Scalar;

    let sem = platform_semantics();
    let b_plain = sem.b_plain;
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

    // v0.13.0 (AF-145): deterministic cross-sectional count and descending
    // competition rank / band / top-k operators.
    add(
        "cs_count",
        &[],
        &[("x", Scalar, false, false)],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    let r_comp = RankSemantics {
        tie_rule: TieRule::Competition,
        rank_stability: RankStability::Stable,
    };
    add(
        "cs_rank_desc",
        &[],
        &[("x", Scalar, false, false)],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_comp.clone(),
    );
    add(
        "cs_rank_band",
        &[],
        &[
            ("x", Scalar, false, false),
            ("lo", Scalar, true, false),
            ("hi", Scalar, true, false),
        ],
        Scalar,
        Boolean,
        b_plain.clone(),
        d_general.clone(),
        r_comp.clone(),
    );
    add(
        "cs_top_k",
        &[],
        &[("x", Scalar, false, false), ("k", Scalar, true, false)],
        Scalar,
        Boolean,
        b_plain.clone(),
        d_general.clone(),
        r_comp,
    );
}
