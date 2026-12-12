//! Elementwise, vector, event, and microstructure platform operator registrations.

use crate::ast::ValueType;

use super::spec::{
    BoundarySemantics, DomainSemantics, OperatorRegistry, RankSemantics, RankStability, TieRule,
    ValueDomain, b_partial, platform_semantics,
};

pub(super) fn register_elementwise(registry: &mut OperatorRegistry) {
    use ValueDomain::{Boolean, Numeric};
    use ValueType::Scalar;

    let sem = platform_semantics();
    let b_plain = sem.b_plain;
    let b_window = sem.b_window;
    let b_zero = sem.b_zero;
    let b_one = sem.b_one;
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

    // --- elementwise (appendix A §3.1) ---
    for (name, sym) in [
        ("add", "+"),
        ("sub", "-"),
        ("mul", "*"),
        ("div", "/"),
        ("pow", "^"),
        ("gt", ">"),
        ("ge", ">="),
        ("lt", "<"),
        ("le", "<="),
        ("eq", "=="),
        ("ne", "!="),
        ("and", "&"),
        ("or", "|"),
    ] {
        let out_domain = if matches!(name, "gt" | "ge" | "lt" | "le" | "eq" | "ne" | "and" | "or") {
            Boolean
        } else {
            Numeric
        };
        let boundary = match name {
            "gt" | "ge" | "lt" | "le" | "eq" => b_zero.clone(),
            "ne" | "and" | "or" => b_one.clone(),
            _ => b_plain.clone(),
        };
        add(
            name,
            &[sym],
            &[
                ("left", Scalar, false, false),
                ("right", Scalar, false, false),
            ],
            Scalar,
            out_domain,
            boundary,
            d_general.clone(),
            r_avg.clone(),
        );
    }
    for name in ["neg", "abs", "sign", "log", "log10", "exp", "sqrt"] {
        let aliases: &[&str] = match name {
            "abs" => &["ts_abs"],
            "log" => &["ts_log"],
            _ => &[],
        };
        add(
            name,
            aliases,
            &[("x", Scalar, false, false)],
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
    }
    add(
        "power",
        &["pow1"],
        &[("x", Scalar, false, false), ("e", Scalar, false, false)],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "min",
        &["ts_less"],
        &[("a", Scalar, false, false), ("b", Scalar, false, false)],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "max",
        &["ts_greater"],
        &[("a", Scalar, false, false), ("b", Scalar, false, false)],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "not",
        &["~"],
        &[("x", Scalar, false, false)],
        Scalar,
        Boolean,
        b_zero.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "returns",
        &[],
        &[("x", Scalar, false, false), ("k", Scalar, true, true)],
        Scalar,
        Numeric,
        b_window.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "quesval",
        &[],
        &[
            ("thr", Scalar, false, false),
            ("c", Scalar, false, false),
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
        "quesval2",
        &[],
        &[
            ("x", Scalar, false, false),
            ("y", Scalar, false, false),
            ("a", Scalar, false, false),
            ("b", Scalar, false, false),
        ],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
}

pub(super) fn register_vector_and_event(registry: &mut OperatorRegistry) {
    use ValueDomain::Numeric;
    use ValueType::{Scalar, Vector};

    let sem = platform_semantics();
    let b_plain = sem.b_plain;
    let b_window = sem.b_window;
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

    // --- vector / event (appendix A §3.4) ---
    for (name, op) in [
        ("vec_std", crate::ast::VecReduceOp::Std),
        ("vec_mean", crate::ast::VecReduceOp::Mean),
        ("vec_sum", crate::ast::VecReduceOp::Sum),
        ("vec_min", crate::ast::VecReduceOp::Min),
        ("vec_max", crate::ast::VecReduceOp::Max),
        ("vec_count", crate::ast::VecReduceOp::Count),
    ] {
        let _ = op;
        let boundary = if name == "vec_count" {
            b_zero.clone()
        } else {
            b_plain.clone()
        };
        add(
            name,
            &[],
            &[("x", Vector, false, false)],
            Scalar,
            Numeric,
            boundary,
            d_general.clone(),
            r_avg.clone(),
        );
    }
    add(
        "vec_index",
        &[],
        &[("x", Vector, false, false), ("k", Scalar, true, false)],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "event_agg",
        &[],
        &[
            ("value", Scalar, false, false),
            ("window", Scalar, true, false),
            ("agg", Scalar, true, false),
            ("group", Scalar, true, false),
        ],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    // CR-104 appends the new contract after all 70 existing platform rows.
    add(
        "ts_mad",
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
    // CR-105 preserves all 71 existing rows and their numerical contracts.
    add(
        "cs_rank_min_percentile",
        &[],
        &[("x", Scalar, false, false)],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        RankSemantics {
            tie_rule: TieRule::Competition,
            rank_stability: RankStability::Stable,
        },
    );
    add(
        "ts_ewm_mean",
        &[],
        &[("x", Scalar, false, false), ("alpha", Scalar, true, false)],
        Scalar,
        Numeric,
        b_window.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    // CR-107 appends paired coefficients after the unchanged old73 rows.
    for name in ["ts_ols_slope", "ts_ols_intercept"] {
        add(
            name,
            &[],
            &[
                ("y", Scalar, false, false),
                ("x", Scalar, false, false),
                ("w", Scalar, true, false),
            ],
            Scalar,
            Numeric,
            b_window2.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
    }
    // CR-108 preserves the old75 and adds complete current-row OLS outputs.
    for name in [
        "cs_ols_slope",
        "cs_ols_intercept",
        "cs_ols_fitted",
        "cs_ols_residual",
    ] {
        add(
            name,
            &[],
            &[("y", Scalar, false, false), ("x", Scalar, false, false)],
            Scalar,
            Numeric,
            b_window2.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
    }
    // CR-109 adds exact mass selection after the unchanged old79 rows.
    for name in ["ts_mass_sum", "ts_mass_selected"] {
        let mut arguments = Vec::new();
        if name == "ts_mass_sum" {
            arguments.push(("x", Scalar, false, false));
        }
        arguments.extend([
            ("score", Scalar, false, false),
            ("mass", Scalar, false, false),
            ("w", Scalar, true, false),
            ("numerator", Scalar, true, false),
            ("denominator", Scalar, true, false),
        ]);
        add(
            name,
            &[],
            &arguments,
            Scalar,
            Numeric,
            b_plain.clone(),
            d_general.clone(),
            r_avg.clone(),
        );
    }
    // CR-110 preserves the ordered old81 descriptors.
    add(
        "normal_cdf",
        &[],
        &[("x", Scalar, false, false)],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    // CR-112 appends fused arithmetic without changing the old82 rows.
    add(
        "fma",
        &[],
        &[
            ("a", Scalar, false, false),
            ("b", Scalar, false, false),
            ("c", Scalar, false, false),
        ],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    // CR-202 appends 15 executable rows after the unchanged historical
    // prefix (L1 5, L2 3, L4 7). Argument order is descriptor identity.
    // Single-X `ts_regbeta` is a definition-layer desugar of the existing
    // `ts_ols_slope`; `ts_regresi_var` is not part of the executable
    // surface (its denominator remains an open ruling).
}

pub(super) fn register_tail_and_microstructure(registry: &mut OperatorRegistry) {
    use ValueDomain::Numeric;
    use ValueType::Scalar;

    let sem = platform_semantics();
    let b_plain = sem.b_plain;
    let b_window = sem.b_window;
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

    // v0.9.0 (AF-072): Student-t CDF, normal inverse CDF, causal rolling ARMA
    // residuals, and EVT / drawdown tail-risk operators.
    add(
        "t_cdf",
        &[],
        &[("x", Scalar, false, false), ("df", Scalar, false, false)],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "norm_inv",
        &[],
        &[("p", Scalar, false, false)],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "ts_arma_resi",
        &[],
        &[
            ("x", Scalar, false, false),
            ("w", Scalar, true, false),
            ("p", Scalar, true, true),
            ("q", Scalar, true, true),
            ("min_samples", Scalar, true, true),
        ],
        Scalar,
        Numeric,
        b_partial(4),
        d_general.clone(),
        r_avg.clone(),
    );
    for name in ["ts_hill", "ts_gpd_gamma"] {
        add(
            name,
            &[],
            &[
                ("x", Scalar, false, false),
                ("w", Scalar, true, false),
                ("tail_frac", Scalar, true, false),
                ("min_samples", Scalar, true, true),
            ],
            Scalar,
            Numeric,
            b_partial(4),
            d_general.clone(),
            r_avg.clone(),
        );
    }
    add(
        "ts_es",
        &[],
        &[
            ("x", Scalar, false, false),
            ("w", Scalar, true, false),
            ("alpha", Scalar, true, false),
            ("min_samples", Scalar, true, true),
        ],
        Scalar,
        Numeric,
        b_window.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    for name in ["ts_mdd", "ts_mdd_dur"] {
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

    // v0.9.0 (AF-073A): daily-panel microstructure operators.
    add(
        "crowd_contrast",
        &[],
        &[
            ("expr", Scalar, false, false),
            ("bucket_expr", Scalar, false, false),
            ("n_buckets", Scalar, true, true),
        ],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "volume_clock_vpin",
        &[],
        &[
            ("price", Scalar, false, false),
            ("volume", Scalar, false, false),
            ("n_buckets", Scalar, true, true),
            ("window_buckets", Scalar, true, true),
            ("min_buckets", Scalar, true, true),
            ("bucket_size", Scalar, true, true),
        ],
        Scalar,
        Numeric,
        b_window.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
    add(
        "ekop_pin_mle",
        &[],
        &[
            ("buy_cnt", Scalar, false, false),
            ("sell_cnt", Scalar, false, false),
            ("window", Scalar, true, false),
            ("min_samples", Scalar, true, true),
            ("max_iter", Scalar, true, true),
            ("symmetric_eps", Scalar, true, true),
        ],
        Scalar,
        Numeric,
        b_partial(3),
        d_general.clone(),
        r_avg.clone(),
    );

    // v0.9.0 (AF-077A): strictly causal completed-period calendar resampling.
    add(
        "resample_calendar",
        &[],
        &[
            ("x", Scalar, false, false),
            ("freq", Scalar, true, false),
            ("agg", Scalar, true, false),
            ("lag_periods", Scalar, true, true),
        ],
        Scalar,
        Numeric,
        b_plain.clone(),
        d_general.clone(),
        r_avg.clone(),
    );
}
