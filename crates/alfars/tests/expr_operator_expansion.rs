//! operator-expansion verification.
//!
//! Registry resolution/arity and the surface-desugar boundaries are exercised
//! through the public expression API. The exact numeric kernels live in
//! private `expr` modules, so their production sources are path-included here
//! and their own labelled fixtures execute in this integration-test crate. This
//! is deliberate: the repository's `cargo test --lib` target is
//! pre-existing-broken by an unrelated E0061, so the kernel fixtures cannot be
//! reached through the lib test harness. Same-author tests are regression
//! anchors only; the expected values below are exact-binary64 outputs of a
//! same-author Python `Fraction` reproduction script (see the plan
//! §9) and are internal regression anchors, not independent evidence. CR-202
//! review B3/M5 removes `ts_regresi_var` and moves single-X `ts_regbeta` to a
//! definition-layer desugar, so 15 executable rows are registered.

use alfars::expr::{
    ConstructionDomain, FactorError, OperatorCapability, OperatorId, OperatorRegistry, TieRule,
    ValueDomain, ValueType, WindowFill, parse_checked_expression,
};
use alfars::time::Frequency;

#[allow(dead_code)]
mod error {
    pub(crate) use alfars::expr::FactorError;
}

#[allow(dead_code)]
#[path = "."]
mod numerics {
    #[path = "../../alfars-expr/src/numerics/exact.rs"]
    pub(crate) mod exact;
    #[path = "../../alfars-expr/src/numerics/regression.rs"]
    pub(crate) mod regression;
}

#[allow(dead_code)]
#[path = "."]
mod kernels {
    #[path = "../../alfars-expr/src/kernels/group.rs"]
    pub(crate) mod group;
    #[path = "../../alfars-expr/src/kernels/regression_cs.rs"]
    pub(crate) mod regression_cs;
}

fn operator_name(id: &OperatorId) -> String {
    let debug = format!("{id:?}");
    debug
        .strip_prefix("OperatorId(\"")
        .and_then(|name| name.strip_suffix("\")"))
        .expect("OperatorId debug shape")
        .to_string()
}

fn version_text(contract: &alfars::expr::OperatorContract) -> String {
    format!("{:?}", contract.version)
}

#[test]
fn cr202_registry_appends_the_fifteen_rows_after_fma() {
    let registry = OperatorRegistry::platform();
    let listed = registry
        .list()
        .iter()
        .map(operator_name)
        .collect::<Vec<_>>();
    assert!(
        listed.len() >= 98,
        "83 historical + 15 CR-202 rows + later additions"
    );
    assert_eq!(listed[82], "fma", "historical prefix ends at fma");
    let expected = [
        "ts_regresi",
        "ts_regresi2",
        "ts_regresi3",
        "ts_regbeta2",
        "ts_regbeta3",
        "group_zscore",
        "group_pct",
        "group_median",
        "cs_regresi_w",
        "cs_regresi2",
        "cs_regresi3",
        "cs_regresi4",
        "cs_regbeta3_1",
        "cs_regbeta3_2",
        "cs_regbeta3_3",
    ];
    assert_eq!(&listed[83..98], &expected);
    // bcast / resample / lag_g remain definition-layer spellings with no row
    // (`ts_regbeta` was later registered as a canonical operator in AF-004).
    for absent in ["bcast", "resample", "lag_g"] {
        assert!(
            registry.resolve(absent).is_none(),
            "{absent} must not be a canonical row"
        );
    }
    assert_eq!(
        operator_name(&registry.resolve("group_pct_rank").unwrap().id),
        "group_pct"
    );
}

#[test]
fn cr202_registry_rows_carry_the_contract_metadata() {
    let registry = OperatorRegistry::platform();
    const Y: (&str, bool, bool) = ("y", false, false);
    const X: (&str, bool, bool) = ("x", false, false);
    const W: (&str, bool, bool) = ("w", true, false);
    const GROUP: (&str, bool, bool) = ("group", false, true);
    struct Row {
        name: &'static str,
        args: &'static [(&'static str, bool, bool)],
        min_periods: Option<usize>,
        aliases: &'static [&'static str],
    }
    let rows = [
        Row {
            name: "ts_regresi",
            args: &[Y, X, W, ("min_samples", true, true)],
            min_periods: Some(2),
            aliases: &[],
        },
        Row {
            name: "ts_regresi2",
            args: &[Y, ("x1", false, false), ("x2", false, false), W],
            min_periods: Some(3),
            aliases: &[],
        },
        Row {
            name: "ts_regresi3",
            args: &[
                Y,
                ("x1", false, false),
                ("x2", false, false),
                ("x3", false, false),
                W,
            ],
            min_periods: Some(4),
            aliases: &[],
        },
        Row {
            name: "ts_regbeta2",
            args: &[Y, ("x1", false, false), ("x2", false, false), W],
            min_periods: Some(3),
            aliases: &[],
        },
        Row {
            name: "ts_regbeta3",
            args: &[
                Y,
                ("x1", false, false),
                ("x2", false, false),
                ("x3", false, false),
                W,
            ],
            min_periods: Some(4),
            aliases: &[],
        },
        Row {
            name: "group_zscore",
            args: &[X, ("key", false, false)],
            min_periods: None,
            aliases: &[],
        },
        Row {
            name: "group_pct",
            args: &[X, ("key", false, false)],
            min_periods: None,
            aliases: &["group_pct_rank"],
        },
        Row {
            name: "group_median",
            args: &[X, ("key", false, false)],
            min_periods: None,
            aliases: &[],
        },
        Row {
            name: "cs_regresi_w",
            args: &[Y, X, ("wgt", false, false)],
            min_periods: Some(3),
            aliases: &[],
        },
        Row {
            name: "cs_regresi2",
            args: &[Y, ("x1", false, false), ("x2", false, false), GROUP],
            min_periods: Some(4),
            aliases: &[],
        },
        Row {
            name: "cs_regresi3",
            args: &[
                Y,
                ("x1", false, false),
                ("x2", false, false),
                ("x3", false, false),
                GROUP,
            ],
            min_periods: Some(5),
            aliases: &[],
        },
        Row {
            name: "cs_regresi4",
            args: &[
                Y,
                ("x1", false, false),
                ("x2", false, false),
                ("x3", false, false),
                ("x4", false, false),
                GROUP,
            ],
            min_periods: Some(6),
            aliases: &[],
        },
        Row {
            name: "cs_regbeta3_1",
            args: &[
                Y,
                ("x1", false, false),
                ("x2", false, false),
                ("x3", false, false),
                GROUP,
            ],
            min_periods: Some(3),
            aliases: &[],
        },
        Row {
            name: "cs_regbeta3_2",
            args: &[
                Y,
                ("x1", false, false),
                ("x2", false, false),
                ("x3", false, false),
                GROUP,
            ],
            min_periods: Some(3),
            aliases: &[],
        },
        Row {
            name: "cs_regbeta3_3",
            args: &[
                Y,
                ("x1", false, false),
                ("x2", false, false),
                ("x3", false, false),
                GROUP,
            ],
            min_periods: Some(3),
            aliases: &[],
        },
    ];
    assert_eq!(rows.len(), 15);
    for row in rows {
        let contract = registry
            .resolve(row.name)
            .unwrap_or_else(|| panic!("{} missing", row.name));
        assert_eq!(version_text(contract), "OperatorVersion(1)", "{}", row.name);
        assert!(contract.dependencies.is_empty(), "{}", row.name);
        assert_eq!(
            contract
                .aliases
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            row.aliases,
            "{}",
            row.name
        );
        assert_eq!(
            contract.output_schema.dtype,
            ValueType::Scalar,
            "{}",
            row.name
        );
        assert_eq!(
            contract.output_schema.value_domain,
            ValueDomain::Numeric,
            "{}",
            row.name
        );
        assert_eq!(contract.input_schema.len(), row.args.len(), "{}", row.name);
        for (spec, (name, is_parameter, optional)) in contract.input_schema.iter().zip(row.args) {
            assert_eq!(spec.name, *name, "{}", row.name);
            assert_eq!(spec.dtype, ValueType::Scalar, "{}", row.name);
            assert_eq!(spec.is_parameter, *is_parameter, "{}", row.name);
            assert_eq!(spec.optional, *optional, "{}", row.name);
        }
        match row.min_periods {
            Some(min_periods) => assert_eq!(
                contract.boundary.window_fill,
                WindowFill::Partial { min_periods },
                "{}",
                row.name
            ),
            None => assert_eq!(
                contract.boundary.window_fill,
                WindowFill::NaN,
                "{}",
                row.name
            ),
        }
        assert_eq!(contract.boundary.empty_input, alfars::expr::EmptyInput::NaN);
        assert_eq!(contract.boundary.all_missing, alfars::expr::AllMissing::NaN);
        assert_eq!(
            contract.domain.zero_division,
            alfars::expr::ZeroDivision::NaN
        );
        assert_eq!(
            contract.domain.negative_value,
            alfars::expr::NegativeValue::Allow
        );
        assert_eq!(contract.rank_semantics.tie_rule, TieRule::Average);
        assert_eq!(
            contract.rank_semantics.rank_stability,
            alfars::expr::RankStability::Stable
        );
        let descriptor = registry.descriptor(row.name).unwrap();
        assert_eq!(descriptor.construction_schema_version(), 1, "{}", row.name);
        assert_eq!(
            descriptor.capability(),
            &OperatorCapability::Executable,
            "{}",
            row.name
        );
        // `w` is the only parameter and must use the positive-window domain.
        for argument in descriptor.arguments() {
            if argument.name() == "w" {
                assert_eq!(
                    argument.domain(),
                    ConstructionDomain::PositiveWindowLiteral,
                    "{}",
                    row.name
                );
            }
        }
    }
}

#[test]
fn cr202_parser_arity_types_and_fail_closed_parameters() {
    let registry = OperatorRegistry::platform();
    for source in [
        "ts_regresi(1d:y,1d:x,5)",
        "ts_regresi2(1d:y,1d:x1,1d:x2,5)",
        "ts_regresi3(1d:y,1d:x1,1d:x2,1d:x3,5)",
        "ts_regbeta2(1d:y,1d:x1,1d:x2,5)",
        "ts_regbeta3(1d:y,1d:x1,1d:x2,1d:x3,5)",
        "group_zscore(1d:x,1d:key)",
        "group_pct(1d:x,1d:key)",
        "group_median(1d:x,1d:key)",
        "cs_regresi_w(1d:y,1d:x,1d:wgt)",
        "cs_regresi2(1d:y,1d:x1,1d:x2)",
        "cs_regresi2(1d:y,1d:x1,1d:x2,1d:g)",
        "cs_regresi3(1d:y,1d:x1,1d:x2,1d:x3)",
        "cs_regresi4(1d:y,1d:x1,1d:x2,1d:x3,1d:x4,1d:g)",
        "cs_regbeta3_1(1d:y,1d:x1,1d:x2,1d:x3)",
        "cs_regbeta3_2(1d:y,1d:x1,1d:x2,1d:x3,1d:g)",
        "cs_regbeta3_3(1d:y,1d:x1,1d:x2,1d:x3)",
    ] {
        parse_checked_expression(source, &registry)
            .unwrap_or_else(|error| panic!("{source} must check: {error:?}"));
    }

    for source in [
        // Arity below/above the declared schema (`ts_regresi` accepts optional `min_samples`).
        "ts_regresi(1d:y,1d:x)",
        "ts_regresi(1d:y,1d:x,5,3,1)",
        "group_zscore(1d:x)",
        "group_median(1d:x,1d:key,1d:extra)",
        "cs_regresi2(1d:y,1d:x1)",
        "cs_regresi4(1d:y,1d:x1,1d:x2,1d:x3,1d:x4,1d:g,1d:extra)",
        "cs_regbeta3_1(1d:y,1d:x1,1d:x2)",
        // `w` must be a literal in the positive-window domain.
        "ts_regresi(1d:y,1d:x,1d:k)",
        "ts_regresi2(1d:y,1d:x1,1d:x2,0)",
        "ts_regbeta3(1d:y,1d:x1,1d:x2,1d:x3,2.5)",
        // Wrong value type: a Vector argument cannot fill a Scalar slot.
        "ts_regresi(1d:y,vec(book),5)",
    ] {
        assert!(
            matches!(
                parse_checked_expression(source, &registry),
                Err(FactorError::ContractViolation { .. })
            ),
            "{source} must fail closed with ContractViolation"
        );
    }
    // The declared alias parses to the canonical row (registry alias
    // resolution happens before checked construction).
    let aliased = parse_checked_expression("group_pct_rank(1d:x,1d:key)", &registry)
        .expect("group_pct_rank alias resolves through group_pct");
    assert!(
        aliased.canonical().starts_with("group_pct("),
        "alias canonicalized to {}",
        aliased.canonical()
    );
    // `ts_regbeta` (registered in AF-004) and `ts_ols_slope` both check cleanly.
    assert!(parse_checked_expression("ts_regbeta(1d:y,1d:x,5)", &registry).is_ok());
    assert!(parse_checked_expression("ts_ols_slope(1d:y,1d:x,5)", &registry).is_ok());
}

#[test]
fn cr202_surface_desugars_and_align_boundary() {
    let registry = OperatorRegistry::platform();

    // bcast is not an operator: its canonical form is the declared align node.
    assert!(matches!(
        parse_checked_expression("bcast(1q:net_profit_ttm)", &registry),
        Err(FactorError::UnknownOperator { name }) if name == "bcast"
    ));
    assert!(
        registry.resolve("bcast").is_none(),
        "bcast must not be registered as a row"
    );
    let bcast = parse_checked_expression(
        "align(1q:net_profit_ttm, asof_prev_quarter_v1, 1d)",
        &registry,
    )
    .expect("bcast canonical form checks");
    assert_eq!(bcast.root_frequency(), Frequency::D1);

    // resample(last): D1 -> Q1 DownLast is still a temporal guardrail at this
    // HEAD (permits no other Q1 transition). The proposed v1 substitute
    // is a data-layer `total_shares_q` field, which is outside this CR and is
    // not invented here: only the pre-existing ability to reference a pure-Q1
    // column is asserted.
    assert!(matches!(
        parse_checked_expression("align(1d:total_shares, down_last, 1q)", &registry),
        Err(FactorError::FrequencyGuardrail {
            from: Frequency::D1,
            to: Frequency::Q1,
        })
    ));
    assert!(matches!(
        parse_checked_expression("resample(last,1d:total_shares,1q)", &registry),
        Err(FactorError::Parse { .. } | FactorError::UnknownOperator { .. })
    ));
    assert_eq!(
        parse_checked_expression("1q:total_shares_q", &registry)
            .expect("materialised quarter-end field checks")
            .root_frequency(),
        Frequency::Q1
    );

    // `ts_regbeta` (AF-004) and `ts_ols_slope` both check cleanly.
    assert!(parse_checked_expression("ts_regbeta(1d:y,1d:close,5)", &registry).is_ok());
    assert!(
        parse_checked_expression("ts_ols_slope(1d:y,1d:close,5)", &registry).is_ok(),
        "ts_ols_slope checks"
    );

    // lag_g is not an operator; its defined v1 desugar is ts_delay.
    assert!(matches!(
        parse_checked_expression("lag_g(1d:close,3)", &registry),
        Err(FactorError::UnknownOperator { name }) if name == "lag_g"
    ));
    assert!(
        registry.resolve("lag_g").is_none(),
        "lag_g must not be registered as a row"
    );
    let lag = parse_checked_expression("ts_delay(1d:close,3)", &registry)
        .expect("lag_g desugar target checks");
    assert_eq!(lag.root_frequency(), Frequency::D1);
    assert_eq!(lag.root_type(), ValueType::Scalar);
}
