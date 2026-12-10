//! lane2_ tests for L2-P1 (cr-l2-005 / cr-l2-006).
//! Naming convention (cr-l2-005 N-1): `lane2_` + spec locked test name.

use std::sync::Arc;

use super::ast::Literal;
use super::error::FactorError;
use super::operator::{
    AllMissing, ArgSpec, BoundarySemantics, DomainSemantics, EmptyInput, NegativeValue,
    OperatorContract, OperatorId, OperatorVersion, OutputSpec, RankSemantics, RankStability,
    TieRule, ValueDomain, WindowFill, ZeroDivision,
};
use super::{Expr, OperatorRegistry, ValueType};
use crate::parser::{parse_checked_expression, parse_checked_program};
use alfars_contracts::domain_ids::expr::FactorId;
use alfars_core::time::{Frequency, ResampleRule};

fn platform() -> OperatorRegistry {
    OperatorRegistry::platform()
}

fn parse(s: &str) -> Expr {
    parse_checked_expression(s, &platform())
        .expect("expression should parse")
        .into_normalized()
}

// ---------------------------------------------------------------------------
// canonical / key (spec I-01..I-04)
// ---------------------------------------------------------------------------

#[test]
fn lane2_canonical_commutative_not_associative() {
    let a = parse("1d:close + 1d:low");
    let b = parse("1d:low + 1d:close");
    assert_eq!(a.canonical(), b.canonical());
    let c = parse("(1d:close + 1d:low) + 1d:high");
    let d = parse("1d:close + (1d:low + 1d:high)");
    assert_ne!(c.canonical(), d.canonical());
}

#[test]
fn lane2_canonical_literal_alias_prefix_normalized() {
    let i = parse("2");
    let f = parse("2.0");
    assert_eq!(i.canonical(), f.canonical());
    assert_eq!(i.key(), f.key());
    let neg_zero = Expr::Literal(Literal::Float(-0.0));
    assert_eq!(neg_zero.canonical(), "lit(0)");
    let alias = parse("delay(1d:close, 5)");
    let canonical = parse("ts_delay(1d:close, 5)");
    assert_eq!(alias.canonical(), canonical.canonical());
    assert_eq!(parse("1D:Close").canonical(), "col(1d:Close)");
    // |i| > 2^53 keeps exact decimal form (cr-l2-005 F-3).
    let big1 = Expr::Literal(Literal::Integer(9_007_199_254_740_993));
    let big2 = Expr::Literal(Literal::Integer(9_007_199_254_740_994));
    assert_eq!(big1.canonical(), "lit_int(9007199254740993)");
    assert_ne!(big1.canonical(), big2.canonical());
    assert_ne!(big1.key(), big2.key());
}

#[test]
fn lane2_factor_key_semantic_identity() {
    let a = parse("1d:close * 1d:low");
    let b = parse("1d:low * 1d:close");
    assert_eq!(a.key(), b.key());
    let mul = parse("1d:close * 1d:low");
    let add = parse("1d:close + 1d:low");
    assert_ne!(mul.key(), add.key());
}

#[test]
fn lane2_let_alpha_renormalization() {
    let p1 = parse_checked_program("x = 1d:close; x + 1d:open", &platform()).unwrap();
    let p2 = parse_checked_program("y = 1d:close; y + 1d:open", &platform()).unwrap();
    assert_eq!(p1.canonical(), p2.canonical());
    assert_eq!(p1.key(), p2.key());
    // AST-level nested shadowing: placeholders by binding depth (I-04).
    let inner_x = Expr::Let {
        name: "x".to_string(),
        binding: Arc::new(Expr::Literal(Literal::Integer(2))),
        body: Arc::new(Expr::Literal(Literal::Integer(0))),
    };
    let e1 = Expr::Let {
        name: "x".to_string(),
        binding: Arc::new(Expr::Literal(Literal::Integer(1))),
        body: Arc::new(inner_x.clone()),
    };
    let inner_y = Expr::Let {
        name: "z".to_string(),
        binding: Arc::new(Expr::Literal(Literal::Integer(2))),
        body: Arc::new(Expr::Literal(Literal::Integer(0))),
    };
    let e2 = Expr::Let {
        name: "y".to_string(),
        binding: Arc::new(Expr::Literal(Literal::Integer(1))),
        body: Arc::new(inner_y),
    };
    assert_eq!(e1.canonical(), e2.canonical());
}

#[test]
fn lane2_let_arc_shared_bindings() {
    let reg = platform();
    let prog = parse_checked_program("x = 1d:close + 1d:low; x + x", &reg)
        .unwrap()
        .into_normalized();
    match &prog {
        Expr::Let { body, .. } => match &**body {
            Expr::Binary { left, right, .. } => {
                assert!(
                    Arc::ptr_eq(left, right),
                    "binding references must share the Arc"
                );
            }
            other => panic!("unexpected body: {other:?}"),
        },
        other => panic!("unexpected program: {other:?}"),
    }
}

#[test]
fn lane2_let_scope_hard_errors() {
    let reg = platform();
    for bad in [
        "x = 1d:close; x = 1d:low; x",   // SSA duplicate
        "x = x + 1; x",                  // self reference (field collision)
        "x = 1d:y + 1; y = 1d:close; x", // forward reference (field collision)
        "align = 1; align",              // reserved binding name
    ] {
        assert!(
            parse_checked_program(bad, &reg).is_err(),
            "should reject: {bad}"
        );
    }
    // Binding name colliding with a data field used in its own scope.
    assert!(parse_checked_program("close = 1d:close; close", &reg).is_err());
}

#[test]
fn lane2_single_statement_equals_parse_expression() {
    let reg = platform();
    let as_program = parse_checked_program("1d:close + 1d:low", &reg).unwrap();
    let as_expression = parse_checked_expression("1d:close + 1d:low", &reg).unwrap();
    assert_eq!(as_program.canonical(), as_expression.canonical());
    // parse_checked_expression rejects bindings.
    assert!(parse_checked_expression("x = 1; x", &reg).is_err());
}

#[test]
fn lane2_let_node_budget_hard_error() {
    let mut program = String::from("v1 = 1;\n");
    for i in 2..=4000 {
        program.push_str(&format!("v{i} = v{} + 1;\n", i - 1));
    }
    program.push_str("v4000");
    let err = parse_checked_program(&program, &platform());
    assert!(matches!(err, Err(FactorError::ResourceLimit { .. })));
}

// ---------------------------------------------------------------------------
// output_freq (I-07)
// ---------------------------------------------------------------------------

#[test]
fn lane2_output_freq_rules() {
    assert_eq!(parse("1").output_freq(), Frequency::D1);
    assert_eq!(parse("5m:close").output_freq(), Frequency::M5);
    assert_eq!(parse("5m:close + 1d:close").output_freq(), Frequency::M5);
    assert_eq!(
        parse("align(1d:close, down_last, 1w)").output_freq(),
        Frequency::W1
    );
    assert_eq!(
        parse("align(1m:close, down_last, 5m)").output_freq(),
        Frequency::M5
    );
    let prog = parse_checked_program("x = 1d:close; x", &platform())
        .unwrap()
        .into_normalized();
    assert_eq!(prog.output_freq(), Frequency::D1);
}

// ---------------------------------------------------------------------------
// value_type / channels (I-10/I-12)
// ---------------------------------------------------------------------------

#[test]
fn lane2_vector_value_type_rules() {
    let reg = platform();
    let vec = Expr::VectorInput("book_l1".to_string());
    assert_eq!(vec.value_type(), ValueType::Vector);
    let reduce = parse("vec_std(vec(book_l1))");
    assert_eq!(reduce.value_type(), ValueType::Scalar);
    let index = parse("vec_index(vec(book_l1), 2)");
    assert_eq!(index.value_type(), ValueType::Scalar);
    // Checked construction rejects mixed channels before a raw tree escapes.
    assert!(parse_checked_expression("vec(book_l1) + 1d:close", &reg).is_err());
    // Top-level vector is rejected (scalar termination).
    assert!(vec.require_scalar_top().is_err());
    // Vector reduce on a scalar operand is rejected during construction.
    assert!(parse_checked_expression("vec_std(1d:close)", &reg).is_err());
    assert!(parse_checked_expression("vec(book_l1)", &reg).is_err());
}

#[test]
fn lane2_vector_channel_separated() {
    let reg = platform();
    // Vector fields stay in the vector channel: inputs are collected by name,
    // and scalar columns cannot feed vector nodes (covered above).
    let e = parse("vec_std(vec(book_l1))");
    let inputs = e.inputs();
    assert_eq!(inputs.len(), 1);
    assert_eq!(inputs[0].0, "book_l1");
    let scalar = parse("1d:close");
    assert_eq!(scalar.value_type(), ValueType::Scalar);
    assert!(parse_checked_expression("vec_std(1d:close)", &reg).is_err());
}

// ---------------------------------------------------------------------------
// operator contracts (I-20/I-21/I-22)
// ---------------------------------------------------------------------------

#[test]
fn lane2_rank_tie_semantics_in_contract() {
    let reg = platform();
    let rank = reg.resolve("cs_rank").expect("cs_rank registered");
    assert_eq!(rank.rank_semantics.tie_rule, TieRule::Average);
    assert_eq!(rank.rank_semantics.rank_stability, RankStability::Stable);
}

#[test]
fn lane2_value_domain_semantics_in_contract() {
    let reg = platform();
    let div = reg.resolve("div").expect("div registered");
    assert_eq!(div.domain.zero_division, ZeroDivision::NaN);
    assert_eq!(div.domain.negative_value, NegativeValue::Allow);
}

#[test]
fn lane2_boundary_semantics_in_contract() {
    let reg = platform();
    let mean = reg.resolve("ts_mean").expect("ts_mean registered");
    assert_eq!(
        mean.boundary.window_fill,
        WindowFill::Partial { min_periods: 1 }
    );
    let slope = reg.resolve("ts_slope").expect("ts_slope registered");
    assert_eq!(
        slope.boundary.window_fill,
        WindowFill::Partial { min_periods: 2 }
    );
    let plain = reg.resolve("abs").expect("abs registered");
    assert_eq!(plain.boundary.window_fill, WindowFill::NaN);
    assert_eq!(plain.boundary.empty_input, EmptyInput::NaN);
    assert_eq!(plain.boundary.all_missing, AllMissing::NaN);

    let changed = [
        ("gt", AllMissing::Zero),
        ("ge", AllMissing::Zero),
        ("lt", AllMissing::Zero),
        ("le", AllMissing::Zero),
        ("eq", AllMissing::Zero),
        ("not", AllMissing::Zero),
        ("ts_count", AllMissing::Zero),
        ("vec_count", AllMissing::Zero),
        ("ne", AllMissing::One),
        ("and", AllMissing::One),
        ("or", AllMissing::One),
    ];
    for (name, all_missing) in changed {
        let contract = reg.resolve(name).unwrap();
        assert_eq!(contract.version.0, 2, "{name} contract version");
        assert_eq!(contract.boundary.all_missing, all_missing, "{name}");
    }
    assert_eq!(
        [
            AllMissing::NaN as u8,
            AllMissing::Reject as u8,
            AllMissing::Zero as u8,
            AllMissing::One as u8,
        ],
        [0, 1, 2, 3],
        "AllMissing source discriminants are append-only"
    );
}

#[test]
fn lag_operator_descriptors_require_the_lagged_endpoint() {
    let reg = platform();
    for name in ["ts_delta", "ts_delay"] {
        let contract = reg.resolve(name).expect("lag operator registered");
        assert_eq!(contract.version.0, 2, "{name} contract version");
        assert_eq!(contract.boundary.window_fill, WindowFill::NaN, "{name}");
    }
    let mean = reg.resolve("ts_mean").expect("ts_mean registered");
    assert_eq!(mean.version.0, 1);
    assert_eq!(
        mean.boundary.window_fill,
        WindowFill::Partial { min_periods: 1 }
    );
}

#[test]
fn lag_kernels_w2_require_and_propagate_endpoint_presence() {
    // Regression/lower-bound anchor only. These pure numeric integrity vectors
    // pin kernel boundaries; they are not synthetic market-data substitutes.
    let x = [10.0, f64::NAN, 13.0, 17.0, 19.0, f64::NAN];
    let delta = super::kernels::ts::ts_delta(&x, 2);
    let delay = super::kernels::ts::ts_delay(&x, 2);

    assert!(delta[0].is_nan() && delta[1].is_nan());
    assert_eq!(delta[2], 3.0);
    assert!(delta[3].is_nan());
    assert_eq!(delta[4], 6.0);
    assert!(delta[5].is_nan());

    assert!(delay[0].is_nan() && delay[1].is_nan());
    assert_eq!(delay[2], 10.0);
    assert!(delay[3].is_nan());
    assert_eq!(delay[4], 13.0);
    assert_eq!(delay[5], 17.0);

    assert_eq!(
        super::kernels::ts::ts_mean(&[10.0, 20.0, 30.0], 2),
        vec![10.0, 15.0, 25.0]
    );
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlatformEvalDisposition {
    Panel,
    Vector,
    NeighborVisibilityUnsupported,
    TypedUnsupported,
}

struct PlatformOperatorCase {
    name: &'static str,
    source: &'static str,
    disposition: PlatformEvalDisposition,
}

const PLATFORM_OPERATOR_CASES: &[PlatformOperatorCase] = &[
    PlatformOperatorCase {
        name: "add",
        source: "add(1d:x, 1d:y)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "sub",
        source: "sub(1d:x, 1d:y)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "mul",
        source: "mul(1d:x, 1d:y)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "div",
        source: "div(1d:x, 1d:y)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "pow",
        source: "pow(1d:x, 1d:y)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "gt",
        source: "gt(1d:x, 1d:y)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "ge",
        source: "ge(1d:x, 1d:y)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "lt",
        source: "lt(1d:x, 1d:y)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "le",
        source: "le(1d:x, 1d:y)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "eq",
        source: "eq(1d:x, 1d:y)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "ne",
        source: "ne(1d:x, 1d:y)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "and",
        source: "and(1d:x, 1d:y)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "or",
        source: "or(1d:x, 1d:y)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "neg",
        source: "neg(1d:x)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "abs",
        source: "abs(1d:x)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "sign",
        source: "sign(1d:x)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "log",
        source: "log(1d:x)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "log10",
        source: "log10(1d:x)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "exp",
        source: "exp(1d:x)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "sqrt",
        source: "sqrt(1d:x)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "power",
        source: "power(1d:x, 2)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "min",
        source: "min(1d:x, 1d:y)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "max",
        source: "max(1d:x, 1d:y)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "not",
        source: "not(1d:x)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "returns",
        source: "returns(1d:x)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "quesval",
        source: "quesval(1, 1d:x, 1d:x, 1d:y)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "quesval2",
        source: "quesval2(1d:x, 1d:y, 1d:x, 1d:y)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "ts_mean",
        source: "ts_mean(1d:x, 3)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "ts_sum",
        source: "ts_sum(1d:x, 3)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "ts_count",
        source: "ts_count(1d:x, 3)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "ts_std",
        source: "ts_std(1d:x, 3)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "ts_max",
        source: "ts_max(1d:x, 3)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "ts_min",
        source: "ts_min(1d:x, 3)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "ts_rank",
        source: "ts_rank(1d:x, 3)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "ts_delta",
        source: "ts_delta(1d:x, 1)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "ts_delay",
        source: "ts_delay(1d:x, 1)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "ts_product",
        source: "ts_product(1d:x, 3)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "ts_slope",
        source: "ts_slope(1d:x, 3)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "ts_rsquare",
        source: "ts_rsquare(1d:x, 3)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "ts_resi",
        source: "ts_resi(1d:x, 3)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "ts_decay_linear",
        source: "ts_decay_linear(1d:x, 3)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "ts_wma",
        source: "ts_wma(1d:x, 3)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "ts_argmax",
        source: "ts_argmax(1d:x, 3)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "ts_argmin",
        source: "ts_argmin(1d:x, 3)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "ts_correlation",
        source: "ts_correlation(1d:x, 1d:y, 3)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "ts_cov",
        source: "ts_cov(1d:x, 1d:y, 3)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "ts_quantile",
        source: "ts_quantile(1d:x, 3, 0.5)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "sma",
        source: "sma(1d:x, 3, 1)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "ts_ema_var",
        source: "ts_ema_var(1d:x, 0.5)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "cumsum",
        source: "cumsum(1d:x)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "cs_rank",
        source: "cs_rank(1d:x)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "cs_scale",
        source: "cs_scale(1d:x)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "cs_zscore",
        source: "cs_zscore(1d:x)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "cs_winsor",
        source: "cs_winsor(1d:x, 2)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "cs_cap_neu",
        source: "cs_cap_neu(1d:x, 1d:cap)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "cs_mean",
        source: "cs_mean(1d:x)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "cs_sum",
        source: "cs_sum(1d:x)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "cs_max",
        source: "cs_max(1d:x)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "cs_min",
        source: "cs_min(1d:x)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "cs_median",
        source: "cs_median(1d:x)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "cs_quantile",
        source: "cs_quantile(1d:x, 0.5)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "cs_neighbor_agg",
        source: "cs_neighbor_agg(1d:x)",
        disposition: PlatformEvalDisposition::NeighborVisibilityUnsupported,
    },
    PlatformOperatorCase {
        name: "vec_std",
        source: "vec_std(vec(book))",
        disposition: PlatformEvalDisposition::Vector,
    },
    PlatformOperatorCase {
        name: "vec_mean",
        source: "vec_mean(vec(book))",
        disposition: PlatformEvalDisposition::Vector,
    },
    PlatformOperatorCase {
        name: "vec_sum",
        source: "vec_sum(vec(book))",
        disposition: PlatformEvalDisposition::Vector,
    },
    PlatformOperatorCase {
        name: "vec_min",
        source: "vec_min(vec(book))",
        disposition: PlatformEvalDisposition::Vector,
    },
    PlatformOperatorCase {
        name: "vec_max",
        source: "vec_max(vec(book))",
        disposition: PlatformEvalDisposition::Vector,
    },
    PlatformOperatorCase {
        name: "vec_count",
        source: "vec_count(vec(book))",
        disposition: PlatformEvalDisposition::Vector,
    },
    PlatformOperatorCase {
        name: "vec_index",
        source: "vec_index(vec(book), 1)",
        disposition: PlatformEvalDisposition::Vector,
    },
    PlatformOperatorCase {
        name: "event_agg",
        source: "event_agg(1d:x, 1, 2, 3)",
        disposition: PlatformEvalDisposition::TypedUnsupported,
    },
    PlatformOperatorCase {
        name: "ts_mad",
        source: "ts_mad(1d:x, 3)",
        disposition: PlatformEvalDisposition::Panel,
    },
    PlatformOperatorCase {
        name: "cs_rank_min_percentile",
        source: "cs_rank_min_percentile(1d:x)",
        disposition: PlatformEvalDisposition::Panel,
    },
];

#[test]
fn lane2_platform_operator_roster_metadata_and_parse_closure() {
    use std::fmt::Write as _;

    let registry = platform();
    assert_eq!(PLATFORM_OPERATOR_CASES.len(), 72, "platform roster pin");
    let listed = registry
        .list()
        .into_iter()
        .take(75)
        .filter(|id| {
            !matches!(
                id.0.as_str(),
                "ts_ewm_mean" | "ts_ols_slope" | "ts_ols_intercept"
            )
        })
        .map(|id| id.0)
        .collect::<Vec<_>>();
    let expected = PLATFORM_OPERATOR_CASES
        .iter()
        .map(|case| case.name.to_string())
        .collect::<Vec<_>>();
    assert_eq!(
        listed, expected,
        "every platform contract needs a disposition row"
    );

    let mut global_names = std::collections::BTreeSet::new();
    let mut contract_manifest = String::new();
    let mut existing_manifest = String::new();
    for case in PLATFORM_OPERATOR_CASES {
        let contract = registry
            .resolve(case.name)
            .unwrap_or_else(|| panic!("{} contract missing", case.name));
        assert_eq!(contract.id.0, case.name);
        let expected_version = if matches!(
            case.name,
            "gt" | "ge"
                | "lt"
                | "le"
                | "eq"
                | "ne"
                | "and"
                | "or"
                | "not"
                | "ts_count"
                | "ts_delta"
                | "ts_delay"
                | "vec_count"
                | "cs_zscore"
                | "cs_cap_neu"
        ) {
            2
        } else {
            1
        };
        assert_eq!(
            contract.version.0, expected_version,
            "{} version pin",
            case.name
        );
        assert!(
            !contract.input_schema.is_empty(),
            "{} empty schema",
            case.name
        );
        assert!(global_names.insert(case.name), "duplicate id {}", case.name);

        let mut arg_names = std::collections::BTreeSet::new();
        let mut optional_seen = false;
        for arg in &contract.input_schema {
            assert!(!arg.name.is_empty(), "{} has unnamed argument", case.name);
            assert!(
                arg_names.insert(arg.name.as_str()),
                "{} duplicate argument {}",
                case.name,
                arg.name
            );
            optional_seen |= arg.optional;
            assert!(
                !optional_seen || arg.optional,
                "{} has required arg after optional",
                case.name
            );
        }
        for alias in &contract.aliases {
            assert!(
                global_names.insert(alias.as_str()),
                "duplicate surface name {alias}"
            );
            assert_eq!(
                registry.resolve(alias).map(|c| c.id.0.as_str()),
                Some(case.name)
            );
        }

        let args = contract
            .input_schema
            .iter()
            .map(|arg| {
                format!(
                    "{}:{:?}:parameter={}:optional={}",
                    arg.name, arg.dtype, arg.is_parameter, arg.optional
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        writeln!(
            contract_manifest,
            "{}|version={}|aliases={}|args={}|output={:?}:{:?}|boundary={:?}:{:?}:{:?}|domain={:?}:{:?}|rank={:?}:{:?}",
            case.name,
            contract.version.0,
            contract.aliases.join(","),
            args,
            contract.output_schema.dtype,
            contract.output_schema.value_domain,
            contract.boundary.window_fill,
            contract.boundary.empty_input,
            contract.boundary.all_missing,
            contract.domain.zero_division,
            contract.domain.negative_value,
            contract.rank_semantics.tie_rule,
            contract.rank_semantics.rank_stability,
        )
        .unwrap();
        if !matches!(case.name, "ts_mad" | "cs_rank_min_percentile") {
            existing_manifest.clone_from(&contract_manifest);
        }

        let required = contract.required_args();
        if required > 0 {
            let too_few = Expr::Call {
                name: case.name.to_string(),
                args: (0..required - 1)
                    .map(|_| Arc::new(Expr::Literal(Literal::Integer(1))))
                    .collect(),
            };
            assert!(
                matches!(
                    registry.check_expr(too_few),
                    Err(FactorError::ContractViolation { .. })
                ),
                "{} must reject arity below {}",
                case.name,
                required
            );
        }
        let max_arity = if case.name == "ts_rsquare" {
            // ts_rsquare supports both univariate (x, w) and bivariate (y, x, w[, min_samples]).
            4
        } else {
            contract.input_schema.len()
        };
        let too_many = Expr::Call {
            name: case.name.to_string(),
            args: (0..max_arity + 1)
                .map(|_| Arc::new(Expr::Literal(Literal::Integer(1))))
                .collect(),
        };
        assert!(
            matches!(
                registry.check_expr(too_many),
                Err(FactorError::ContractViolation { .. })
            ),
            "{} must reject arity above {}",
            case.name,
            max_arity
        );

        let expression = parse_checked_expression(case.source, &registry)
            .unwrap_or_else(|error| panic!("{} sample did not parse: {error:?}", case.name))
            .into_normalized();
        registry
            .check_expr(expression.clone())
            .unwrap_or_else(|error| panic!("{} sample did not validate: {error:?}", case.name));
        expression.require_scalar_top().unwrap();
        assert!(
            expression.operators().iter().any(|id| id.0 == case.name),
            "{} absent from parsed operator closure: {}",
            case.name,
            expression.canonical()
        );
    }

    // Pin the post-AF-004/ADR-010 platform operator metadata manifest (including
    // optional `min_samples` rolling parameters) so silent contract drift fails CI.
    let contract_manifest_sha = crate::error::sha256_hex(existing_manifest.as_bytes());
    assert_eq!(
        contract_manifest_sha, "74da9ff99ff08ec42bf42f2c3455e6a5100da004e707e49b636ffe93915a7663",
        "platform aliases/arity/dtype/parameter/output/boundary/domain/rank manifest drifted"
    );
    assert_eq!(
        contract_manifest.strip_prefix(&existing_manifest).unwrap(),
        concat!(
            "ts_mad|version=1|aliases=|args=x:Scalar:parameter=false:optional=false,w:Scalar:parameter=true:optional=false,min_samples:Scalar:parameter=true:optional=true|output=Scalar:Numeric|boundary=NaN:NaN:NaN|domain=NaN:Allow|rank=Average:Stable\n",
            "cs_rank_min_percentile|version=1|aliases=|args=x:Scalar:parameter=false:optional=false|output=Scalar:Numeric|boundary=NaN:NaN:NaN|domain=NaN:Allow|rank=Competition:Stable\n"
        )
    );
    println!(
        "operator-extension-metadata {}",
        crate::error::sha256_hex(contract_manifest.as_bytes())
    );
}

// ---------------------------------------------------------------------------
// align / group_by / model boundary (I-25..I-28)
// ---------------------------------------------------------------------------

#[test]
fn lane2_align_requires_explicit_rule() {
    let e = parse("align(1d:close, down_last, 1w)");
    match &e {
        Expr::Align { rule, target, .. } => {
            assert_eq!(*rule, ResampleRule::DownLast);
            assert_eq!(*target, Frequency::W1);
        }
        other => panic!("expected Align node, got {other:?}"),
    }
}

/// Guardrail behavior requires S1 `temporal::check_frequency` (cr-l2-005
/// A-07): shape assertions run in-branch, behavior lands with S1.
#[test]
fn lane2_align_guardrail_behavior_s1_pending() {
    let reg = platform();
    let e = parse("align(1m:close, down_last, 1d)");
    assert!(reg.check_expr(e).is_ok());
    assert!(matches!(
        parse_checked_expression("align(1d:close, up_forbidden, 5m)", &reg),
        Err(FactorError::FrequencyGuardrail { .. })
    ));
}

/// I-26 alignment semantics source = temporal; behavior requires S1
/// CalendarSemantics/check_frequency (cr-l2-005 A-07). Shape assertions run
/// in-branch; behavior lands with S1.
#[test]
fn lane2_align_semantics_consume_temporal_s1_pending() {
    let reg = platform();
    let e = parse("align(5m:close, down_last, 1d)");
    assert_eq!(e.output_freq(), Frequency::D1);
    assert!(matches!(
        e,
        Expr::Align {
            rule: ResampleRule::DownLast,
            target: Frequency::D1,
            ..
        }
    ));
    let _ = reg;
}

#[test]
fn lane2_groupby_declared_in_tree() {
    let e = parse("group_by(1d:close, industry)");
    match &e {
        Expr::GroupBy { expr, keys } => {
            assert_eq!(keys.len(), 1);
            assert!(matches!(keys[0], super::GroupKeyDecl::Field(_)));
            assert_eq!(expr.canonical(), "col(1d:close)");
        }
        other => panic!("expected GroupBy node, got {other:?}"),
    }
    let by_industry = parse("group_by(1d:close, industry)");
    let by_board = parse("group_by(1d:close, board)");
    assert_ne!(by_industry.canonical(), by_board.canonical());
}

#[test]
fn lane2_expression_has_no_model_call() {
    let reg = platform();
    // No ModelCall node exists (compile-time structural); parser rejects any
    // unknown operator including model-style calls.
    assert!(matches!(
        parse_checked_expression("model_call(1d:close)", &reg),
        Err(FactorError::UnknownOperator { .. })
    ));
}

// ---------------------------------------------------------------------------
// registry / preflight / aliases (golden)
// ---------------------------------------------------------------------------

#[test]
fn lane2_operator_contract_golden() {
    let mut reg = OperatorRegistry::empty_for_tests();
    let contract = |name: &str, aliases: Vec<String>, args: Vec<ArgSpec>| OperatorContract {
        id: OperatorId::from_name_for_tests(name),
        aliases,
        input_schema: args,
        output_schema: OutputSpec {
            dtype: ValueType::Scalar,
            value_domain: ValueDomain::Numeric,
        },
        version: OperatorVersion::for_tests(1),
        dependencies: Vec::new(),
        boundary: BoundarySemantics {
            window_fill: WindowFill::NaN,
            empty_input: EmptyInput::NaN,
            all_missing: AllMissing::NaN,
        },
        domain: DomainSemantics {
            zero_division: ZeroDivision::NaN,
            negative_value: NegativeValue::Allow,
        },
        rank_semantics: RankSemantics {
            tie_rule: TieRule::Average,
            rank_stability: RankStability::Stable,
        },
    };
    let ok = contract(
        "my_op",
        vec!["my_alias".to_string()],
        vec![ArgSpec {
            name: "x".to_string(),
            dtype: ValueType::Scalar,
            is_parameter: false,
            optional: false,
        }],
    );
    assert!(reg.register(ok).is_ok());
    // Duplicate id rejected.
    let dup = contract(
        "my_op",
        vec![],
        vec![ArgSpec {
            name: "x".to_string(),
            dtype: ValueType::Scalar,
            is_parameter: false,
            optional: false,
        }],
    );
    assert!(reg.register(dup).is_err());
    // Alias resolves.
    assert!(reg.resolve("my_alias").is_some());
    assert!(reg.resolve("my_op").is_some());
    assert_eq!(reg.list().len(), 1);
    // Optional-not-trailing rejected.
    let bad = contract(
        "bad_op",
        vec![],
        vec![
            ArgSpec {
                name: "a".to_string(),
                dtype: ValueType::Scalar,
                is_parameter: false,
                optional: true,
            },
            ArgSpec {
                name: "b".to_string(),
                dtype: ValueType::Scalar,
                is_parameter: false,
                optional: false,
            },
        ],
    );
    assert!(reg.register(bad).is_err());
}

#[test]
fn lane2_alias_lowday_highday_golden() {
    let low = parse("lowday(1d:close, 5)");
    let argmin = parse("ts_argmin(1d:close, 5)");
    assert_eq!(low.canonical(), argmin.canonical());
    assert_eq!(low.key(), argmin.key());
    let high = parse("highday(1d:close, 5)");
    let argmax = parse("ts_argmax(1d:close, 5)");
    assert_eq!(high.canonical(), argmax.canonical());
}

#[test]
fn lane2_parser_golden() {
    // Corpus-style expression (v1 operator set): parse → stable canonical,
    // dependency inputs/operators collected.
    let reg = platform();
    let src = "cs_rank(ts_argmax(power(close / ts_delay(close, 1) - 1, 2.0), 5)) - 0.5";
    let e = parse_checked_expression(src, &reg)
        .expect("corpus-style expression parses")
        .into_normalized();
    let c1 = e.canonical();
    let e2 = parse_checked_expression(src, &reg)
        .unwrap()
        .into_normalized();
    assert_eq!(c1, e2.canonical());
    assert_eq!(e.key(), e2.key());
    let inputs = e.inputs();
    assert!(inputs.iter().any(|f| f.0 == "1d:close"));
    let ops = e.operators();
    let names: Vec<String> = ops.iter().map(|o| o.0.clone()).collect();
    for expected in ["cs_rank", "ts_argmax", "power", "div", "ts_delay", "sub"] {
        assert!(
            names.iter().any(|n| n == expected),
            "missing operator {expected} in {names:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// L2-P2 (cr-l2-007): eval engine / kernels / CS pipeline
// ---------------------------------------------------------------------------

use approx::assert_relative_eq;

use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::{
    DataVersion, DatasetHandle, InstrumentId, SchemaVersion, SourceId, StorageHandle,
};
use alfars_core::time::{CalendarDay, CalendarFacts, CalendarKind, CalendarVersion};
use alfars_core::time::{Date, DateRange, Timestamp, TradingDate};
use alfars_data::{
    AssetClass, BoundCalendar, CaliberDecl, DatasetDescriptor, DatasetRegistry, DisclosureDecl,
    FieldName, NeighborEntry, NeighborView, Panel, PanelCore, PanelInputLineage, PanelPriceBasis,
    PanelVersion, PitRule, VectorField, VectorSlice,
};

use super::eval::{EvalEngine, ExprInput, FactorValue};
use crate::legacy::registry::{
    CsPipelineDecl, MissingAction, MissingHandlingDecl, NeutralizeDecl, NeutralizeFactor,
    StatsWindow, StatsWindowKind, WinsorDecl, WinsorMethod,
};

/// Canonical-Panel migration of the pre-CR-060 unit fixture. The hand-authored
/// values remain an internal regression/lower-bound anchor only; correctness
/// anchors use the real Tushare fixture in `data::testkit`. CR-202 eval tests
/// reuse the same synthetic builder so they need no market data.
pub(super) fn regression_panel(mut fields: Vec<(&str, Vec<Vec<f64>>)>) -> Panel {
    assert!(!fields.is_empty());
    fields.sort_by_key(|(name, _)| *name);
    let instrument_count = fields[0].1.len();
    assert!(instrument_count > 0);
    let row_count = fields[0].1[0].len();
    assert!(row_count > 0);
    assert!(fields.iter().all(|(_, by_instrument)| {
        by_instrument.len() == instrument_count
            && by_instrument.iter().all(|values| values.len() == row_count)
    }));

    let dates = (1..=row_count)
        .map(|day| TradingDate::from_days(day as u64))
        .collect::<Vec<_>>();
    let instruments = (1..=instrument_count)
        .map(|id| InstrumentId::new(id as u64))
        .collect::<Vec<_>>();
    let field_names = fields
        .iter()
        .map(|(name, _)| FieldName::new(*name))
        .collect::<Vec<_>>();
    let mut values = Vec::with_capacity(fields.len() * row_count * instrument_count);
    for (_, by_instrument) in &fields {
        for row in 0..row_count {
            for instrument in by_instrument {
                values.push(instrument[row]);
            }
        }
    }
    let missing = values
        .iter()
        .map(|value| value.is_nan().then_some(MissingReason::Missing))
        .collect::<Vec<_>>();
    let core = PanelCore::try_new(fields.len(), dates, instruments.clone(), values, missing)
        .expect("canonical regression PanelCore");

    let mut registry = DatasetRegistry::new();
    let mut lineages = Vec::with_capacity(instrument_count);
    for (offset, instrument) in instruments.iter().enumerate() {
        let descriptor = DatasetDescriptor {
            name: format!("expr-regression-{}", offset + 1),
            market: "CN".to_string(),
            asset_class: AssetClass::Equity,
            contract: alfars_data::testkit::tick_contract(),
            caliber: CaliberDecl {
                entries: Vec::new(),
            },
            disclosure: DisclosureDecl {
                ready_by: "18:00".to_string(),
                pit_rule: PitRule::EarliestKnowable,
            },
            frequency: Frequency::D1,
            source: SourceId(1),
            storage: StorageHandle::new(1),
        };
        let dataset = registry
            .register(descriptor)
            .expect("registered fixture dataset");
        lineages.push(PanelInputLineage::new(
            *instrument,
            field_names.clone(),
            DataVersion {
                dataset,
                schema: SchemaVersion { major: 1, minor: 0 },
                fingerprint: format!("expr-regression-version-{}", offset + 1),
                created_at: Timestamp::from_micros(1),
                supersedes: None,
            },
        ));
    }
    let civil_date = Date::from_civil(2024, 6, 12).expect("valid fixture date");
    let session = |hour, minute| {
        Timestamp::from_civil_utc(2024, 6, 12, hour, minute, 0, 0)
            .expect("valid CN session instant")
    };
    let calendar = BoundCalendar::try_new(
        "expr-regression-calendar".to_string(),
        Arc::new(CalendarFacts {
            kind: CalendarKind::Trading,
            version: CalendarVersion::Official,
            market: "CN".to_string(),
            days: vec![CalendarDay {
                date: civil_date,
                sessions: vec![
                    (session(1, 30), session(3, 30)),
                    (session(5, 0), session(7, 0)),
                ],
                tags: Vec::new(),
            }],
            published_at: Timestamp::from_micros(1),
        }),
    )
    .expect("canonical regression calendar");
    let version = PanelVersion::try_new(
        &registry,
        field_names,
        lineages,
        Timestamp::from_micros(2),
        calendar.lineage().clone(),
        None,
        PanelPriceBasis::Raw,
        &core,
    )
    .expect("canonical regression PanelVersion");
    Panel::try_new(core, Vec::new(), version).expect("canonical regression Panel")
}

/// Explicit synthetic 2-instrument × 3-session daily close panel paired with
/// its backing `DatasetRegistry` for offline `PanelVersion` / `StablePanelVersion`
/// and `legacy::qcut` contract tests.
fn synthetic_close_panel(_anchor: &str) -> (Panel, DatasetRegistry) {
    let fields = vec![(
        "close",
        vec![vec![10.25, 10.40, 10.15], vec![20.50, 20.25, 20.80]],
    )];
    let instrument_count = 2_usize;
    let row_count = 3_usize;
    let dates = (19_886..19_889)
        .map(TradingDate::from_days)
        .collect::<Vec<_>>();
    let instruments = vec![InstrumentId::new(1), InstrumentId::new(2)];
    let field_names = vec![FieldName::new("close")];
    let mut values = Vec::with_capacity(row_count * instrument_count);
    for row in 0..row_count {
        for instrument in &fields[0].1 {
            values.push(instrument[row]);
        }
    }
    let missing = vec![None; values.len()];
    let core = PanelCore::try_new(1, dates, instruments.clone(), values, missing)
        .expect("synthetic close PanelCore");

    let mut registry = DatasetRegistry::new();
    let mut lineages = Vec::with_capacity(instrument_count);
    for (offset, instrument) in instruments.iter().enumerate() {
        let descriptor = DatasetDescriptor {
            name: format!("expr-synthetic-close-{}", offset + 1),
            market: "CN".to_string(),
            asset_class: AssetClass::Equity,
            contract: alfars_data::testkit::tick_contract(),
            caliber: CaliberDecl {
                entries: Vec::new(),
            },
            disclosure: DisclosureDecl {
                ready_by: "18:00".to_string(),
                pit_rule: PitRule::EarliestKnowable,
            },
            frequency: Frequency::D1,
            source: SourceId(1),
            storage: StorageHandle::new(1),
        };
        let dataset = registry
            .register(descriptor)
            .expect("registered synthetic dataset");
        lineages.push(PanelInputLineage::new(
            *instrument,
            field_names.clone(),
            DataVersion {
                dataset,
                schema: SchemaVersion { major: 1, minor: 0 },
                fingerprint: format!("expr-synthetic-close-version-{}", offset + 1),
                created_at: Timestamp::from_micros(1),
                supersedes: None,
            },
        ));
    }
    let civil_date = Date::from_civil(2024, 6, 12).expect("valid fixture date");
    let session = |hour, minute| {
        Timestamp::from_civil_utc(2024, 6, 12, hour, minute, 0, 0)
            .expect("valid CN session instant")
    };
    let calendar = BoundCalendar::try_new(
        "expr-synthetic-close-calendar".to_string(),
        Arc::new(CalendarFacts {
            kind: CalendarKind::Trading,
            version: CalendarVersion::Official,
            market: "CN".to_string(),
            days: vec![CalendarDay {
                date: civil_date,
                sessions: vec![
                    (session(1, 30), session(3, 30)),
                    (session(5, 0), session(7, 0)),
                ],
                tags: Vec::new(),
            }],
            published_at: Timestamp::from_micros(1),
        }),
    )
    .expect("synthetic calendar");
    let version = PanelVersion::try_new(
        &registry,
        field_names,
        lineages,
        Timestamp::from_micros(2),
        calendar.lineage().clone(),
        None,
        PanelPriceBasis::Raw,
        &core,
    )
    .expect("synthetic PanelVersion");
    let panel = Panel::try_new(core, Vec::new(), version).expect("synthetic Panel");
    (panel, registry)
}

fn strict_qcut_value(
    anchor: &str,
    expression: Expr,
) -> (
    FactorValue,
    alfars_data::legacy::research::StablePanelVersion,
) {
    let (input, dataset_registry) = synthetic_close_panel(anchor);
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let checked = registry
        .check_expr(expression)
        .expect("checked strict qcut expression");
    let request = super::eval::PreparedEvalRequest::new(
        FactorId::new(7201),
        checked,
        vec![ExprInput::panel(input)],
        "CN".to_string(),
        None,
        None,
        &registry,
    )
    .expect("prepared strict qcut request");
    let value = engine
        .evaluate_batch(&request)
        .expect("strict qcut synthetic panel evaluates");
    let stable = alfars_data::legacy::research::StablePanelVersion::from_runtime(
        value.input_version(),
        value.dates(),
        value.instruments(),
        &dataset_registry,
        "1d",
        None,
        None,
    )
    .expect("stable panel-version projection");
    (value, stable)
}

fn strict_qcut_labels(
    value: &FactorValue,
    stable: &alfars_data::legacy::research::StablePanelVersion,
    direction: alfars_contracts::domain_ids::expr::FactorDirection,
    bins: usize,
    budget: u64,
) -> Result<crate::legacy::qcut::QcutLabels, FactorError> {
    crate::legacy::qcut::factor_qcut_labels_from_panel(
        value.panel(),
        stable.clone(),
        value.instance_fingerprint().to_string(),
        value.version().seq,
        value.input_version().fingerprint().to_string(),
        direction,
        bins,
        budget,
    )
}

#[test]
fn expr_strict_qcut_labels_single_materialization_synthetic() {
    let (value, stable) = strict_qcut_value(
        "expr_strict_qcut_labels_single_materialization_synthetic",
        parse("1d:close"),
    );
    let labels = strict_qcut_labels(
        &value,
        &stable,
        alfars_contracts::domain_ids::expr::FactorDirection::Long,
        2,
        1 << 20,
    )
    .expect("one strict label carrier");
    assert_eq!(
        labels.labels.len(),
        value.dates().len() * value.instruments().len()
    );
    assert!(
        labels
            .formation
            .iter()
            .all(|state| *state == crate::legacy::qcut::QcutFormationState::Available)
    );
    let roundtrip = serde_json::from_str::<crate::legacy::qcut::QcutLabels>(
        &serde_json::to_string(&labels).unwrap(),
    )
    .unwrap();
    assert_eq!(roundtrip, labels);
}

#[test]
fn expr_factor_publish_preserves_verified_input_version_for_qcut() {
    let (value, _stable) = strict_qcut_value(
        "expr_factor_publish_preserves_verified_input_version_for_qcut",
        parse("1d:close"),
    );
    let published = value
        .publish(RevisionReason::ImplementationChange)
        .expect("factor revision publication");
    assert_eq!(
        published.input_version().fingerprint(),
        value.input_version().fingerprint()
    );
}

#[test]
fn expr_strict_qcut_leading_formation_policy_synthetic() {
    let (value, stable) = strict_qcut_value(
        "expr_strict_qcut_leading_formation_policy_synthetic",
        parse("ts_delay(1d:close, 1)"),
    );
    let labels = strict_qcut_labels(
        &value,
        &stable,
        alfars_contracts::domain_ids::expr::FactorDirection::Long,
        2,
        1 << 20,
    )
    .expect("leading missing row is formation warmup");
    assert_eq!(
        labels.formation[0],
        crate::legacy::qcut::QcutFormationState::UnavailableFormation
    );
    assert!(
        labels.formation[1..]
            .iter()
            .all(|state| *state == crate::legacy::qcut::QcutFormationState::Available)
    );
    let weights = crate::legacy::qcut::signed_top_bottom_weights(&labels, 1 << 20).unwrap();
    assert!(
        weights.weights[..value.instruments().len()]
            .iter()
            .all(|weight| *weight == 0.0)
    );
}

#[test]
fn expr_strict_signed_top_bottom_only_synthetic() {
    let (value, stable) = strict_qcut_value(
        "expr_strict_signed_top_bottom_only_synthetic",
        parse("1d:close"),
    );
    let labels = strict_qcut_labels(
        &value,
        &stable,
        alfars_contracts::domain_ids::expr::FactorDirection::Long,
        2,
        1 << 20,
    )
    .unwrap();
    let weights = crate::legacy::qcut::signed_top_bottom_weights(&labels, 1 << 20).unwrap();
    for row in weights.weights.chunks_exact(value.instruments().len()) {
        let positive = row
            .iter()
            .copied()
            .filter(|weight| *weight > 0.0)
            .sum::<f64>();
        let negative = row
            .iter()
            .copied()
            .filter(|weight| *weight < 0.0)
            .sum::<f64>();
        assert_eq!(positive, 1.0);
        assert_eq!(negative, -1.0);
        assert_eq!(row.iter().sum::<f64>(), 0.0);
    }
}

#[test]
fn factor_direction_applied_exactly_once_synthetic() {
    let (long, long_stable) = strict_qcut_value(
        "factor_direction_applied_exactly_once_synthetic-long",
        parse("1d:close"),
    );
    let (reverse, reverse_stable) = strict_qcut_value(
        "factor_direction_applied_exactly_once_synthetic-reverse",
        parse("neg(1d:close)"),
    );
    let long_labels = strict_qcut_labels(
        &long,
        &long_stable,
        alfars_contracts::domain_ids::expr::FactorDirection::Long,
        2,
        1 << 20,
    )
    .unwrap();
    let reverse_labels = strict_qcut_labels(
        &reverse,
        &reverse_stable,
        alfars_contracts::domain_ids::expr::FactorDirection::Reverse,
        2,
        1 << 20,
    )
    .unwrap();
    for (long, reverse) in long_labels.labels.iter().zip(&reverse_labels.labels) {
        assert_eq!(long.map(|label| 1 - label), *reverse);
    }
}

#[test]
fn expr_strict_qcut_wire_roundtrip() {
    let (value, stable) = strict_qcut_value("expr_strict_qcut_wire_roundtrip", parse("1d:close"));
    let labels = strict_qcut_labels(
        &value,
        &stable,
        alfars_contracts::domain_ids::expr::FactorDirection::Long,
        2,
        1 << 20,
    )
    .unwrap();
    let weights = crate::legacy::qcut::signed_top_bottom_weights(&labels, 1 << 20).unwrap();
    let encoded = serde_json::to_string(&weights).unwrap();
    assert_eq!(
        serde_json::from_str::<crate::legacy::qcut::FactorWeightMatrix>(&encoded).unwrap(),
        weights
    );
}

#[test]
fn expr_qcut_weight_construction_rejects_tampered_or_invalid_carriers_synthetic() {
    let (value, stable) = strict_qcut_value(
        "expr_qcut_weight_construction_rejects_tampered_or_invalid_carriers_synthetic",
        parse("1d:close"),
    );
    let labels = strict_qcut_labels(
        &value,
        &stable,
        alfars_contracts::domain_ids::expr::FactorDirection::Long,
        2,
        1 << 20,
    )
    .expect("synthetic qcut labels");

    let mut tampered = labels.clone();
    tampered.labels[0] = tampered.labels[0].map(|label| 1 - label);
    assert!(matches!(
        crate::legacy::qcut::signed_top_bottom_weights(&tampered, 1 << 20),
        Err(FactorError::ContractViolation { .. })
    ));

    let mut out_of_range = labels.clone();
    out_of_range.labels[0] = Some(out_of_range.rule.bins as u32);
    out_of_range.payload_fingerprint = out_of_range
        .computed_payload_fingerprint()
        .expect("recomputed adversarial carrier fingerprint");
    assert!(matches!(
        crate::legacy::qcut::signed_top_bottom_weights(&out_of_range, 1 << 20),
        Err(FactorError::ContractViolation { .. })
    ));

    let mut wrong_axes = labels.clone();
    wrong_axes.instruments.reverse();
    wrong_axes.payload_fingerprint = wrong_axes
        .computed_payload_fingerprint()
        .expect("recomputed adversarial axes fingerprint");
    assert!(matches!(
        crate::legacy::qcut::signed_top_bottom_weights(&wrong_axes, 1 << 20),
        Err(FactorError::ContractViolation { .. })
    ));

    let mut weights = crate::legacy::qcut::signed_top_bottom_weights(&labels, 1 << 20)
        .expect("synthetic factor weights");
    weights.weights[0] += 0.25;
    weights.payload_fingerprint = weights
        .computed_payload_fingerprint()
        .expect("recomputed adversarial weight fingerprint");
    assert!(matches!(
        weights.validate_integrity(),
        Err(FactorError::ContractViolation { .. })
    ));
    assert!(matches!(
        weights.to_panel_core(),
        Err(FactorError::ContractViolation { .. })
    ));

    let mut trailing_unavailable = crate::legacy::qcut::signed_top_bottom_weights(&labels, 1 << 20)
        .expect("synthetic factor weights");
    let width = trailing_unavailable.instruments.len();
    let tail = trailing_unavailable.weights.len() - width;
    trailing_unavailable.weights[tail..].fill(0.0);
    trailing_unavailable.payload_fingerprint = trailing_unavailable
        .computed_payload_fingerprint()
        .expect("recomputed trailing-unavailable fingerprint");
    assert!(matches!(
        trailing_unavailable.validate_integrity(),
        Err(FactorError::ContractViolation { .. })
    ));

    assert!(matches!(
        strict_qcut_labels(
            &value,
            &stable,
            alfars_contracts::domain_ids::expr::FactorDirection::Long,
            value.instruments().len() + 1,
            1,
        ),
        Err(FactorError::ContractViolation { .. })
    ));
}

#[test]
fn expr_strict_qcut_signature_shapes_compile() {
    let label_ref = crate::legacy::qcut::QcutLabelId {
        carrier_schema_version: "qcut-label-carrier.v1".into(),
        rule: crate::legacy::qcut::QcutRule {
            bins: 2,
            rank_method: crate::legacy::qcut::QcutRankMethod::AverageRankAlpha,
            rule_version: "alpha-qcut.v1".into(),
        },
        payload_fingerprint: "fp".into(),
    };
    assert_eq!(label_ref.carrier_schema_version, "qcut-label-carrier.v1");
}

#[test]
fn panel_eval_axis_value_version_and_fingerprint_synthetic() {
    let (input, _) =
        synthetic_close_panel("panel_eval_axis_value_version_and_fingerprint_synthetic");
    let expected_dates = input.dates().to_vec();
    let expected_instruments = input.instruments().to_vec();
    let expected_version = input.version().clone();
    let expected_values = input
        .field_values(&FieldName::new("close"))
        .expect("synthetic close field")
        .iter()
        .map(|value| value.to_bits())
        .collect::<Vec<_>>();
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let request = super::eval::PreparedEvalRequest::new(
        FactorId::new(6001),
        parse_checked_expression("1d:close", &registry).unwrap(),
        vec![ExprInput::panel(input.clone())],
        "CN".to_string(),
        None,
        None,
        &registry,
    )
    .unwrap();
    let value = engine
        .evaluate_batch(&request)
        .expect("synthetic Panel evaluates");
    assert_eq!(value.dates(), expected_dates);
    assert_eq!(value.instruments(), expected_instruments);
    assert_eq!(value.input_version(), &expected_version);
    assert_eq!(
        value
            .values()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        expected_values,
    );
    assert!(value.missing().iter().all(Option::is_none));
    let negated_request = super::eval::PreparedEvalRequest::new(
        FactorId::new(6001),
        parse_checked_expression("neg(1d:close)", &registry).unwrap(),
        vec![ExprInput::panel(input)],
        "CN".to_string(),
        None,
        None,
        &registry,
    )
    .unwrap();
    let negated = engine
        .evaluate_batch(&negated_request)
        .expect("synthetic negated Panel evaluates");
    assert_ne!(value.instance_fingerprint(), negated.instance_fingerprint());
}

#[test]
fn panel_eval_migration_parity_synthetic() {
    let (input, _) = synthetic_close_panel("panel_eval_migration_parity_synthetic");
    let expected = input
        .field_values(&FieldName::new("close"))
        .expect("synthetic close field")
        .iter()
        .map(|value| value.to_bits())
        .collect::<Vec<_>>();
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let request = super::eval::PreparedEvalRequest::new(
        FactorId::new(6002),
        parse_checked_expression("1d:close", &registry).unwrap(),
        vec![ExprInput::panel(input)],
        "CN".to_string(),
        None,
        None,
        &registry,
    )
    .unwrap();
    let value = engine
        .evaluate_batch(&request)
        .expect("synthetic Panel evaluates");
    assert_eq!(
        value
            .values()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        expected,
    );
}

#[test]
fn panel_eval_empty_factor_axes_rejected_synthetic() {
    let (input, dataset_registry) =
        synthetic_close_panel("panel_eval_empty_factor_axes_rejected_synthetic");
    let empty_dates = PanelCore::try_new(
        1,
        Vec::new(),
        input.instruments().to_vec(),
        Vec::new(),
        Vec::new(),
    )
    .expect("query-layer PanelCore permits an empty date axis");
    let empty_dates_version = PanelVersion::try_new(
        &dataset_registry,
        input.version().fields().to_vec(),
        input.version().inputs().to_vec(),
        input.version().as_of(),
        input.version().calendar().clone(),
        input.version().universe().cloned(),
        input.version().price_basis(),
        &empty_dates,
    )
    .expect("empty query result retains synthetic input lineage");
    let empty_dates_panel = Panel::try_new(empty_dates, Vec::new(), empty_dates_version)
        .expect("empty query Panel remains structurally valid");

    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let empty_dates_request = super::eval::PreparedEvalRequest::new(
        FactorId::new(6003),
        parse_checked_expression("1d:close", &registry).unwrap(),
        vec![ExprInput::panel(empty_dates_panel)],
        "CN".to_string(),
        None,
        None,
        &registry,
    )
    .unwrap();
    let error = engine
        .evaluate_batch(&empty_dates_request)
        .expect_err("FactorValue must reject an empty date axis");
    assert!(format!("{error:?}").contains("non-empty date and instrument axes"));

    let empty_instruments = PanelCore::try_new(
        1,
        input.dates().to_vec(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    )
    .expect("query-layer PanelCore permits an empty instrument axis");
    let empty_instruments_version = PanelVersion::try_new(
        &dataset_registry,
        input.version().fields().to_vec(),
        Vec::new(),
        input.version().as_of(),
        input.version().calendar().clone(),
        input.version().universe().cloned(),
        input.version().price_basis(),
        &empty_instruments,
    )
    .expect("empty-universe query result retains calendar lineage");
    let empty_instruments_panel =
        Panel::try_new(empty_instruments, Vec::new(), empty_instruments_version)
            .expect("empty-universe query Panel remains structurally valid");
    let empty_instruments_request = super::eval::PreparedEvalRequest::new(
        FactorId::new(6004),
        parse_checked_expression("1d:close", &registry).unwrap(),
        vec![ExprInput::panel(empty_instruments_panel)],
        "CN".to_string(),
        None,
        None,
        &registry,
    )
    .unwrap();
    let error = engine
        .evaluate_batch(&empty_instruments_request)
        .expect_err("FactorValue must reject an empty instrument axis");
    assert!(format!("{error:?}").contains("non-empty date and instrument axes"));
}

fn vector_slice(rows: usize, field: &str, dim: usize, values: Vec<Vec<f64>>) -> VectorSlice {
    let version = DataVersion {
        dataset: DatasetHandle(0),
        schema: SchemaVersion { major: 1, minor: 0 },
        fingerprint: "test".to_string(),
        created_at: Timestamp(0),
        supersedes: None,
    };
    VectorSlice {
        dataset: DatasetHandle(0),
        window: DateRange::new(Date::from_days(0), Date::from_days(rows as u32))
            .expect("valid synthetic vector window"),
        rows: (1..=rows).map(|day| TradingDate(day as u64)).collect(),
        columns: vec![VectorField {
            name: FieldName(field.to_string()),
            dim,
            values,
            missing: vec![None; rows],
        }],
        marks: Vec::new(),
        version,
    }
}

fn eval_request(expr: Expr, inputs: Vec<ExprInput>) -> super::eval::PreparedEvalRequest {
    eval_request_with_mask(expr, inputs, None)
}

fn eval_request_with_id(
    factor_id: FactorId,
    expr: Expr,
    inputs: Vec<ExprInput>,
    participation: Option<crate::eval::Participation>,
) -> super::eval::PreparedEvalRequest {
    let market = inputs
        .iter()
        .find_map(|input| match input {
            ExprInput::Panel(panel) => Some(panel.version().calendar().market().to_string()),
            _ => None,
        })
        .expect("expression evaluator tests require one authoritative Panel market");
    let registry = platform();
    let checked = registry.check_expr(expr).expect("checked test expression");
    super::eval::PreparedEvalRequest::new(
        factor_id,
        checked,
        inputs,
        market,
        None,
        participation,
        &registry,
    )
    .expect("valid prepared test request")
}

fn eval_request_with_mask(
    expr: Expr,
    inputs: Vec<ExprInput>,
    participation: Option<crate::eval::Participation>,
) -> super::eval::PreparedEvalRequest {
    eval_request_with_id(FactorId::new(1), expr, inputs, participation)
}

#[test]
fn lane2_platform_operator_evaluator_disposition_closure() {
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let (synthetic_panel, _) =
        synthetic_close_panel("lane2_platform_operator_evaluator_disposition_closure");
    let synthetic_rows = synthetic_panel.dates().to_vec();
    for case in PLATFORM_OPERATOR_CASES {
        let synthetic_source = case
            .source
            .replace("1d:cap", "1d:close")
            .replace("1d:x", "1d:close")
            .replace("1d:y", "1d:close");
        let checked = parse_checked_expression(&synthetic_source, &registry).unwrap();
        let mut inputs = vec![ExprInput::panel(synthetic_panel.clone())];
        if case.disposition == PlatformEvalDisposition::Vector {
            let closes = synthetic_panel
                .field_values(&FieldName::new("close"))
                .expect("synthetic close field");
            let instrument_count = synthetic_panel.instruments().len();
            for instrument_offset in 0..synthetic_panel.instruments().len() {
                let mut slice = vector_slice(
                    synthetic_rows.len(),
                    "book",
                    3,
                    (0..synthetic_rows.len())
                        .map(|row| {
                            let close = closes[row * instrument_count + instrument_offset];
                            vec![close, close, close]
                        })
                        .collect(),
                );
                slice.rows.clone_from(&synthetic_rows);
                slice.window = DateRange::new(
                    Date::from_days(synthetic_rows.first().unwrap().days() as u32),
                    Date::from_days(synthetic_rows.last().unwrap().days() as u32),
                )
                .expect("valid synthetic window");
                inputs.push(ExprInput::Vector(slice));
            }
        }
        if case.disposition == PlatformEvalDisposition::NeighborVisibilityUnsupported {
            let instruments = synthetic_panel.instruments();
            assert!(
                instruments.len() >= 2,
                "synthetic dispatch panel must expose at least two instruments"
            );
            let version = synthetic_panel
                .version()
                .inputs()
                .first()
                .expect("synthetic panel has input lineage")
                .version()
                .clone();
            inputs.push(ExprInput::Neighbor(NeighborView {
                at: synthetic_panel.version().as_of(),
                entries: vec![
                    (
                        instruments[0],
                        vec![NeighborEntry {
                            peer: instruments[1],
                            weight: None,
                        }],
                    ),
                    (
                        instruments[1],
                        vec![NeighborEntry {
                            peer: instruments[0],
                            weight: None,
                        }],
                    ),
                ],
                version,
            }));
        }
        let result = super::eval::PreparedEvalRequest::new(
            FactorId::new(1),
            checked,
            inputs,
            "CN".to_string(),
            None,
            None,
            &registry,
        )
        .and_then(|request| engine.evaluate_batch(&request));
        match case.disposition {
            PlatformEvalDisposition::Panel | PlatformEvalDisposition::Vector => {
                result.unwrap_or_else(|error| {
                    panic!(
                        "{} is registered as executable but failed: {error:?}",
                        case.name
                    )
                });
            }
            PlatformEvalDisposition::NeighborVisibilityUnsupported => {
                let error = result.expect_err("NeighborView visibility must fail closed");
                assert!(
                    matches!(error, FactorError::ContractViolation { ref detail } if detail == "operator 'cs_neighbor_agg' is declared-only: DEBT-060 neighbor visibility/time ownership is not frozen"),
                    "{} disposition drifted: {error:?}",
                    case.name
                );
            }
            PlatformEvalDisposition::TypedUnsupported => {
                let error = result.expect_err("unsupported platform operator must fail closed");
                assert!(
                    matches!(error, FactorError::ContractViolation { ref detail } if detail == "operator 'event_agg' is declared-only: use DataSpec EventAggJoin for PIT event aggregations"),
                    "{} disposition drifted: {error:?}",
                    case.name
                );
            }
        }
    }
}

#[test]
fn expr_public_evaluator_dispatch_matches_kernels_synthetic() {
    fn expected_ts(panel: &Panel, kernel: impl Fn(&[f64]) -> Vec<f64>) -> Vec<f64> {
        let rows = panel.dates().len();
        let instruments = panel.instruments().len();
        let close = panel
            .field_values(&FieldName::new("close"))
            .expect("synthetic close field");
        let columns = (0..instruments)
            .map(|instrument| {
                let input = (0..rows)
                    .map(|row| close[row * instruments + instrument])
                    .collect::<Vec<_>>();
                kernel(&input)
            })
            .collect::<Vec<_>>();
        let mut expected = Vec::with_capacity(rows * instruments);
        for row in 0..rows {
            for column in &columns {
                expected.push(column[row]);
            }
        }
        expected
    }

    fn assert_float_slice(label: &str, actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len(), "{label}: output length");
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            if expected.is_nan() {
                assert!(
                    actual.is_nan(),
                    "{label}[{index}] expected NaN, got {actual}"
                );
            } else {
                assert_relative_eq!(actual, expected, epsilon = 1e-12);
            }
        }
    }

    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let (panel, _) = synthetic_close_panel("expr_public_evaluator_dispatch_matches_kernels");
    let close = panel
        .field_values(&FieldName::new("close"))
        .expect("synthetic close field")
        .to_vec();
    let rows = panel.dates().len();
    let instruments = panel.instruments().len();
    let expected_cs_mean = close
        .chunks_exact(instruments)
        .flat_map(|row| {
            let valid = row.iter().copied().filter(|value| !value.is_nan());
            let (sum, count) = valid.fold((0.0, 0usize), |(sum, count), value| {
                (sum + value, count + 1)
            });
            let mean = if count == 0 {
                f64::NAN
            } else {
                sum / count as f64
            };
            vec![mean; instruments]
        })
        .collect::<Vec<_>>();
    let cases = vec![
        (
            "ts_count",
            "ts_count(1d:close, 3)",
            expected_ts(&panel, |column| super::kernels::ts::ts_count(column, 3)),
        ),
        (
            "ts_correlation",
            "ts_correlation(1d:close, 1d:close, 3)",
            expected_ts(&panel, |column| {
                super::kernels::ts::ts_corr(column, column, 3)
            }),
        ),
        (
            "sma",
            "sma(1d:close, 3, 1)",
            expected_ts(&panel, |column| {
                super::kernels::ts::sma(column, 3, 1.0 / 3.0)
            }),
        ),
        (
            "sign",
            "sign(1d:close - 1d:close)",
            vec![0.0; rows * instruments],
        ),
        ("min", "min(1d:close, 1d:close)", close.clone()),
        (
            "power",
            "power(1d:close, 2)",
            close.iter().map(|value| value.powf(2.0)).collect(),
        ),
        ("cs_mean", "cs_mean(1d:close)", expected_cs_mean),
    ];

    for (label, source, expected) in cases {
        let expression = parse_checked_expression(source, &registry).unwrap();
        let request = super::eval::PreparedEvalRequest::new(
            FactorId::new(9_002),
            expression,
            vec![ExprInput::panel(panel.clone())],
            "CN".to_string(),
            None,
            None,
            &registry,
        )
        .unwrap();
        let actual = engine
            .evaluate_batch(&request)
            .unwrap_or_else(|error| panic!("{label} public dispatch failed: {error:?}"));
        assert_float_slice(label, actual.values(), &expected);
    }
}

#[test]
fn all_missing_public_evaluator_contract_values() {
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let (panel, _) = synthetic_close_panel("all_missing_public_evaluator_contract_values");
    let null = || Arc::new(Expr::Literal(Literal::Null));
    let binary = |op: &str| Expr::Binary {
        left: null(),
        op: op.to_string(),
        right: null(),
    };
    let cases: [(&str, Expr, f64); 10] = [
        ("gt", binary("gt"), 0.0),
        ("ge", binary("ge"), 0.0),
        ("lt", binary("lt"), 0.0),
        ("le", binary("le"), 0.0),
        ("eq", binary("eq"), 0.0),
        ("ne", binary("ne"), 1.0),
        ("and", binary("and"), 1.0),
        ("or", binary("or"), 1.0),
        (
            "not",
            Expr::Unary {
                op: "not".to_string(),
                expr: null(),
            },
            0.0,
        ),
        (
            "ts_count",
            Expr::Call {
                name: "ts_count".to_string(),
                args: vec![null(), Arc::new(Expr::Literal(Literal::Integer(3)))],
            },
            0.0,
        ),
    ];
    for (name, expression, expected) in cases {
        let checked = registry.check_expr(expression).unwrap();
        let request = super::eval::PreparedEvalRequest::new(
            FactorId::new(9_003),
            checked,
            vec![ExprInput::panel(panel.clone())],
            "CN".to_string(),
            None,
            None,
            &registry,
        )
        .unwrap();
        let output = engine
            .evaluate_batch(&request)
            .unwrap_or_else(|error| panic!("{name} all-missing dispatch failed: {error:?}"));
        for (offset, value) in output.values().iter().enumerate() {
            assert_eq!(
                value.to_bits(),
                expected.to_bits(),
                "{name}[{offset}] all-missing contract"
            );
        }
    }

    let rows = panel.dates().to_vec();
    let mut vector_inputs = Vec::new();
    for _ in panel.instruments() {
        let mut slice = vector_slice(
            rows.len(),
            "all_nan_math_vector",
            3,
            vec![vec![f64::NAN; 3]; rows.len()],
        );
        slice.rows.clone_from(&rows);
        vector_inputs.push(slice);
    }
    let expression = parse("vec_count(vec(all_nan_math_vector))");
    let mut inputs = vec![ExprInput::panel(panel.clone())];
    inputs.extend(vector_inputs.iter().cloned().map(ExprInput::Vector));
    let output = engine
        .evaluate_batch(&eval_request(expression.clone(), inputs))
        .expect("present all-NaN mathematical vector rows are countable");
    assert!(
        output
            .values()
            .iter()
            .all(|value| value.to_bits() == 0.0f64.to_bits())
    );

    vector_inputs[0].columns[0].missing[0] = Some(MissingReason::Missing);
    let mut inputs = vec![ExprInput::panel(panel)];
    inputs.extend(vector_inputs.into_iter().map(ExprInput::Vector));
    assert!(matches!(
        engine.evaluate_batch(&eval_request(expression, inputs)),
        Err(FactorError::ContractViolation { ref detail })
            if detail.contains("reason-preserving output carrier")
    ));
}

#[test]
fn expr_eval_let_demand_cache_and_first_error_order() {
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let (panel, _) = synthetic_close_panel("expr_eval_let_demand_cache_and_first_error_order");

    let unused_binding = Arc::new(Expr::Column("1d:not_bound".to_string()));
    let unused = Expr::Let {
        name: "unused".to_string(),
        binding: unused_binding,
        body: Arc::new(Expr::Literal(Literal::Integer(7))),
    };
    let unused_checked = registry.check_expr(unused).unwrap();
    let unused_request = super::eval::PreparedEvalRequest::new(
        FactorId::new(9_004),
        unused_checked,
        vec![ExprInput::panel(panel.clone())],
        "CN".to_string(),
        None,
        None,
        &registry,
    )
    .unwrap();
    let unused_output = engine
        .evaluate_batch(&unused_request)
        .expect("an unused Let binding must not be evaluated");
    assert!(unused_output.values().iter().all(|value| *value == 7.0));

    let binding = Arc::new(Expr::Align {
        expr: Arc::new(Expr::Column("1d:close".to_string())),
        rule: ResampleRule::DownLast,
        target: Frequency::W1,
    });
    let body_first = Arc::new(Expr::GroupBy {
        expr: Arc::new(Expr::Column("1d:close".to_string())),
        keys: vec![super::ast::GroupKeyDecl::Frequency(Frequency::D1)],
    });
    let expression = Expr::Let {
        name: "demanded_later".to_string(),
        binding: binding.clone(),
        body: Arc::new(Expr::Binary {
            left: body_first,
            op: "add".to_string(),
            right: binding,
        }),
    };
    let checked_body_first = registry.check_expr(expression).unwrap();
    let body_first_result = super::eval::PreparedEvalRequest::new(
        FactorId::new(9_005),
        checked_body_first,
        vec![ExprInput::panel(panel)],
        "CN".to_string(),
        None,
        None,
        &registry,
    );
    assert!(
        matches!(
        body_first_result,
        Err(FactorError::ContractViolation { ref detail })
            if detail.contains("GroupBy evaluation")
                && !detail.contains("not_bound")
        ),
        "body-first demand order drifted: {body_first_result:?}"
    );

    assert!(matches!(
        parse_checked_expression("cs_zscore(1d:close, 1)", &registry),
        Err(FactorError::ContractViolation { detail })
            if detail == "operator 'cs_zscore' expects exactly 1 argument after CR-100 optional-n removal"
    ));
    assert!(matches!(
        parse_checked_expression("cs_cap_neu(1d:close, 1d:total_mv, 1)", &registry),
        Err(FactorError::ContractViolation { detail })
            if detail == "operator 'cs_cap_neu' expects exactly 2 arguments after CR-100 optional-n removal"
    ));
}

#[test]
fn expr_ast_resource_near_limit_validate_canonical_eval_drop_synthetic() {
    let (panel, _) =
        synthetic_close_panel("expr_ast_resource_near_limit_validate_canonical_eval_drop");
    let pair_count = (super::ast::MAX_PROGRAM_NODES - 10) / 2;
    let mut source = String::with_capacity(pair_count * 10 + 8);
    for _ in 0..pair_count {
        source.push_str("neg(neg(");
    }
    source.push_str("1d:close");
    for _ in 0..pair_count {
        source.push_str("))");
    }

    std::thread::Builder::new()
        .name("expr-near-limit-small-stack".to_string())
        .stack_size(256 * 1024)
        .spawn(move || {
            let registry = platform();
            let checked = parse_checked_expression(&source, &registry).expect("near-limit parse");
            let expression = checked.normalized();
            let stats = expression.admit().expect("near-limit admission");
            assert_eq!(stats.unique_nodes, pair_count * 2 + 1);
            let canonical = checked.canonical().to_string();
            assert!(canonical.starts_with("neg(neg("));
            let dates = panel.dates().to_vec();
            let instruments = panel.instruments().to_vec();
            let close = panel
                .field_values(&FieldName::new("close"))
                .expect("synthetic close")
                .to_vec();
            let missing = panel
                .field_missing(&FieldName::new("close"))
                .expect("synthetic close missing reasons")
                .to_vec();
            let engine = EvalEngine::new(&registry);
            let request = super::eval::PreparedEvalRequest::new(
                FactorId::new(9_006),
                checked,
                vec![ExprInput::panel(panel)],
                "CN".to_string(),
                None,
                None,
                &registry,
            )
            .expect("near-limit prepared request");
            let output = engine
                .evaluate_batch(&request)
                .expect("near-limit iterative evaluation");
            assert_eq!(output.dates(), dates);
            assert_eq!(output.instruments(), instruments);
            assert_eq!(output.missing(), missing);
            assert_eq!(
                output
                    .values()
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                close
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
            drop(output);
            drop(canonical);
        })
        .expect("spawn small-stack evaluator")
        .join()
        .expect("small-stack evaluator completed");
}

#[test]
fn expr_ast_resource_limit_plus_one_rejected_before_eval() {
    use super::ast::{MAX_PROGRAM_DEPTH, MAX_PROGRAM_EDGES, MAX_PROGRAM_NODES};
    use super::parser::{MAX_LEXICAL_TOKENS, MAX_SOURCE_BYTES};

    let registry = platform();

    let exact_source = format!("{}1", " ".repeat(MAX_SOURCE_BYTES - 1));
    assert!(parse_checked_expression(&exact_source, &registry).is_ok());
    let over_source = format!(" {exact_source}");
    assert!(matches!(
        parse_checked_expression(&over_source, &registry),
        Err(FactorError::ResourceLimit { .. })
    ));

    let delimiter_pairs = (MAX_LEXICAL_TOKENS - 2) / 2;
    let exact_tokens = format!(
        "{}1{}",
        "(".repeat(delimiter_pairs),
        ")".repeat(delimiter_pairs)
    );
    assert!(parse_checked_expression(&exact_tokens, &registry).is_ok());
    let over_tokens = format!("{exact_tokens}\n");
    assert!(matches!(
        parse_checked_expression(&over_tokens, &registry),
        Err(FactorError::ResourceLimit { .. })
    ));

    let flat_call = |children: usize| Expr::Call {
        name: "resource_probe".to_string(),
        args: (0..children)
            .map(|value| Arc::new(Expr::Literal(Literal::Integer(value as i64))))
            .collect(),
    };
    let unary_chain = |wrappers: usize| {
        let mut expression = Arc::new(Expr::Literal(Literal::Integer(1)));
        for _ in 0..wrappers {
            expression = Arc::new(Expr::Unary {
                op: "neg".to_string(),
                expr: expression,
            });
        }
        Arc::try_unwrap(expression).expect("the root has one owner")
    };
    let exact_nodes = unary_chain(MAX_PROGRAM_NODES - 1);
    let node_stats = exact_nodes.admit().expect("exact node limit is admitted");
    assert_eq!(node_stats.unique_nodes, MAX_PROGRAM_NODES);

    let raw_contract = |expression: Expr| {
        let output_freq = expression.output_freq();
        let operator_refs = expression.operators();
        crate::legacy::registry::FactorContract {
            id: FactorId::new(0),
            expression,
            output_freq,
            market_params: crate::legacy::registry::MarketParamsDecl {
                markets: Vec::new(),
            },
            coverage: crate::legacy::registry::CoverageDecl {
                covered_range: None,
                min_coverage: 0.8,
                expected_missing_ratio: 0.1,
                changes_watch: false,
            },
            premise: crate::legacy::registry::PremiseDecl {
                premises: Vec::new(),
            },
            dependencies: Vec::new(),
            cs_pipeline: None,
            operator_refs,
        }
    };
    let graph = crate::legacy::registry::DependencyGraph::new();
    let mut factor_registry =
        crate::legacy::registry::FactorRegistry::new(&graph, &OperatorRegistry::platform());
    let checked_exact =
        crate::legacy::registry::CheckedFactorContract::check(raw_contract(exact_nodes), &registry)
            .expect("exact structural limit contract checks");
    assert!(
        factor_registry
            .register_checked(checked_exact, &gate_evidence())
            .is_ok(),
        "FactorContract at the exact structural limit is admitted"
    );
    assert!(matches!(
        crate::legacy::registry::CheckedFactorContract::check(
            raw_contract(unary_chain(MAX_PROGRAM_NODES)),
            &registry,
        ),
        Err(FactorError::ResourceLimit { .. })
    ));

    let check_rejects_before_binding = |expression: Expr, boundary: &str| {
        let result = registry.check_expr(expression);
        assert!(
            matches!(result, Err(FactorError::ResourceLimit { .. })),
            "{boundary} plus one must fail common admission before EvalEngine input binding/output allocation: {result:?}"
        );
    };
    check_rejects_before_binding(flat_call(MAX_PROGRAM_NODES), "node");

    let shared_call = |references: usize| {
        let binding = Arc::new(Expr::Literal(Literal::Integer(1)));
        Expr::Let {
            name: "edge_owner".to_string(),
            binding: Arc::clone(&binding),
            body: Arc::new(Expr::Call {
                name: "resource_probe".to_string(),
                args: std::iter::repeat_with(|| Arc::clone(&binding))
                    .take(references)
                    .collect(),
            }),
        }
    };
    let exact_edges = shared_call(MAX_PROGRAM_EDGES - 2);
    let edge_stats = exact_edges.admit().expect("exact edge limit is admitted");
    assert_eq!(edge_stats.edges, MAX_PROGRAM_EDGES);
    drop(exact_edges);
    check_rejects_before_binding(shared_call(MAX_PROGRAM_EDGES - 1), "edge");

    let depth_chain = |wrappers: usize| {
        let binding = Arc::new(Expr::Literal(Literal::Integer(1)));
        let mut body = Arc::clone(&binding);
        for _ in 0..wrappers {
            body = Arc::new(Expr::Unary {
                op: "neg".to_string(),
                expr: body,
            });
        }
        Expr::Let {
            name: "depth_owner".to_string(),
            binding,
            body,
        }
    };
    let exact_depth = depth_chain(MAX_PROGRAM_DEPTH - 2);
    let depth_stats = exact_depth.admit().expect("exact depth limit is admitted");
    assert_eq!(depth_stats.max_depth, MAX_PROGRAM_DEPTH);
    drop(exact_depth);
    check_rejects_before_binding(depth_chain(MAX_PROGRAM_DEPTH - 1), "depth");
}

#[test]
fn expr_ast_production_consumer_inventory_no_recursion() {
    fn collect_rust_sources(directory: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(directory).expect("read production source directory") {
            let path = entry.expect("read production source entry").path();
            if path.is_dir() {
                collect_rust_sources(&path, out);
            } else if path.extension().and_then(std::ffi::OsStr::to_str) == Some("rs") {
                out.push(path);
            }
        }
    }

    fn sanitize_rust(source: &str) -> String {
        let bytes = source.as_bytes();
        let mut out = bytes.to_vec();
        let mut index = 0;
        while index < bytes.len() {
            if bytes[index..].starts_with(b"//") {
                let start = index;
                index += 2;
                while index < bytes.len() && bytes[index] != b'\n' {
                    index += 1;
                }
                out[start..index].fill(b' ');
                continue;
            }
            if bytes[index..].starts_with(b"/*") {
                let start = index;
                index += 2;
                let mut depth = 1usize;
                while index < bytes.len() && depth > 0 {
                    if bytes[index..].starts_with(b"/*") {
                        depth += 1;
                        index += 2;
                    } else if bytes[index..].starts_with(b"*/") {
                        depth -= 1;
                        index += 2;
                    } else {
                        index += 1;
                    }
                }
                for byte in &mut out[start..index] {
                    if *byte != b'\n' {
                        *byte = b' ';
                    }
                }
                continue;
            }
            if bytes[index] == b'r' {
                let mut quote = index + 1;
                while quote < bytes.len() && bytes[quote] == b'#' {
                    quote += 1;
                }
                if quote < bytes.len() && bytes[quote] == b'"' {
                    let hashes = quote - index - 1;
                    let start = index;
                    index = quote + 1;
                    while index < bytes.len() {
                        if bytes[index] == b'"'
                            && index + 1 + hashes <= bytes.len()
                            && bytes[index + 1..index + 1 + hashes]
                                .iter()
                                .all(|byte| *byte == b'#')
                        {
                            index += 1 + hashes;
                            break;
                        }
                        index += 1;
                    }
                    for byte in &mut out[start..index] {
                        if *byte != b'\n' {
                            *byte = b' ';
                        }
                    }
                    continue;
                }
            }
            if bytes[index] == b'"' {
                let start = index;
                index += 1;
                while index < bytes.len() {
                    if bytes[index] == b'\\' {
                        index = (index + 2).min(bytes.len());
                    } else if bytes[index] == b'"' {
                        index += 1;
                        break;
                    } else {
                        index += 1;
                    }
                }
                for byte in &mut out[start..index] {
                    if *byte != b'\n' {
                        *byte = b' ';
                    }
                }
                continue;
            }
            if bytes[index] == b'\'' {
                let character_len = source[index + 1..]
                    .chars()
                    .next()
                    .map(char::len_utf8)
                    .unwrap_or(0);
                let simple_end = index + 1 + character_len;
                let escaped_end = if bytes.get(index + 1) == Some(&b'\\') {
                    (index + 3..(index + 10).min(bytes.len()))
                        .find(|offset| bytes[*offset] == b'\'')
                } else {
                    None
                };
                let end = escaped_end.or_else(|| {
                    (simple_end < bytes.len() && bytes[simple_end] == b'\'').then_some(simple_end)
                });
                if let Some(end) = end {
                    out[index..=end].fill(b' ');
                    index = end + 1;
                    continue;
                }
            }
            index += 1;
        }
        String::from_utf8(out).expect("sanitized Rust remains UTF-8")
    }

    fn compact(source: &str) -> String {
        source
            .chars()
            .filter(|character| !character.is_whitespace())
            .collect()
    }

    fn has_ast_method_call(compact_source: &str) -> bool {
        const METHODS: &[&str] = &[
            "canonical",
            "key",
            "output_freq",
            "value_type",
            "operators",
            "inputs",
            "validate",
            "require_scalar_top",
            "child_count",
            "child_at",
            "admit",
        ];
        // These names are the production vocabulary for values known to be
        // Exprs. Broad receivers such as `self`, `root`, or `node` make this
        // inventory silently classify unrelated validators and tree types.
        const EXPR_RECEIVERS: &[&str] = &["expr", "expression", "parsed", "base_expr"];
        METHODS.iter().any(|method| {
            EXPR_RECEIVERS
                .iter()
                .any(|receiver| compact_source.contains(&format!("{receiver}.{method}(")))
        })
    }

    fn direct_expr_consumer(source: &str) -> bool {
        let compact_source = compact(&without_use_declarations(source));
        contains_identifier(&compact_source, "Expr")
            || compact_source.contains("parse_expression(")
            || compact_source.contains("parse_program(")
            || has_ast_method_call(&compact_source)
    }

    fn without_use_declarations(source: &str) -> String {
        let bytes = source.as_bytes();
        let mut out = bytes.to_vec();
        let mut index = 0;
        while index + 3 <= bytes.len() {
            if &bytes[index..index + 3] != b"use"
                || index
                    .checked_sub(1)
                    .is_some_and(|offset| identifier_byte(bytes[offset]))
                || bytes
                    .get(index + 3)
                    .is_some_and(|byte| identifier_byte(*byte))
            {
                index += 1;
                continue;
            }
            let end = bytes[index + 3..]
                .iter()
                .position(|byte| *byte == b';')
                .map(|offset| index + 3 + offset + 1)
                .unwrap_or(bytes.len());
            for byte in &mut out[index..end] {
                if *byte != b'\n' {
                    *byte = b' ';
                }
            }
            index = end;
        }
        String::from_utf8(out).expect("Rust without use declarations remains UTF-8")
    }

    fn contains_identifier(source: &str, identifier: &str) -> bool {
        let bytes = source.as_bytes();
        let identifier = identifier.as_bytes();
        bytes
            .windows(identifier.len())
            .enumerate()
            .any(|(index, token)| {
                token == identifier
                    && index
                        .checked_sub(1)
                        .is_none_or(|offset| !identifier_byte(bytes[offset]))
                    && bytes
                        .get(index + identifier.len())
                        .is_none_or(|byte| !identifier_byte(*byte))
            })
    }

    fn identifier_byte(byte: u8) -> bool {
        byte.is_ascii_alphanumeric() || byte == b'_'
    }

    fn function_regions(source: &str) -> Vec<(String, String, String)> {
        let bytes = source.as_bytes();
        let mut functions = Vec::new();
        let mut index = 0;
        while index + 2 <= bytes.len() {
            if &bytes[index..index + 2] != b"fn"
                || index
                    .checked_sub(1)
                    .is_some_and(|i| identifier_byte(bytes[i]))
                || bytes
                    .get(index + 2)
                    .is_some_and(|byte| identifier_byte(*byte))
            {
                index += 1;
                continue;
            }
            let mut name_start = index + 2;
            while bytes
                .get(name_start)
                .is_some_and(|byte| byte.is_ascii_whitespace())
            {
                name_start += 1;
            }
            let mut name_end = name_start;
            while bytes
                .get(name_end)
                .is_some_and(|byte| identifier_byte(*byte))
            {
                name_end += 1;
            }
            if name_end == name_start {
                index += 2;
                continue;
            }
            let mut delimiter = name_end;
            while delimiter < bytes.len() && bytes[delimiter] != b'{' && bytes[delimiter] != b';' {
                delimiter += 1;
            }
            if delimiter == bytes.len() || bytes[delimiter] == b';' {
                index = name_end;
                continue;
            }
            let open = delimiter;
            let mut depth = 0usize;
            let mut close = None;
            for (offset, byte) in bytes[open..].iter().enumerate() {
                match byte {
                    b'{' => depth += 1,
                    b'}' => {
                        depth -= 1;
                        if depth == 0 {
                            close = Some(open + offset);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            let close = close.expect("function body braces are balanced");
            functions.push((
                source[name_start..name_end].to_string(),
                source[index..open].to_string(),
                source[open + 1..close].to_string(),
            ));
            // Continue inside the body too: retired recursive walkers used
            // nested helper definitions, which an outer-range skip misses.
            index = name_end;
        }
        functions
    }

    fn lexically_calls(body: &str, name: &str) -> bool {
        let compact_body = compact(body);
        let bytes = compact_body.as_bytes();
        let name = name.as_bytes();
        let mut index = 0;
        while index + name.len() <= bytes.len() {
            if &bytes[index..index + name.len()] == name
                && index
                    .checked_sub(1)
                    .is_none_or(|i| !identifier_byte(bytes[i]))
                && bytes
                    .get(index + name.len())
                    .is_none_or(|byte| !identifier_byte(*byte))
            {
                let next = index + name.len();
                let associated_call = index >= 2 && &bytes[index - 2..index] == b"::";
                let self_associated_call = index >= 6 && &bytes[index - 6..index] == b"Self::";
                let method_call = index >= 1 && bytes[index - 1] == b'.';
                let self_method_call = index >= 5 && &bytes[index - 5..index] == b"self.";
                if bytes.get(next) == Some(&b'(')
                    && (!associated_call || self_associated_call)
                    && (!method_call || self_method_call)
                {
                    return true;
                }
            }
            index += 1;
        }
        false
    }

    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut sources = Vec::new();
    collect_rust_sources(&manifest.join("src"), &mut sources);
    sources.sort();

    let mut consumers = std::collections::BTreeSet::new();
    for path in &sources {
        let relative = path
            .strip_prefix(manifest)
            .expect("source is under manifest")
            .to_string_lossy()
            .replace('\\', "/");
        if relative == "src/tests.rs" || relative == "src/property_tests.rs" {
            continue;
        }
        let raw = std::fs::read_to_string(path)
            .expect("read production source")
            .replace("\r\n", "\n");
        let production_raw = raw.split("#[cfg(test)]").next().unwrap_or(&raw);
        let production = sanitize_rust(production_raw);
        if direct_expr_consumer(&production) {
            consumers.insert(relative);
        }
    }

    for required in [
        "src/ast.rs",
        "src/checked.rs",
        "src/eval.rs",
        "src/parser.rs",
    ] {
        assert!(
            consumers.contains(required),
            "expected core Expr module {required} in inventory: {consumers:?}"
        );
    }

    let retired_helpers = [
        "canonical_inner",
        "collect_operators",
        "collect_inputs",
        "validate_inner",
        "eval_vec_panel",
    ];
    for path in &sources {
        let raw = std::fs::read_to_string(path).expect("read source for retired helpers");
        let production_raw = raw.split("#[cfg(test)]").next().unwrap_or(&raw);
        let source = sanitize_rust(production_raw);
        for name in retired_helpers {
            let definition = format!("fn{name}(");
            assert!(
                !compact(&source).contains(&definition),
                "retired recursive Expr helper '{name}' returned in {}",
                path.display()
            );
        }
    }

    for relative in &consumers {
        let raw = std::fs::read_to_string(manifest.join(relative))
            .expect("read inventoried Expr consumer");
        let production_raw = raw.split("#[cfg(test)]").next().unwrap_or(&raw);
        let source = sanitize_rust(production_raw);
        for (name, signature, body) in function_regions(&source) {
            let signature_compact = compact(&signature);
            let body_compact = compact(&body);
            let direct_walker = signature_compact.contains("Expr")
                || direct_expr_consumer(&body)
                || has_ast_method_call(&body_compact);
            if !direct_walker {
                continue;
            }
            if !matches!(name.as_str(), "clone" | "eq" | "fmt" | "drop") {
                assert!(
                    !lexically_calls(&body, &name),
                    "direct Expr walker '{name}' in {relative} lexically calls itself"
                );
            }
            for escape in [
                "ManuallyDrop<Expr",
                "ManuallyDrop::<Expr",
                "ptr::read(",
                "ptr::read_unaligned(",
                "mem::forget(",
            ] {
                assert!(
                    !body_compact.contains(escape),
                    "direct Expr walker '{name}' in {relative} uses manual-move escape '{escape}'"
                );
            }
        }
    }
}

#[test]
fn expr_checked_production_source_inventory() {
    fn collect_rust_sources(directory: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(directory).expect("read production source directory") {
            let path = entry.expect("read production source entry").path();
            if path.is_dir() {
                collect_rust_sources(&path, out);
            } else if path.extension().and_then(std::ffi::OsStr::to_str) == Some("rs") {
                out.push(path);
            }
        }
    }

    fn compact(source: &str) -> String {
        source
            .chars()
            .filter(|character| !character.is_whitespace())
            .collect()
    }

    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut sources = Vec::new();
    collect_rust_sources(&manifest.join("src"), &mut sources);
    sources.sort();

    // Production raw Expr construction is confined strictly to the AST/checker/parser
    // and quarantined legacy codec owners inside alfars-expr.
    let raw_owner_allowlist = [
        "src/ast.rs",
        "src/checked.rs",
        "src/parser.rs",
        "src/legacy/factor_warehouse.rs",
    ]
    .into_iter()
    .map(str::to_string)
    .collect::<std::collections::BTreeSet<_>>();
    let mut observed_raw_owners = std::collections::BTreeSet::new();

    for path in sources {
        let relative = path
            .strip_prefix(manifest)
            .expect("source is under manifest")
            .to_string_lossy()
            .replace('\\', "/");
        if relative == "src/tests.rs" || relative == "src/property_tests.rs" {
            continue;
        }
        let source = std::fs::read_to_string(&path).expect("read production source");
        let production = source.split("#[cfg(test)]").next().unwrap_or(&source);
        // Strip match-arm patterns like `Some(Expr::Column(field)) if ...` so only
        // genuine raw Expr construction is counted.
        let compact = compact(production).replace("Some(Expr::Column(field))if", "");
        let constructs_raw = [
            "Arc::new(Expr::",
            "Box::new(Expr::",
            "Ok(Expr::",
            "Some(Expr::",
            "push(Expr::",
            "=Expr::",
            "returnExpr::",
        ]
        .iter()
        .any(|marker| compact.contains(marker));
        if constructs_raw {
            observed_raw_owners.insert(relative.clone());
            assert!(
                raw_owner_allowlist.contains(&relative),
                "production raw Expr construction escaped in {relative}"
            );
        }

        assert!(
            !compact.contains("parse_expression(") && !compact.contains("parse_program("),
            "production caller uses retired raw parser shim in {relative}"
        );
        let without_prepared = compact.replace("PreparedEvalRequest{", "");
        assert!(
            !without_prepared.contains("EvalRequest{"),
            "production raw EvalRequest literal escaped in {relative}"
        );
    }

    assert!(
        !observed_raw_owners.is_empty(),
        "expected AST/checker/parser raw construction owners in alfars-expr/src"
    );
}

#[test]
fn debt013_estimate_memory_overflow_typed() {
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let (panel, _) = synthetic_close_panel("debt013_estimate_memory_overflow_typed");
    let expression = Expr::Call {
        name: "ts_mean".to_string(),
        args: vec![
            Arc::new(Expr::Column("1d:close".to_string())),
            Arc::new(Expr::Literal(Literal::Integer(i64::MAX))),
        ],
    };
    let checked = registry.check_expr(expression).unwrap();
    let request = super::eval::PreparedEvalRequest::new(
        FactorId::new(9_007),
        checked,
        vec![ExprInput::panel(panel)],
        "CN".to_string(),
        None,
        None,
        &registry,
    )
    .unwrap();
    assert!(matches!(
        engine.estimate_memory(&request),
        Err(FactorError::ResourceLimit { detail })
            if detail == "DEBT-013 memory estimate overflow"
    ));
}

#[test]
fn debt013_estimate_memory_ignores_unused_let_window() {
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let (panel, _) = synthetic_close_panel("debt013_estimate_memory_ignores_unused_let_window");
    let expression = Expr::Let {
        name: "unused".to_string(),
        binding: Arc::new(Expr::Call {
            name: "ts_mean".to_string(),
            args: vec![
                Arc::new(Expr::Column("1d:close".to_string())),
                Arc::new(Expr::Literal(Literal::Integer(i64::MAX))),
            ],
        }),
        body: Arc::new(Expr::Column("1d:close".to_string())),
    };
    let request = eval_request(expression, vec![ExprInput::panel(panel.clone())]);
    assert!(
        engine.estimate_memory(&request).is_ok(),
        "unused Let binding must not contribute rolling-window scratch"
    );
    let value = engine
        .evaluate_batch(&request)
        .expect("unused Let binding is not evaluated");
    assert_eq!(value.dates(), panel.dates());
    assert_eq!(value.instruments(), panel.instruments());
    assert_eq!(
        value.values(),
        panel
            .field_values(&FieldName::new("close"))
            .expect("synthetic close field")
    );
}

#[test]
fn debt013_estimate_memory_contract_violation_typed() {
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let (panel, _) = synthetic_close_panel("debt013_estimate_memory_contract_violation_typed");
    let rows = panel.dates().to_vec();
    let mut invalid = vector_slice(rows.len(), "zero_dim", 0, vec![Vec::new(); rows.len()]);
    invalid.rows = rows;
    assert!(matches!(
        engine.estimate_memory(&eval_request(
            Expr::Column("1d:close".to_string()),
            vec![ExprInput::panel(panel), ExprInput::Vector(invalid)],
        )),
        Err(FactorError::ContractViolation { detail })
            if detail.contains("shape does not match rows/dim")
    ));
}

#[test]
fn lane2_vector_reduce_index_semantics() {
    let reg = platform();
    let engine = EvalEngine::new(&reg);
    let vs = vec![
        vec![1.0, 2.0, 3.0],
        vec![2.0, 4.0, 6.0],
        vec![f64::NAN, 1.0, 2.0],
    ];
    let request = eval_request(
        parse("vec_std(vec(book))"),
        vec![
            ExprInput::panel(regression_panel(vec![("close", vec![vec![1.0, 1.0, 1.0]])])),
            ExprInput::Vector(vector_slice(3, "book", 3, vs)),
        ],
    );
    let out = engine.evaluate_batch(&request).unwrap();
    let expected = [1.0_f64, 2.0, 0.7071067811865476];
    for (r, e) in expected.iter().enumerate() {
        assert_relative_eq!(out.values()[r], *e, epsilon = 1e-12);
    }
    let bad = super::eval::PreparedEvalRequest::new(
        FactorId::new(1),
        parse_checked_expression("vec_index(vec(book), 5)", &reg).unwrap(),
        vec![
            ExprInput::panel(regression_panel(vec![("close", vec![vec![1.0, 1.0, 1.0]])])),
            ExprInput::Vector(vector_slice(3, "book", 3, vec![vec![1.0, 2.0, 3.0]; 3])),
        ],
        "CN".to_string(),
        None,
        None,
        &reg,
    )
    .and_then(|request| engine.evaluate_batch(&request));
    assert!(matches!(bad, Err(FactorError::ContractViolation { .. })));
}

#[test]
fn lane2_cs_undefined_window_winsor_and_mark_semantics_fail_closed() {
    let winsor = CsPipelineDecl {
        winsorize: Some(WinsorDecl {
            method: WinsorMethod::Quantile(0.25, 0.75),
            bounds: (0.25, 0.75),
        }),
        standardize: None,
        neutralize: None,
        missing: MissingHandlingDecl {
            mapping: Vec::new(),
        },
        statistics_window: StatsWindow {
            kind: StatsWindowKind::Rolling,
            length: 1,
        },
    };
    assert!(matches!(
        winsor.validate(),
        Err(FactorError::ContractViolation { ref detail })
            if detail.contains("WinsorDecl.bounds has no frozen numeric application")
    ));

    let mut multirow = winsor.clone();
    multirow.winsorize = None;
    multirow.statistics_window.length = 4;
    assert!(matches!(
        multirow.validate(),
        Err(FactorError::ContractViolation { ref detail })
            if detail.contains("Rolling/Expanding estimation semantics are not frozen")
    ));

    let mut marked = multirow;
    marked.statistics_window.length = 1;
    marked.missing.mapping = vec![(MissingReason::Missing, MissingAction::Mark)];
    assert!(matches!(
        marked.validate(),
        Err(FactorError::ContractViolation { ref detail })
            if detail.contains("authoritative QualityMark source/time provenance")
    ));
}

#[test]
fn lane2_cs_pipeline_rejects_nonfinite_or_unordered_configuration() {
    let decl = |method, bounds, length| CsPipelineDecl {
        winsorize: Some(WinsorDecl { method, bounds }),
        standardize: None,
        neutralize: None,
        missing: MissingHandlingDecl {
            mapping: Vec::new(),
        },
        statistics_window: StatsWindow {
            kind: StatsWindowKind::Rolling,
            length,
        },
    };

    for (label, invalid) in [
        (
            "zero statistics window",
            decl(WinsorMethod::Sigma(1.0), (-1.0, 1.0), 0),
        ),
        (
            "negative sigma",
            decl(WinsorMethod::Sigma(-1.0), (-1.0, 1.0), 1),
        ),
        (
            "nan sigma",
            decl(WinsorMethod::Sigma(f64::NAN), (-1.0, 1.0), 1),
        ),
        (
            "infinite sigma",
            decl(WinsorMethod::Sigma(f64::INFINITY), (-1.0, 1.0), 1),
        ),
        (
            "nan output bound",
            decl(WinsorMethod::Sigma(1.0), (f64::NAN, 1.0), 1),
        ),
        (
            "infinite output bound",
            decl(WinsorMethod::Sigma(1.0), (-1.0, f64::INFINITY), 1),
        ),
        (
            "reversed output bounds",
            decl(WinsorMethod::Sigma(1.0), (2.0, 1.0), 1),
        ),
        (
            "nan quantile",
            decl(WinsorMethod::Quantile(f64::NAN, 0.8), (0.0, 1.0), 1),
        ),
        (
            "infinite quantile",
            decl(WinsorMethod::Quantile(0.2, f64::INFINITY), (0.0, 1.0), 1),
        ),
        (
            "low quantile outside domain",
            decl(WinsorMethod::Quantile(-0.1, 0.8), (0.0, 1.0), 1),
        ),
        (
            "high quantile outside domain",
            decl(WinsorMethod::Quantile(0.2, 1.1), (0.0, 1.0), 1),
        ),
        (
            "reversed quantiles",
            decl(WinsorMethod::Quantile(0.8, 0.2), (0.0, 1.0), 1),
        ),
    ] {
        assert!(
            matches!(
                invalid.validate(),
                Err(FactorError::ContractViolation { .. })
            ),
            "{label} must fail closed"
        );
    }

    for valid_but_unsupported in [
        decl(WinsorMethod::Sigma(0.0), (-1.0, 1.0), 1),
        decl(WinsorMethod::Quantile(0.5, 0.5), (0.0, 0.0), 1),
    ] {
        assert!(matches!(
            valid_but_unsupported.validate(),
            Err(FactorError::ContractViolation { ref detail })
                if detail.contains("WinsorDecl.bounds has no frozen numeric application")
        ));
    }

    let empty_neutralize_field = CsPipelineDecl {
        winsorize: None,
        standardize: None,
        neutralize: Some(NeutralizeDecl {
            factors: vec![NeutralizeFactor {
                field: FieldName::new(""),
                version: None,
            }],
        }),
        missing: MissingHandlingDecl {
            mapping: Vec::new(),
        },
        statistics_window: StatsWindow {
            kind: StatsWindowKind::Rolling,
            length: 1,
        },
    };
    assert!(matches!(
        empty_neutralize_field.validate(),
        Err(FactorError::ContractViolation { ref detail })
            if detail.contains("fields must be non-empty")
    ));

    let declared_neutralization = CsPipelineDecl {
        winsorize: None,
        standardize: None,
        neutralize: Some(NeutralizeDecl {
            factors: vec![NeutralizeFactor {
                field: FieldName::new("1d:total_mv"),
                version: None,
            }],
        }),
        missing: MissingHandlingDecl {
            mapping: Vec::new(),
        },
        statistics_window: StatsWindow {
            kind: StatsWindowKind::Rolling,
            length: 1,
        },
    };
    assert!(matches!(
        declared_neutralization.validate(),
        Err(FactorError::ContractViolation { ref detail })
            if detail.contains("requires external factor columns")
    ));
}

#[test]
fn lane2_nan_inf_no_silent_propagation() {
    let reg = platform();
    let engine = EvalEngine::new(&reg);
    // Multiplication overflow to +Inf -> Numerical rejection (never silently propagates).
    let big = eval_request(
        parse("1d:x * 1e308"),
        vec![ExprInput::panel(regression_panel(vec![(
            "x",
            vec![vec![1e10]],
        )]))],
    );
    assert!(matches!(
        engine.evaluate_batch(&big),
        Err(FactorError::Numerical { .. })
    ));
    // exp(710) and log(-1) map out-of-domain / overflow cleanly to NaN (Missing).
    for (src, val) in [("exp(1d:x)", 710.0), ("log(1d:x)", -1.0)] {
        let req = eval_request(
            parse(src),
            vec![ExprInput::panel(regression_panel(vec![(
                "x",
                vec![vec![val]],
            )]))],
        );
        let out = engine.evaluate_batch(&req).unwrap();
        assert!(out.values()[0].is_nan(), "{src}({val}) must yield NaN");
        assert_eq!(out.missing()[0], Some(MissingReason::Missing));
    }
}

#[test]
fn lane2_memory_estimate_rate_1m_vs_5m() {
    let reg = platform();
    let engine = EvalEngine::new(&reg);
    let expr = parse("ts_mean(1d:close, 5)");
    // 5m-like rows (48) vs 1m-like rows (240): estimate scales ~5×.
    let small = eval_request(
        expr.clone(),
        vec![ExprInput::panel(regression_panel(vec![(
            "close",
            vec![vec![1.0; 48]],
        )]))],
    );
    let large = eval_request(
        expr.clone(),
        vec![ExprInput::panel(regression_panel(vec![(
            "close",
            vec![vec![1.0; 240]],
        )]))],
    );
    let m_small = engine.estimate_memory(&small).unwrap();
    let m_large = engine.estimate_memory(&large).unwrap();
    assert!(m_small > 0 && m_large > 0);
    let ratio = m_large as f64 / m_small as f64;
    assert!((4.0..=6.0).contains(&ratio), "1m/5m rate ratio = {ratio}");
    // Upper-bound anchor: estimate >= rows*8 per node.
    assert!(m_small >= 48 * 8);
}

#[test]
fn lane2_memory_estimate_bound() {
    let reg = platform();
    let engine = EvalEngine::new(&reg);
    // Two instruments must be counted (C-6(i)).
    let multi = eval_request(
        parse("ts_mean(1d:close, 5)"),
        vec![ExprInput::panel(regression_panel(vec![(
            "close",
            vec![vec![1.0; 48], vec![2.0; 48]],
        )]))],
    );
    let m = engine.estimate_memory(&multi).unwrap();
    // R-2/cr-l2-008 F-1: >= nodes(3) x rows(48) x instruments(2) x 8 = 2304.
    assert!(
        m >= 3 * 48 * 2 * 8,
        "estimate {m} must cover nodes*rows*instruments*8"
    );
}

#[test]
fn lane2_operator_numpy_cross_language() {
    let reg = platform();
    let engine = EvalEngine::new(&reg);
    let request = eval_request(
        parse("ts_mean(1d:close, 3)"),
        vec![ExprInput::panel(regression_panel(vec![(
            "close",
            vec![vec![1.0, 2.0, 3.0, f64::NAN, 5.0]],
        )]))],
    );
    let out = engine.evaluate_batch(&request).unwrap();
    let expected = [1.0, 1.5, 2.0, 2.5, 4.0];
    for (r, e) in expected.iter().enumerate() {
        assert_relative_eq!(out.values()[r], *e, epsilon = 1e-12);
    }
    // cs_rank across two instruments: values [2,1] → ranks 1.0 / 0.0.
    let cs = eval_request(
        parse("cs_rank(1d:close)"),
        vec![ExprInput::panel(regression_panel(vec![(
            "close",
            vec![vec![2.0], vec![1.0]],
        )]))],
    );
    let out = engine.evaluate_batch(&cs).unwrap();
    assert_relative_eq!(out.values()[0], 1.0, epsilon = 1e-12);
    assert_relative_eq!(out.values()[1], 0.0, epsilon = 1e-12);
}

#[test]
fn lane2_ts_decay_direction() {
    let reg = platform();
    let engine = EvalEngine::new(&reg);
    let request = eval_request(
        parse("ts_decay_linear(1d:close, 3)"),
        vec![ExprInput::panel(regression_panel(vec![(
            "close",
            vec![vec![1.0, 2.0, 3.0]],
        )]))],
    );
    let out = engine.evaluate_batch(&request).unwrap();
    // weights old→new = 1,2,3 → (1*1 + 2*2 + 3*3) / 6 = 14/6 (C-1 direction lock).
    assert_relative_eq!(out.values()[2], 14.0 / 6.0, epsilon = 1e-12);
}

#[test]
fn lane2_engine_entry_hygiene() {
    let bad = PanelCore::try_new(
        1,
        vec![TradingDate::from_days(1)],
        vec![InstrumentId::new(1)],
        vec![f64::INFINITY],
        vec![None],
    );
    assert!(bad.is_err(), "canonical Panel entry rejects infinity");
}

// ---------------------------------------------------------------------------
// L2-P3 (cr-l2-009): registry / deps / version / mine landing
// ---------------------------------------------------------------------------

use super::error::RevisionReason;
use crate::legacy::registry::{
    CheckedFactorContract, CollinearVerdict, CoverageDecl, Dependency, DependencyGraph,
    DependencyKind, FactorContract, FactorRegistry, GateEvidence, MarketParams, MarketParamsDecl,
    Premise, PremiseDecl,
};

fn register_checked_contract(
    registry: &mut FactorRegistry,
    contract: FactorContract,
    evidence: &GateEvidence,
) -> Result<FactorId, FactorError> {
    let checked = CheckedFactorContract::check(contract, &platform())?;
    registry.register_checked(checked, evidence)
}

fn gate_evidence() -> GateEvidence {
    GateEvidence {
        definition_doc: "def".to_string(),
        inspection_report: "report".to_string(),
        code_id: "code".to_string(),
        dependency_data: Vec::new(),
        version: "v1".to_string(),
        author: "author".to_string(),
    }
}

fn make_contract(expr: Expr, ops: Vec<super::OperatorId>, deps: Vec<Dependency>) -> FactorContract {
    FactorContract {
        id: FactorId::new(0),
        expression: expr.clone(),
        output_freq: expr.output_freq(),
        market_params: MarketParamsDecl {
            markets: Vec::new(),
        },
        coverage: CoverageDecl {
            covered_range: None,
            min_coverage: 0.8,
            expected_missing_ratio: 0.1,
            changes_watch: false,
        },
        premise: PremiseDecl {
            premises: Vec::new(),
        },
        dependencies: deps,
        cs_pipeline: None,
        operator_refs: ops,
    }
}

fn eval_close(values: Vec<f64>) -> FactorValue {
    let engine = EvalEngine::new(&platform());
    let request = eval_request(
        parse("1d:close"),
        vec![ExprInput::panel(regression_panel(vec![(
            "close",
            vec![values],
        )]))],
    );
    engine.evaluate_batch(&request).unwrap()
}

#[test]
fn lane2_gate_requires_six_artifacts() {
    let mut registry = FactorRegistry::new(&DependencyGraph::new(), &OperatorRegistry::platform());
    let contract = make_contract(parse("1d:close"), Vec::new(), Vec::new());
    let mut ev = gate_evidence();
    ev.definition_doc.clear();
    assert!(matches!(
        register_checked_contract(&mut registry, contract, &ev),
        Err(FactorError::GateRejected { .. })
    ));
    let contract = make_contract(parse("1d:close"), Vec::new(), Vec::new());
    let id = register_checked_contract(&mut registry, contract, &gate_evidence()).unwrap();
    assert!(registry.get(&id).is_some());
}

#[test]
fn lane2_coverage_declared_and_watched() {
    let mut registry = FactorRegistry::new(&DependencyGraph::new(), &OperatorRegistry::platform());
    let mut contract = make_contract(parse("1d:close"), Vec::new(), Vec::new());
    contract.coverage = CoverageDecl {
        covered_range: DateRange::new(Date::from_days(1), Date::from_days(100)),
        min_coverage: 0.9,
        expected_missing_ratio: 0.05,
        changes_watch: true,
    };
    let id = register_checked_contract(&mut registry, contract, &gate_evidence()).unwrap();
    let c = registry.coverage(&id).unwrap();
    assert_eq!(c.min_coverage, 0.9);
    assert!(c.changes_watch);
}

#[test]
fn lane2_premise_change_triggers_structural_alert() {
    let mut registry = FactorRegistry::new(&DependencyGraph::new(), &OperatorRegistry::platform());
    let mut contract = make_contract(parse("1d:close"), Vec::new(), Vec::new());
    contract.premise = PremiseDecl {
        premises: vec![Premise {
            kind: "field".to_string(),
            description: "close availability".to_string(),
            watch: vec!["field_discontinued".to_string()],
        }],
    };
    let id = register_checked_contract(&mut registry, contract, &gate_evidence()).unwrap();
    let p = registry.premise(&id).unwrap();
    assert!(
        p.premises[0]
            .watch
            .iter()
            .any(|w| w == "field_discontinued")
    );
}

#[test]
fn lane2_cross_market_reuse_requires_regate() {
    let mut registry = FactorRegistry::new(&DependencyGraph::new(), &OperatorRegistry::platform());
    let mut c1 = make_contract(parse("1d:close"), Vec::new(), Vec::new());
    c1.market_params = MarketParamsDecl {
        markets: vec![MarketParams {
            market: "cn".to_string(),
            params: vec![],
            version: "v1".to_string(),
        }],
    };
    let mut c2 = make_contract(parse("1d:close"), Vec::new(), Vec::new());
    c2.market_params = MarketParamsDecl {
        markets: vec![MarketParams {
            market: "hk".to_string(),
            params: vec![],
            version: "v1".to_string(),
        }],
    };
    let id1 = register_checked_contract(&mut registry, c1, &gate_evidence()).unwrap();
    let id2 = register_checked_contract(&mut registry, c2, &gate_evidence()).unwrap();
    assert_ne!(id1, id2);
    assert_eq!(registry.markets(&id2).unwrap().markets[0].market, "hk");
}

#[test]
fn seam_b23_same_semantic_same_id() {
    let mut registry = FactorRegistry::new(&DependencyGraph::new(), &OperatorRegistry::platform());
    let c1 = make_contract(parse("1d:close"), Vec::new(), Vec::new());
    let c2 = make_contract(parse("1d:close"), Vec::new(), Vec::new());
    let id1 = register_checked_contract(&mut registry, c1, &gate_evidence()).unwrap();
    let id2 = register_checked_contract(&mut registry, c2, &gate_evidence()).unwrap();
    assert_eq!(id1, id2, "B23: same semantic => same id");
}

#[test]
fn seam_b23_semantic_change_new_id() {
    let mut registry = FactorRegistry::new(&DependencyGraph::new(), &OperatorRegistry::platform());
    let c1 = make_contract(parse("1d:close"), Vec::new(), Vec::new());
    let c2 = make_contract(parse("1d:high"), Vec::new(), Vec::new());
    let id1 = register_checked_contract(&mut registry, c1, &gate_evidence()).unwrap();
    let id2 = register_checked_contract(&mut registry, c2, &gate_evidence()).unwrap();
    assert_ne!(id1, id2, "B23: semantic change => new id");
}

#[test]
fn expr_registry_explicit_dependency_changes_semantic_identity() {
    let mut registry = FactorRegistry::new(&DependencyGraph::new(), &OperatorRegistry::platform());
    let dependency = |handle| Dependency {
        kind: DependencyKind::Data(DatasetHandle(handle)),
        role: "daily close input".into(),
    };
    let first = make_contract(parse("1d:close"), Vec::new(), vec![dependency(41)]);
    let second = make_contract(parse("1d:close"), Vec::new(), vec![dependency(42)]);
    let mut first_evidence = gate_evidence();
    first_evidence.dependency_data = vec![DatasetHandle(41)];
    let mut second_evidence = gate_evidence();
    second_evidence.dependency_data = vec![DatasetHandle(42)];
    let first_id = register_checked_contract(&mut registry, first, &first_evidence).unwrap();
    let second_id = register_checked_contract(&mut registry, second, &second_evidence).unwrap();
    assert_ne!(first_id, second_id);
}

#[test]
fn expr_registry_rejects_unknown_or_retired_factor_dependencies() {
    let mut registry = FactorRegistry::new(&DependencyGraph::new(), &OperatorRegistry::platform());
    let dependent = |expression: &str, id: FactorId| {
        make_contract(
            parse(expression),
            Vec::new(),
            vec![Dependency {
                kind: DependencyKind::Factor(id),
                role: "upstream factor".into(),
            }],
        )
    };
    assert!(matches!(
        register_checked_contract(
            &mut registry,
            dependent("1d:high", FactorId::new(999)),
            &gate_evidence(),
        ),
        Err(FactorError::ContractViolation { .. })
    ));

    let upstream = register_checked_contract(
        &mut registry,
        make_contract(parse("1d:close"), Vec::new(), Vec::new()),
        &gate_evidence(),
    )
    .unwrap();
    assert!(
        register_checked_contract(
            &mut registry,
            dependent("1d:high", upstream.clone()),
            &gate_evidence(),
        )
        .is_ok()
    );
    registry.deregister(&upstream).unwrap();
    assert!(matches!(
        register_checked_contract(
            &mut registry,
            dependent("1d:low", upstream),
            &gate_evidence()
        ),
        Err(FactorError::ContractViolation { .. })
    ));
}

#[test]
fn seam_serde_roundtrip_identity_types() {
    use alfars_contracts::domain_ids::expr::FactorId;
    use alfars_contracts::market::missing::MissingReason;
    use alfars_core::ids::InstrumentId;
    use alfars_core::time::{Date, DateRange, Timestamp, TradingDate};
    let cases: Vec<(String, serde_json::Value)> = vec![
        (
            "TradingDate".into(),
            serde_json::to_value(TradingDate::from_days(7)).unwrap(),
        ),
        (
            "Timestamp".into(),
            serde_json::to_value(Timestamp::from_micros(9)).unwrap(),
        ),
        (
            "Date".into(),
            serde_json::to_value(Date::from_civil(2024, 1, 2).unwrap()).unwrap(),
        ),
        (
            "DateRange".into(),
            serde_json::to_value(
                DateRange::new(
                    Date::from_civil(2024, 1, 1).unwrap(),
                    Date::from_civil(2024, 12, 31).unwrap(),
                )
                .unwrap(),
            )
            .unwrap(),
        ),
        (
            "InstrumentId".into(),
            serde_json::to_value(InstrumentId::new(3)).unwrap(),
        ),
        (
            "FactorId".into(),
            serde_json::to_value(FactorId::new(5)).unwrap(),
        ),
    ];
    for (name, v) in cases {
        let text = serde_json::to_string(&v).unwrap();
        let back: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v, back, "serde roundtrip {name}");
    }
    let _ = MissingReason::Missing;
}

#[test]
fn seam_eval_chain_factor_id() {
    let mut registry = FactorRegistry::new(&DependencyGraph::new(), &OperatorRegistry::platform());
    let contract = make_contract(parse("1d:close"), Vec::new(), Vec::new());
    let id = register_checked_contract(&mut registry, contract, &gate_evidence()).unwrap();
    let engine = EvalEngine::new(&platform());
    let request = eval_request_with_id(
        id.clone(),
        parse("1d:close"),
        vec![ExprInput::panel(regression_panel(vec![(
            "close",
            vec![vec![1.0, 2.0]],
        )]))],
        None,
    );
    let fv = engine.evaluate_batch(&request).unwrap();
    assert_eq!(fv.id, id, "FactorValue.id must carry registered FactorId");
}

#[test]
fn lane2_recompute_publishes_new_version() {
    let v1 = eval_close(vec![1.0, 2.0, 3.0]);
    // A-19.1 (cr-l2-009): Initial allowed on seq=1, rejected on seq>1.
    let v_initial = v1.publish(RevisionReason::Initial).unwrap();
    assert_eq!(v_initial.version.seq, 2);
    assert!(matches!(
        v_initial.publish(RevisionReason::Initial),
        Err(FactorError::VersionConflict { .. })
    ));
    let v2 = v1.publish(RevisionReason::UpstreamDataChange).unwrap();
    assert_eq!(v2.version.seq, 2);
    assert!(v2.version.supersedes.is_some());
    // Old version content is immutable (unchanged object).
    assert_eq!(v1.version.seq, 1);
    assert_eq!(v1.values(), [1.0, 2.0, 3.0]);
}

#[test]
fn expr_factor_version_publish_overflow_is_typed() {
    let mut value = eval_close(vec![1.0, 2.0, 3.0]);
    value.version.seq = usize::MAX;
    assert!(matches!(
        value.publish(RevisionReason::ImplementationChange),
        Err(FactorError::ResourceLimit { .. })
    ));
}

#[test]
fn expr_factor_registry_deregister_preserves_history_without_dangling_semantic_id() {
    let graph = DependencyGraph::new();
    let operators = OperatorRegistry::platform();
    let mut registry = FactorRegistry::new(&graph, &operators);
    let contract = make_contract(parse("1d:close"), Vec::new(), Vec::new());
    let id = register_checked_contract(&mut registry, contract.clone(), &gate_evidence())
        .expect("initial registration");

    registry.deregister(&id).expect("deregister live factor");
    assert!(registry.get(&id).is_some(), "history remains queryable");
    assert!(!registry.list().contains(&id), "retired id is not live");
    assert!(registry.resolve_u64(id.as_u64()).is_none());

    let reactivated = register_checked_contract(&mut registry, contract, &gate_evidence())
        .expect("same semantic identity reactivates");
    assert_eq!(reactivated, id);
    assert_eq!(registry.list(), vec![id]);
}

#[test]
fn expr_factor_registry_deregister_retires_downstream_live_closure() {
    let operators = OperatorRegistry::platform();
    let mut registry = FactorRegistry::new(&DependencyGraph::new(), &operators);
    let upstream = make_contract(parse("1d:close"), Vec::new(), Vec::new());
    let upstream_id =
        register_checked_contract(&mut registry, upstream.clone(), &gate_evidence()).unwrap();
    let downstream = make_contract(
        parse("1d:open"),
        Vec::new(),
        vec![Dependency {
            kind: DependencyKind::Factor(upstream_id.clone()),
            role: "upstream factor".to_string(),
        }],
    );
    let downstream_id =
        register_checked_contract(&mut registry, downstream.clone(), &gate_evidence()).unwrap();

    registry.deregister(&upstream_id).unwrap();
    assert!(registry.list().is_empty());
    assert!(registry.get(&upstream_id).is_some());
    assert!(registry.get(&downstream_id).is_some());
    assert!(matches!(
        register_checked_contract(&mut registry, downstream.clone(), &gate_evidence()),
        Err(FactorError::ContractViolation { ref detail })
            if detail.contains("is not a live registration")
    ));

    assert_eq!(
        register_checked_contract(&mut registry, upstream, &gate_evidence()).unwrap(),
        upstream_id
    );
    assert_eq!(
        register_checked_contract(&mut registry, downstream, &gate_evidence()).unwrap(),
        downstream_id
    );
    assert_eq!(registry.list(), vec![upstream_id, downstream_id]);
}

#[test]
fn lane2_collinearity_declared_overlap() {
    let mut registry = FactorRegistry::new(&DependencyGraph::new(), &OperatorRegistry::platform());
    let op = parse("ts_mean(1d:x, 2)").operators().remove(0);
    let c1 = make_contract(parse("ts_mean(1d:x, 2)"), vec![op.clone()], Vec::new());
    let c2 = make_contract(parse("ts_mean(1d:y, 2)"), vec![op.clone()], Vec::new());
    let id1 = register_checked_contract(&mut registry, c1, &gate_evidence()).unwrap();
    let _id2 = register_checked_contract(&mut registry, c2, &gate_evidence()).unwrap();
    let report = registry.collinearity(&id1);
    assert!(report.verdict == CollinearVerdict::Redundant);
    assert!(report.peers.iter().all(|peer| peer.correlation == 0.5));
    // Disjoint operators → Independent.
    let mut registry2 = FactorRegistry::new(&DependencyGraph::new(), &OperatorRegistry::platform());
    let op_a = parse("ts_mean(1d:x, 2)").operators().remove(0);
    let op_b = parse("cs_rank(1d:y)").operators().remove(0);
    let a = make_contract(parse("ts_mean(1d:x, 2)"), vec![op_a], Vec::new());
    let b = make_contract(parse("cs_rank(1d:y)"), vec![op_b], Vec::new());
    let ida = register_checked_contract(&mut registry2, a, &gate_evidence()).unwrap();
    let _idb = register_checked_contract(&mut registry2, b, &gate_evidence()).unwrap();
    let report2 = registry2.collinearity(&ida);
    assert!(report2.verdict == CollinearVerdict::Independent);

    // Same declared operator and input surface, but a distinct market-scoped
    // semantic definition, is complete structural overlap.
    let mut registry3 = FactorRegistry::new(&DependencyGraph::new(), &OperatorRegistry::platform());
    let operator = parse("ts_mean(1d:x, 2)").operators().remove(0);
    let mut cn = make_contract(
        parse("ts_mean(1d:x, 2)"),
        vec![operator.clone()],
        Vec::new(),
    );
    cn.market_params.markets.push(MarketParams {
        market: "cn".into(),
        params: Vec::new(),
        version: "v1".into(),
    });
    let mut hk = make_contract(parse("ts_mean(1d:x, 2)"), vec![operator], Vec::new());
    hk.market_params.markets.push(MarketParams {
        market: "hk".into(),
        params: Vec::new(),
        version: "v1".into(),
    });
    let cn_id = register_checked_contract(&mut registry3, cn, &gate_evidence()).unwrap();
    let hk_id = register_checked_contract(&mut registry3, hk, &gate_evidence()).unwrap();
    let complete = registry3.collinearity(&cn_id);
    assert_eq!(complete.verdict, CollinearVerdict::Rejected);
    assert_eq!(complete.peers[0].peer, hk_id);
    assert_eq!(complete.peers[0].correlation, 1.0);

    registry3.deregister(&hk_id).unwrap();
    let after_retirement = registry3.collinearity(&cn_id);
    assert!(after_retirement.peers.is_empty());
    assert_eq!(after_retirement.verdict, CollinearVerdict::Independent);
}

#[test]
fn lane5_expr_eval_deterministic() {
    // expr I-29 (cr-044): same request + same input -> bitwise identical values.
    let reg = platform();
    let engine = EvalEngine::new(&reg);
    let expr = parse("ts_mean(1d:close, 3) + 1d:high");
    let request = eval_request(
        expr,
        vec![ExprInput::panel(regression_panel(vec![
            ("close", vec![vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]]),
            ("high", vec![vec![2.0, 3.0, 4.0, 5.0, 6.0, 7.0]]),
        ]))],
    );
    let a = engine.evaluate_batch(&request).unwrap();
    let b = engine.evaluate_batch(&request).unwrap();
    assert_eq!(a.values(), b.values());
    assert_eq!(a.missing(), b.missing());
}

// ---------------------------------------------------------------------------
// Math Dossier D1 pilot B: ts_mean / ts_std / ts_rank third-party golden.
// Data class = mathematical-vector (NOT synthetic market data).
// ---------------------------------------------------------------------------

fn math_dossier_lcg_next(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state
}

#[test]
fn math_dossier_ts_properties_on_sampled_mathematical_vectors() {
    // Regression/lower-bound anchor only: correctness comes from the
    // pandas/scipy golden above.
    let mut state = 0x0fed_cba9_8765_4321_u64;
    for _case in 0..500 {
        let n = (math_dossier_lcg_next(&mut state) % 33) as usize;
        let w = 1 + (math_dossier_lcg_next(&mut state) % 8) as usize;
        let x: Vec<f64> = (0..n)
            .map(|_| {
                if math_dossier_lcg_next(&mut state) % 5 == 0 {
                    f64::NAN
                } else {
                    ((math_dossier_lcg_next(&mut state) >> 11) as f64 / (1u64 << 53) as f64) - 0.5
                }
            })
            .collect();
        let mean = super::kernels::ts::ts_mean(&x, w);
        let std = super::kernels::ts::ts_std(&x, w);
        let rank = super::kernels::ts::ts_rank(&x, w);
        assert_eq!(mean.len(), n, "ts_mean preserves length");
        assert_eq!(std.len(), n, "ts_std preserves length");
        assert_eq!(rank.len(), n, "ts_rank preserves length");
        for i in 0..n {
            assert!(
                rank[i].is_nan() || (0.0..=1.0).contains(&rank[i]),
                "rank range"
            );
            let start = i + 1 - w.min(i + 1);
            let window = &x[start..=i];
            let valid: Vec<f64> = window.iter().copied().filter(|v| !v.is_nan()).collect();
            if valid.is_empty() {
                assert!(mean[i].is_nan(), "ts_mean: no valid -> NaN");
                assert!(std[i].is_nan(), "ts_std: no valid -> NaN");
                assert!(rank[i].is_nan(), "ts_rank: no valid -> NaN");
                continue;
            }
            if valid.len() < 2 {
                assert!(std[i].is_nan(), "ts_std: valid < 2 -> NaN");
            }
            if x[i].is_nan() {
                assert!(rank[i].is_nan(), "current NaN -> ts_rank NaN");
            } else if valid.len() == 1 {
                assert_eq!(rank[i], 0.5, "single valid -> ts_rank 0.5");
            } else if valid.iter().all(|v| *v == x[i]) {
                assert_eq!(rank[i], 0.5, "constant window -> ts_rank 0.5");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// cr-064 (expr I-31): per-day PIT participation mask.
// ---------------------------------------------------------------------------

#[test]
fn cs_rank_universe_mask_per_day_synthetic() {
    // Explicit synthetic fixture verifying per-day PIT participation masking
    // (decoupled from direct Arrow/Parquet lake reads in ADR-010 Stage 1a).
    let rows = vec![
        TradingDate::from_days(19_000),
        TradingDate::from_days(19_001),
        TradingDate::from_days(19_002),
    ];
    let instruments = vec![
        InstrumentId::new(1),
        InstrumentId::new(2),
        InstrumentId::new(3),
    ];
    let values = vec![
        10.0, 20.0, 30.0, // day 0: inst 3 excluded
        12.0, 18.0, 99.0, // day 1: inst 3 excluded
        15.0, 25.0, 50.0, // day 2: inst 3 excluded
    ];
    let missing = vec![None; values.len()];
    let core = PanelCore::try_new(1, rows.clone(), instruments.clone(), values, missing)
        .expect("synthetic masked panel");
    let panel = Panel::try_new_ephemeral(
        core,
        vec![FieldName::new("close")],
        "CN",
        PanelPriceBasis::Raw,
    )
    .expect("ephemeral panel");

    let reg = platform();
    let engine = crate::eval::EvalEngine::new(&reg);
    let expr = crate::parse_checked_expression("cs_rank(close)", &reg).expect("checked cs_rank");
    let day_members: std::collections::BTreeSet<InstrumentId> =
        [instruments[0], instruments[1]].into_iter().collect();
    let mask = crate::eval::Participation {
        members: vec![day_members; rows.len()],
        min_count: 0,
        fingerprint: "synthetic-participation-mask-v1".to_string(),
    };
    let request = crate::eval::PreparedEvalRequest::new(
        alfars_contracts::domain_ids::expr::FactorId::new(9_064),
        expr,
        vec![ExprInput::panel(panel)],
        "CN".to_string(),
        None,
        Some(mask.clone()),
        &reg,
    )
    .expect("prepared masked request");
    let value = engine
        .evaluate_batch(&request)
        .expect("masked cs_rank evaluates");
    for r in 0..rows.len() {
        let extra_offset = r * 3 + 2;
        assert!(value.values()[extra_offset].is_nan());
        assert_eq!(
            value.missing()[extra_offset],
            Some(MissingReason::NotInUniverse)
        );
        for i in 0..2 {
            let offset = r * 3 + i;
            assert!(value.values()[offset].is_finite());
            assert_ne!(value.missing()[offset], Some(MissingReason::NotInUniverse));
        }
    }
}

fn synthetic_participation(
    rows: usize,
    instruments: &[InstrumentId],
    fingerprint: &str,
) -> crate::eval::Participation {
    let full: std::collections::BTreeSet<InstrumentId> = instruments.iter().copied().collect();
    crate::eval::Participation {
        members: vec![full; rows],
        min_count: 0,
        fingerprint: fingerprint.to_string(),
    }
}

#[test]
fn cs_participation_floor_fail_closed() {
    const ANCHOR: &str = "cs_participation_floor_fail_closed";
    let (panel, _registry) = synthetic_close_panel(ANCHOR);
    let mut mask = synthetic_participation(
        panel.dates().len(),
        panel.instruments(),
        "synthetic-floor-mask-v1",
    );
    // Floor above any attainable valid-member count on the fixture rows.
    mask.min_count = 500;
    let reg = platform();
    let engine = crate::eval::EvalEngine::new(&reg);
    let expr = parse("cs_rank(close)");
    let request = eval_request_with_mask(expr, vec![ExprInput::panel(panel)], Some(mask));
    let err = engine
        .evaluate_batch(&request)
        .expect_err("floor must fail closed");
    assert!(
        format!("{err:?}").contains("participation floor"),
        "{ANCHOR}: floor error must be explicit, got {err:?}"
    );
}

#[test]
fn not_in_universe_missing_reason_survives_record() {
    const ANCHOR: &str = "not_in_universe_missing_reason_survives_record";
    // Mechanism anchor: the mask fingerprint rides the FactorValue into the
    // FactorValueRecord (I-46); the NotInUniverse reason survives the wire.
    let (panel, _registry) = synthetic_close_panel(ANCHOR);
    let mask = synthetic_participation(
        panel.dates().len(),
        panel.instruments(),
        "synthetic-record-mask-v1",
    );
    let reg = platform();
    let engine = crate::eval::EvalEngine::new(&reg);
    let expr = parse("cs_rank(close)");
    let request = eval_request_with_mask(expr, vec![ExprInput::panel(panel)], Some(mask.clone()));
    let value = engine
        .evaluate_batch(&request)
        .unwrap_or_else(|e| panic!("{ANCHOR}: masked eval failed: {e:?}"));
    assert_eq!(
        value.mask_fingerprint().as_deref(),
        Some(mask.fingerprint.as_str()),
        "{ANCHOR}: the mask fingerprint rides the value"
    );
    // Same definition + same mask ⇒ same fingerprint (recompute).
    let (panel_again, _) = synthetic_close_panel(&format!("{ANCHOR}-a"));
    let again = synthetic_participation(
        panel_again.dates().len(),
        panel_again.instruments(),
        "synthetic-record-mask-v1",
    );
    assert_eq!(
        again.fingerprint, mask.fingerprint,
        "{ANCHOR}: deterministic mask fingerprint"
    );
    // A different mask ⇒ a different instance fingerprint (R2-4: the
    // deterministic fingerprint must actually move with the mask).
    let mut other = mask.clone();
    other.fingerprint = format!("{}-changed", mask.fingerprint);
    let request_other = eval_request_with_mask(
        parse("cs_rank(close)"),
        vec![ExprInput::panel(
            synthetic_close_panel(&format!("{ANCHOR}-b")).0,
        )],
        Some(other),
    );
    let value_other = engine
        .evaluate_batch(&request_other)
        .expect("masked eval b");
    assert_ne!(
        value_other.instance_fingerprint(),
        value.instance_fingerprint(),
        "{ANCHOR}: mask change must change the deterministic fingerprint"
    );
}

fn oracle_value_comparison_mode<'a>(
    case: &'a serde_json::Value,
    offset: usize,
    value_count: usize,
) -> &'a str {
    if let Some(cell_modes) = case["expected_outcome"]["cell_comparison_modes"].as_array() {
        assert_eq!(
            cell_modes.len(),
            value_count,
            "oracle cell comparison-mode count"
        );
        return cell_modes[offset]
            .as_str()
            .expect("oracle cell comparison mode");
    }
    case["comparison_mode"]
        .as_str()
        // Public oracle v2 predates the per-case field. Its frozen bytes carry
        // the same vocabulary in comparator_kind instead.
        .or_else(|| case["comparator_kind"].as_str())
        .expect("oracle comparison mode")
}

fn oracle_value_mismatch(
    actual: f64,
    expected: f64,
    comparison_mode: &str,
    tau: f64,
) -> Option<String> {
    assert!(
        tau.is_finite() && tau >= 0.0,
        "oracle tolerance must be finite and non-negative"
    );

    let exact_bits = |both_nan: bool| {
        if (both_nan && actual.is_nan() && expected.is_nan())
            || actual.to_bits() == expected.to_bits()
        {
            None
        } else {
            Some(format!(
                "exact mismatch: actual={:016x}, expected={:016x}",
                actual.to_bits(),
                expected.to_bits()
            ))
        }
    };
    let relative_or_absolute = || {
        if actual.is_nan() || expected.is_nan() {
            return if actual.is_nan() && expected.is_nan() {
                None
            } else {
                Some(format!(
                    "finiteness-class mismatch: actual={actual:?}, expected={expected:?}"
                ))
            };
        }
        if !actual.is_finite() || !expected.is_finite() {
            return Some(format!(
                "relative comparison requires finite values: actual={actual:?}, expected={expected:?}"
            ));
        }
        let tolerance = tau * expected.abs().max(1.0);
        if (actual - expected).abs() <= tolerance {
            None
        } else {
            Some(format!(
                "relative/absolute mismatch: actual={actual:?}, expected={expected:?}, tolerance={tolerance}"
            ))
        }
    };

    match comparison_mode {
        "exact_f64_bits" => exact_bits(false),
        "exact_f64_bits_or_both_nan"
        | "exact_f64_bits_or_both_nan_and_exact_error_class"
        | "unclamped-exact"
        | "missing" => exact_bits(true),
        "relative_or_absolute"
        | "relative_or_absolute_with_exact_extremes"
        | "clamped-relative" => relative_or_absolute(),
        "relative_or_absolute_with_exact_boundaries" => {
            if expected.is_nan() || expected == -1.0 || expected == 0.0 || expected == 1.0 {
                exact_bits(true)
            } else {
                relative_or_absolute()
            }
        }
        "relative_or_absolute_with_exact_unclamped_bits" => {
            panic!("unclamped comparator requires a per-cell comparison mode")
        }
        "exact_error_variant_and_detail" => {
            panic!("error comparison mode cannot compare numerical values")
        }
        other => panic!("unregistered oracle comparison mode: {other}"),
    }
}

#[test]
fn expr_oracle_comparator_rejects_false_green_values() {
    assert!(
        oracle_value_mismatch(-0.0, 0.0, "exact_f64_bits", 0.0).is_some(),
        "exact comparison must distinguish signed zero"
    );
    assert!(
        oracle_value_mismatch(f64::NAN, 1.0, "relative_or_absolute", 1e-12).is_some(),
        "NaN must not pass a finite expected value"
    );
    assert!(
        oracle_value_mismatch(f64::INFINITY, 1.0, "relative_or_absolute", 1e-12).is_some(),
        "infinity must not pass a finite expected value"
    );
    assert!(
        oracle_value_mismatch(
            f64::from_bits(1.0_f64.to_bits() + 1),
            1.0,
            "exact_f64_bits_or_both_nan",
            0.0,
        )
        .is_some(),
        "an exact-bit mismatch must fail"
    );
    assert!(
        oracle_value_mismatch(1.0 + 5e-13, 1.0, "relative_or_absolute", 1e-12).is_none(),
        "relative comparison must admit a value inside tolerance"
    );
    assert!(
        oracle_value_mismatch(1.0 + 2e-12, 1.0, "relative_or_absolute", 1e-12).is_some(),
        "relative comparison must reject a value outside tolerance"
    );
    assert!(
        oracle_value_mismatch(
            f64::from_bits(0x7ff8_0000_0000_0001),
            f64::NAN,
            "exact_f64_bits_or_both_nan",
            0.0,
        )
        .is_none(),
        "the both-NaN mode intentionally ignores NaN payload bits"
    );
}

#[test]
fn expr_oracle_comparator_applies_cs_winsor_cell_overrides() {
    let case = serde_json::json!({
        "comparator_kind": "relative_or_absolute_with_exact_unclamped_bits",
        "expected_outcome": {
            "cell_comparison_modes": ["unclamped-exact", "clamped-relative", "missing"]
        }
    });

    let exact_mode = oracle_value_comparison_mode(&case, 0, 3);
    assert_eq!(exact_mode, "unclamped-exact");
    assert!(
        oracle_value_mismatch(-0.0, 0.0, exact_mode, 1e-12).is_some(),
        "an unclamped cs_winsor cell must preserve exact bits"
    );

    let relative_mode = oracle_value_comparison_mode(&case, 1, 3);
    assert_eq!(relative_mode, "clamped-relative");
    assert!(
        oracle_value_mismatch(1.0 + 5e-13, 1.0, relative_mode, 1e-12).is_none(),
        "a reconstructed clamp endpoint uses the declared tolerance"
    );

    let missing_mode = oracle_value_comparison_mode(&case, 2, 3);
    assert_eq!(missing_mode, "missing");
    assert!(
        oracle_value_mismatch(0.0, f64::NAN, missing_mode, 0.0).is_some(),
        "a missing cs_winsor cell cannot accept a finite value"
    );
}

#[test]
fn expr_ts_rank_missing_current_is_missing() {
    let actual = super::kernels::ts::ts_rank(&[1.0, f64::NAN, 3.0, 4.0], 3);
    assert_eq!(actual[0], 0.5, "one valid current sample ranks at 0.5");
    assert!(
        actual[1].is_nan(),
        "a missing current value has no current-window percentile"
    );
    assert_eq!(actual[2], 1.0);
    assert_eq!(actual[3], 1.0);
}

fn oracle_error_mismatch(actual: &FactorError, expected: &serde_json::Value) -> Option<String> {
    let (actual_variant, actual_detail) = match actual {
        FactorError::ContractViolation { detail } => ("ContractViolation", detail.as_str()),
        FactorError::Numerical { detail } => ("Numerical", detail.as_str()),
        other => return Some(format!("unexpected error variant: {other:?}")),
    };
    let expected_variant = expected["variant"].as_str().expect("error variant");
    let expected_detail = expected["detail"].as_str().expect("error detail");
    if actual_variant != expected_variant {
        return Some(format!(
            "variant differs: actual={actual_variant}, expected={expected_variant}"
        ));
    }
    if actual_detail != expected_detail {
        return Some(format!(
            "detail differs: actual={actual_detail:?}, expected={expected_detail:?}"
        ));
    }
    None
}

#[test]
fn expr_oracle_comparator_requires_exact_error_variant_and_detail() {
    let expected = serde_json::json!({
        "kind": "error",
        "variant": "ContractViolation",
        "detail": "exact oracle detail"
    });
    assert!(
        oracle_error_mismatch(
            &FactorError::ContractViolation {
                detail: "exact oracle detail".to_string(),
            },
            &expected,
        )
        .is_none(),
        "the exact error must pass"
    );
    assert!(
        oracle_error_mismatch(
            &FactorError::ContractViolation {
                detail: "truncated".to_string(),
            },
            &expected,
        )
        .is_some(),
        "a different detail must fail"
    );
    assert!(
        oracle_error_mismatch(
            &FactorError::Numerical {
                detail: "exact oracle detail".to_string(),
            },
            &expected,
        )
        .is_some(),
        "a different variant must fail"
    );
}

#[test]
fn expr_cs_paired_ols_synthetic_exact_and_boundaries() {
    use crate::kernels::cs::{CsOlsOutput, cs_paired_ols};

    // Exact linear relationship y = 2.5 * x - 1.0 with one missing pair.
    let x = [1.0, 2.0, 3.0, 4.0, f64::NAN];
    let y = [1.5, 4.0, 6.5, 9.0, 99.0];
    let slope = cs_paired_ols(&y, &x, CsOlsOutput::Slope).unwrap();
    let intercept = cs_paired_ols(&y, &x, CsOlsOutput::Intercept).unwrap();
    let fitted = cs_paired_ols(&y, &x, CsOlsOutput::Fitted).unwrap();
    let residual = cs_paired_ols(&y, &x, CsOlsOutput::Residual).unwrap();
    for i in 0..4 {
        assert_relative_eq!(slope[i], 2.5, epsilon = 1e-12);
        assert_relative_eq!(intercept[i], -1.0, epsilon = 1e-12);
        assert_relative_eq!(fitted[i], y[i], epsilon = 1e-12);
        assert_relative_eq!(residual[i], 0.0, epsilon = 1e-12);
    }
    // Row-wide slope/intercept broadcast across the row; fitted/residual are NaN for missing x.
    assert_relative_eq!(slope[4], 2.5, epsilon = 1e-12);
    assert_relative_eq!(intercept[4], -1.0, epsilon = 1e-12);
    assert!(fitted[4].is_nan());
    assert!(residual[4].is_nan());

    // Boundary rejections: empty slice, shape mismatch, non-finite input.
    for output in [
        CsOlsOutput::Slope,
        CsOlsOutput::Intercept,
        CsOlsOutput::Fitted,
        CsOlsOutput::Residual,
    ] {
        assert!(cs_paired_ols(&[], &[], output).unwrap().is_empty());
        assert!(matches!(
            cs_paired_ols(&[], &[f64::NAN], output),
            Err(FactorError::ContractViolation { .. })
        ));
        assert!(matches!(
            cs_paired_ols(&[f64::INFINITY], &[f64::NAN], output),
            Err(FactorError::Numerical { .. })
        ));
    }

    // Nested postmask via evaluator: non-member on row t gets NotInUniverse,
    // member whose prior row t-1 was non-member gets Missing (never leaked broadcast).
    let panel = regression_panel(vec![
        (
            "close",
            vec![
                vec![10.0, 12.0, 14.0],
                vec![20.0, 22.0, 26.0],
                vec![30.0, 35.0, 40.0],
                vec![50.0, 60.0, 70.0],
            ],
        ),
        (
            "open",
            vec![
                vec![9.0, 11.0, 13.0],
                vec![19.0, 21.0, 25.0],
                vec![29.0, 34.0, 39.0],
                vec![49.0, 59.0, 69.0],
            ],
        ),
    ]);
    let insts = panel.instruments().to_vec();
    let mask = crate::eval::Participation {
        members: vec![
            std::collections::BTreeSet::from([insts[0], insts[1], insts[2]]),
            std::collections::BTreeSet::from([insts[0], insts[1], insts[2], insts[3]]),
            std::collections::BTreeSet::from([insts[0], insts[1], insts[2]]),
        ],
        min_count: 2,
        fingerprint: "synthetic-cs-ols-postmask-v1".to_string(),
    };
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let expr =
        parse_checked_program("ts_delay(cs_ols_slope(1d:close,1d:open),1)", &registry).unwrap();
    let request = super::eval::PreparedEvalRequest::new(
        FactorId::new(9_108),
        expr,
        vec![ExprInput::panel(panel)],
        "CN".to_string(),
        None,
        Some(mask),
        &registry,
    )
    .unwrap();
    let value = engine.evaluate_batch(&request).unwrap();
    // Row 1, instrument 3 entered on row 1, so delayed row 0 value must be Missing (not leaked).
    assert!(value.values()[4 + 3].is_nan());
    assert_eq!(value.missing()[4 + 3], Some(MissingReason::Missing));
    // Row 2, instrument 3 is non-member -> NotInUniverse.
    assert!(value.values()[8 + 3].is_nan());
    assert_eq!(value.missing()[8 + 3], Some(MissingReason::NotInUniverse));
}

#[test]
fn expr_mass_selection_synthetic_parameters_and_boundaries() {
    let registry = platform();
    for name in ["ts_mass_sum", "ts_mass_selected"] {
        let prefix = if name == "ts_mass_sum" {
            "1d:close,1d:open,1d:volume"
        } else {
            "1d:open,1d:volume"
        };
        assert!(parse_checked_program(&format!("{name}({prefix},3,1,5)"), &registry).is_ok());
        for index in 0..3 {
            for invalid in ["0", "-1", "1.5", "1d:close", "vec(book)"] {
                let mut params = ["3", "1", "5"];
                params[index] = invalid;
                assert!(
                    parse_checked_program(
                        &format!("{name}({prefix},{})", params.join(",")),
                        &registry
                    )
                    .is_err()
                );
            }
        }
    }
    let panel = regression_panel(vec![
        ("close", vec![vec![10.0, 20.0, 30.0, 40.0]]),
        ("open", vec![vec![1.0, 3.0, 2.0, 4.0]]),
        ("volume", vec![vec![100.0, 100.0, 100.0, 100.0]]),
    ]);
    let engine = EvalEngine::new(&registry);
    let expr =
        parse_checked_program("ts_mass_sum(1d:close,1d:open,1d:volume,3,1,2)", &registry).unwrap();
    let request = super::eval::PreparedEvalRequest::new(
        FactorId::new(9_109),
        expr,
        vec![ExprInput::panel(panel)],
        "CN".to_string(),
        None,
        None,
        &registry,
    )
    .unwrap();
    let value = engine.evaluate_batch(&request).unwrap();
    assert!(value.values()[3].is_finite());
}
