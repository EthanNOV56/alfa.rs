//! lane2_ tests for L2-P1 (cr-l2-005 / cr-l2-006).
//! Naming convention (cr-l2-005 N-1): `lane2_` + spec locked test name.

use std::sync::Arc;

#[path = "reference_compact_tests.rs"]
mod reference_compact;

use super::ast::Literal;
use super::error::FactorError;
use super::operator::{
    AllMissing, ArgSpec, BoundarySemantics, DomainSemantics, EmptyInput, NegativeValue,
    OperatorContract, OperatorId, OperatorVersion, OutputSpec, PreflightBoundary, PreflightProbe,
    RankSemantics, RankStability, TieRule, ValueDomain, WindowFill, ZeroDivision,
};
use super::{Expr, OperatorRegistry, ValueType};
use crate::parser::{parse_expression, parse_program};
use alfars_core::time::{Frequency, ResampleRule};

fn platform() -> OperatorRegistry {
    OperatorRegistry::platform()
}

fn parse(s: &str) -> Expr {
    parse_expression(s, &platform()).expect("expression should parse")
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
    let p1 = parse_program("x = 1d:close; x + 1d:open", &platform()).unwrap();
    let p2 = parse_program("y = 1d:close; y + 1d:open", &platform()).unwrap();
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
    let prog = parse_program("x = 1d:close + 1d:low; x + x", &reg).unwrap();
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
        assert!(parse_program(bad, &reg).is_err(), "should reject: {bad}");
    }
    // Binding name colliding with a data field used in its own scope.
    assert!(parse_program("close = 1d:close; close", &reg).is_err());
}

#[test]
fn lane2_single_statement_equals_parse_expression() {
    let reg = platform();
    let as_program = parse_program("1d:close + 1d:low", &reg).unwrap();
    let as_expression = parse_expression("1d:close + 1d:low", &reg).unwrap();
    assert_eq!(as_program.canonical(), as_expression.canonical());
    // parse_expression rejects bindings.
    assert!(parse_expression("x = 1; x", &reg).is_err());
}

#[test]
fn lane2_let_node_budget_hard_error() {
    let mut program = String::from("v1 = 1;\n");
    for i in 2..=4000 {
        program.push_str(&format!("v{i} = v{} + 1;\n", i - 1));
    }
    program.push_str("v4000");
    let err = parse_program(&program, &platform());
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
    let prog = parse_program("x = 1d:close; x", &platform()).unwrap();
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
    assert!(parse_expression("vec(book_l1) + 1d:close", &reg).is_err());
    // Top-level vector is rejected (scalar termination).
    assert!(vec.require_scalar_top().is_err());
    // Vector reduce on a scalar operand is rejected during construction.
    assert!(parse_expression("vec_std(1d:close)", &reg).is_err());
    assert!(parse_expression("vec(book_l1)", &reg).is_err());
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
    assert!(parse_expression("vec_std(1d:close)", &reg).is_err());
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
    let delta = super::kernels::ts_delta(&x, 2);
    let delay = super::kernels::ts_delay(&x, 2);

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
        super::kernels::ts_mean(&[10.0, 20.0, 30.0], 2),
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
    use sha2::{Digest, Sha256};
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
                    too_few.validate(&registry),
                    Err(FactorError::ContractViolation { .. })
                ),
                "{} must reject arity below {}",
                case.name,
                required
            );
        }
        let too_many = Expr::Call {
            name: case.name.to_string(),
            args: (0..contract.input_schema.len() + 1)
                .map(|_| Arc::new(Expr::Literal(Literal::Integer(1))))
                .collect(),
        };
        assert!(
            matches!(
                too_many.validate(&registry),
                Err(FactorError::ContractViolation { .. })
            ),
            "{} must reject arity above {}",
            case.name,
            contract.input_schema.len()
        );

        let expression = parse_expression(case.source, &registry)
            .unwrap_or_else(|error| panic!("{} sample did not parse: {error:?}", case.name));
        expression
            .validate(&registry)
            .unwrap_or_else(|error| panic!("{} sample did not validate: {error:?}", case.name));
        expression.require_scalar_top().unwrap();
        assert!(
            expression.operators().iter().any(|id| id.0 == case.name),
            "{} absent from parsed operator closure: {}",
            case.name,
            expression.canonical()
        );
    }

    // The remote 99971de batch added EMA/cumsum and five aliases, and updated
    // delay/delta boundary metadata. This is its regression pin; the retained
    // CR-100 numerical artifacts still cover their original 68 operators.
    let contract_manifest_sha = format!("{:x}", Sha256::digest(existing_manifest.as_bytes()));
    assert_eq!(
        contract_manifest_sha, "28793f12286e0a363726e9471452c8fedcaf76663cd001d81a91cda16f8437ce",
        "platform aliases/arity/dtype/parameter/output/boundary/domain/rank manifest drifted"
    );
    assert_eq!(
        contract_manifest.strip_prefix(&existing_manifest).unwrap(),
        concat!(
            "ts_mad|version=1|aliases=|args=x:Scalar:parameter=false:optional=false,w:Scalar:parameter=true:optional=false|output=Scalar:Numeric|boundary=NaN:NaN:NaN|domain=NaN:Allow|rank=Average:Stable\n",
            "cs_rank_min_percentile|version=1|aliases=|args=x:Scalar:parameter=false:optional=false|output=Scalar:Numeric|boundary=NaN:NaN:NaN|domain=NaN:Allow|rank=Competition:Stable\n"
        )
    );
    println!(
        "operator-extension-metadata {}",
        format_args!("{:x}", Sha256::digest(contract_manifest.as_bytes()))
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
    assert!(e.validate(&reg).is_ok());
    assert!(matches!(
        parse_expression("align(1d:close, up_forbidden, 5m)", &reg),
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
        parse_expression("model_call(1d:close)", &reg),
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
    // Preflight: contract detail + resource detail.
    let c = contract(
        "probe_op",
        vec![],
        vec![ArgSpec {
            name: "x".to_string(),
            dtype: ValueType::Scalar,
            is_parameter: false,
            optional: false,
        }],
    );
    let ok_report = reg.preflight(
        &c,
        &PreflightProbe {
            boundary: vec![PreflightBoundary::Single],
        },
    );
    assert!(ok_report.ok);
    let big_report = reg.preflight(
        &c,
        &PreflightProbe {
            boundary: vec![PreflightBoundary::Large(200_000_000)],
        },
    );
    assert!(!big_report.resource.is_empty());
    assert!(!big_report.ok);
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
    let e = parse_expression(src, &reg).expect("corpus-style expression parses");
    let c1 = e.canonical();
    let e2 = parse_expression(src, &reg).unwrap();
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

use super::cs::{
    CsCtx, CsPipeline, CsPipelineDecl, MissingAction, MissingHandlingDecl, NeutralizeDecl,
    NeutralizeFactor, StatsWindow, StatsWindowKind, WinsorDecl, WinsorMethod,
};
use super::eval::{EvalEngine, EvalRequest, ExprInput, FactorValue};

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

fn real_close_panel(anchor: &str) -> (Panel, DatasetRegistry) {
    real_field_panel(
        anchor,
        &["close"],
        alfars_data::testkit::tushare_daily_two_symbols_three_days(anchor),
    )
}

fn real_reference_panel(anchor: &str) -> (Panel, DatasetRegistry) {
    real_field_panel(
        anchor,
        &REFERENCE_FIELDS,
        alfars_data::testkit::tushare_daily_ohlc_two_symbols_three_days(anchor),
    )
}

fn real_field_panel(
    anchor: &str,
    fields: &[&str],
    fixture: alfars_data::testkit::TushareDailyFixture,
) -> (Panel, DatasetRegistry) {
    let fields = fields
        .iter()
        .copied()
        .map(FieldName::new)
        .collect::<Vec<_>>();
    let alfars_data::testkit::TushareDailyFixture {
        mut env,
        source,
        table: _,
        factor_table,
        symbols,
        window,
        calendar,
        as_of,
    } = fixture;
    let master = alfars_data::Master::new(&env.archive, &env.registry);
    let pool = env.pool(&master);
    {
        let (name, dataset) = &factor_table;
        env.feed
            .sync(
                &pool,
                &source,
                dataset,
                alfars_data::SyncMode::FullBaseline,
                Some(window),
            )
            .unwrap_or_else(|error| panic!("{anchor}: sync {name:?} failed: {error:?}"));
    }
    // cr-064: one mixed factor table — per-symbol inputs over it.
    let inputs = symbols
        .iter()
        .map(|symbol| {
            alfars_data::PanelInput::new(
                factor_table.1,
                alfars_data::storage::sources::stable_instrument_id(symbol),
                fields.clone(),
            )
        })
        .collect();
    let spec = alfars_data::PanelSpec::try_new(
        &env.registry,
        &env.symbol_ids,
        "CN".to_string(),
        inputs,
        fields,
        window,
        as_of,
        Frequency::D1,
        None,
        alfars_data::Usage::Research,
        PanelPriceBasis::Raw,
    )
    .expect("real factor PanelSpec");
    let panel = pool
        .panel(
            &alfars_core::time::VisibilityCtx::Research(alfars_core::time::ResearchCtx::new(
                alfars_core::time::ResearchCutoff::Instant(
                    alfars_core::time::Timestamp::from_micros(
                        as_of
                            .micros()
                            .checked_add(1)
                            .expect("real fixture as_of admits a successor instant"),
                    ),
                ),
                0,
            )),
            &calendar,
            &spec,
        )
        .expect("real field Panel");
    (panel, env.registry)
}

const REFERENCE_FIELDS: [&str; 5] = ["close", "high", "low", "open", "vwap"];

fn real_rolling_reference_panel(anchor: &str) -> (Panel, DatasetRegistry) {
    real_field_panel(
        anchor,
        &["close"],
        alfars_data::testkit::tushare_daily_two_symbols_window(
            anchor,
            Date::from_civil(2024, 1, 2).unwrap(),
            Date::from_civil(2024, 6, 14).unwrap(),
            None,
        ),
    )
}

fn rolling_reference_input(panel: &Panel, registry: &DatasetRegistry) -> serde_json::Value {
    use sha2::{Digest, Sha256};

    assert_eq!(panel.version().price_basis(), PanelPriceBasis::Raw);
    assert_eq!(panel.fields(), &[FieldName::new("close")]);
    assert_eq!(panel.instruments().len(), 2);
    // The actual Data calendar supplies the sessions; 165 bounds the calendar
    // dates in the finite query, without inventing a trading-session grid.
    assert!((61..=165).contains(&panel.dates().len()));
    let dates = panel
        .dates()
        .iter()
        .map(|date| date.date().as_naive().format("%Y-%m-%d").to_string())
        .collect::<Vec<_>>();
    assert_eq!(dates.first().unwrap(), "2024-01-02");
    assert_eq!(dates.last().unwrap(), "2024-06-14");
    assert!(dates.windows(2).all(|pair| pair[0] < pair[1]));
    let instruments = panel.instruments().iter().map(|instrument| {
        let symbol = ["000001.SZ", "000002.SZ"].into_iter().find(|symbol| {
            alfars_data::storage::sources::stable_instrument_id(symbol) == *instrument
        }).expect("authentic requested instrument");
        serde_json::json!({"symbol": symbol, "instrument_id_u64": instrument.as_u64().to_string()})
    }).collect::<Vec<_>>();
    assert!(panel.instruments().windows(2).all(|pair| pair[0] < pair[1]));
    let close = FieldName::new("close");
    let values = panel.field_values(&close).unwrap();
    let missing = panel.field_missing(&close).unwrap();
    assert_eq!(values.len(), dates.len() * instruments.len());
    assert_eq!(missing.len(), values.len());
    assert!(missing.iter().all(Option::is_none));
    assert!(values.iter().all(|value| value.is_finite() && *value > 0.0));
    let stable = alfars_data::legacy::research::StablePanelVersion::from_runtime(
        panel.version(),
        panel.dates(),
        panel.instruments(),
        registry,
        "1d",
        None,
        None,
    )
    .expect("Data-owned rolling input version");
    let wire = panel.core().to_wire();
    let wire_bytes = serde_json::to_vec(&wire).unwrap();
    let decoded_wire = serde_json::from_slice(&wire_bytes).unwrap();
    let decoded_stable: alfars_data::legacy::research::StablePanelVersion =
        serde_json::from_slice(&serde_json::to_vec(&stable).unwrap()).unwrap();
    let replay = decoded_stable
        .try_into_panel(&decoded_wire, registry)
        .expect("Data recomputes the rolling carrier version");
    assert_eq!(replay.core(), panel.core());
    assert_eq!(replay.version(), panel.version());
    // Data's replay API restores the core/version with empty marks. The actual
    // original quality marks are retained separately, not claimed as replayed.
    assert!(replay.marks().is_empty());
    serde_json::json!({
        "schema": "expr-reference-rolling-input-v1",
        "status": "candidate_for_independent_review_not_a_run_receipt",
        "data_query": {"start": "2024-01-02", "end": "2024-06-14", "frequency": "1d", "price_basis": "Raw", "fields": ["close"], "as_of_micros": stable.as_of_micros},
        "layout": "row-major: date, instrument; one close channel",
        "row_axis": {"values": dates}, "instrument_axis": {"values": instruments},
        "session_count": panel.dates().len(), "cell_count": values.len(),
        "values": {"close": values.iter().zip(missing).map(|(value, reason)| serde_json::json!({"value_f64_bits": format!("{:016x}", value.to_bits()), "missing_reason": reason})).collect::<Vec<_>>()},
        "original_quality_marks": panel.marks(),
        "stable_panel_version": stable, "panel_wire": wire,
        "panel_wire_encoding": "serde_json::to_vec(PanelWire)",
        "panel_wire_bytes": wire_bytes.len(),
        "panel_wire_sha256": format!("{:x}", Sha256::digest(&wire_bytes)),
        "replayed_core_and_version_equal": true,
        "quality_marks_replayed": false,
    })
}

#[test]
fn expr_reference_rolling_carrier_export_roundtrips_data_owner() {
    let (panel, registry) = real_rolling_reference_panel("rolling reference carrier export");
    let candidate = rolling_reference_input(&panel, &registry);
    let encoded = serde_json::to_string(&candidate).unwrap();
    assert!(encoded.len() <= 1024 * 1024, "bounded candidate export");
    println!("reference-rolling-input {encoded}");
}

fn real_joint_reference_panel(anchor: &str) -> (Panel, DatasetRegistry) {
    real_field_panel(
        anchor,
        &["amount", "close", "high", "low", "open", "volume", "vwap"],
        alfars_data::testkit::tushare_daily_ohlc_two_symbols_window(
            anchor,
            Date::from_civil(2024, 1, 2).unwrap(),
            Date::from_civil(2024, 6, 14).unwrap(),
            None,
        ),
    )
}

fn joint_reference_input(panel: &Panel, registry: &DatasetRegistry) -> serde_json::Value {
    use sha2::{Digest, Sha256};

    let fields = ["amount", "close", "high", "low", "open", "volume", "vwap"];
    assert_eq!(panel.version().price_basis(), PanelPriceBasis::Raw);
    assert_eq!(panel.fields(), &fields.map(FieldName::new));
    let previous: serde_json::Value =
        serde_json::from_slice(&crate::load_evidence_bytes("extrema-v1/carrier.json")).unwrap();
    let volume: serde_json::Value =
        serde_json::from_slice(&crate::load_evidence_bytes("price-volume-v1/carrier.json"))
            .unwrap();
    let dates = panel
        .dates()
        .iter()
        .map(|date| date.date().as_naive().format("%Y-%m-%d").to_string())
        .collect::<Vec<_>>();
    let instruments = panel.instruments().iter().map(|instrument| {
        let symbol = ["000001.SZ", "000002.SZ"].into_iter().find(|symbol|
            alfars_data::storage::sources::stable_instrument_id(symbol) == *instrument
        ).expect("authentic joint instrument");
        serde_json::json!({"symbol": symbol, "instrument_id_u64": instrument.as_u64().to_string()})
    }).collect::<Vec<_>>();
    assert_eq!(serde_json::json!(dates), previous["row_axis"]["values"]);
    assert_eq!(
        serde_json::json!(instruments),
        previous["instrument_axis"]["values"]
    );
    assert_eq!(previous["row_axis"], volume["row_axis"]);
    assert_eq!(previous["instrument_axis"], volume["instrument_axis"]);
    let cells = dates.len() * instruments.len();
    let mut planes = serde_json::Map::new();
    for name in fields {
        let values = panel.field_values(&FieldName::new(name)).unwrap();
        let missing = panel.field_missing(&FieldName::new(name)).unwrap();
        assert_eq!(values.len(), cells);
        assert_eq!(missing.len(), cells);
        assert!(
            values
                .iter()
                .zip(missing)
                .all(|(v, m)| m.is_some() || v.is_finite())
        );
        planes.insert(name.into(), serde_json::json!(values.iter().zip(missing).map(|(v, m)|
            serde_json::json!({"value_f64_bits": format!("{:016x}", v.to_bits()), "missing_reason": m})
        ).collect::<Vec<_>>()));
    }
    for field in ["close", "high", "low"] {
        assert_eq!(planes[field], previous["values"][field]);
    }
    assert_eq!(planes["volume"], volume["values"]["volume"]);
    let stable = alfars_data::legacy::research::StablePanelVersion::from_runtime(
        panel.version(),
        panel.dates(),
        panel.instruments(),
        registry,
        "1d",
        None,
        None,
    )
    .expect("Data-owned joint version");
    assert_eq!(
        serde_json::json!(stable.as_of_micros),
        previous["data_query"]["as_of_micros"]
    );
    assert_eq!(
        previous["data_query"]["as_of_micros"],
        volume["data_query"]["as_of_micros"]
    );
    let wire = panel.core().to_wire();
    let wire_bytes = serde_json::to_vec(&wire).unwrap();
    let decoded_wire = serde_json::from_slice(&wire_bytes).unwrap();
    let decoded_stable: alfars_data::legacy::research::StablePanelVersion =
        serde_json::from_slice(&serde_json::to_vec(&stable).unwrap()).unwrap();
    let replay = decoded_stable
        .try_into_panel(&decoded_wire, registry)
        .unwrap();
    assert_eq!(replay.core(), panel.core());
    assert_eq!(replay.version(), panel.version());
    assert!(replay.marks().is_empty());
    serde_json::json!({
        "schema": "expr-reference-joint-ohlcv-input-v1",
        "status": "candidate_for_independent_review_not_a_run_receipt",
        "data_query": {"start": "2024-01-02", "end": "2024-06-14", "frequency": "1d", "price_basis": "Raw", "fields": fields, "as_of_micros": stable.as_of_micros},
        "layout": "one row-major date/instrument plane per named field",
        "row_axis": {"values": dates}, "instrument_axis": {"values": instruments},
        "session_count": panel.dates().len(), "cells_per_field": cells,
        "field_count": fields.len(), "value_count": cells * fields.len(),
        "values": planes, "original_quality_marks": panel.marks(),
        "stable_panel_version": stable, "panel_wire": wire,
        "panel_wire_encoding": "serde_json::to_vec(PanelWire)",
        "panel_wire_bytes": wire_bytes.len(),
        "panel_wire_sha256": format!("{:x}", Sha256::digest(&wire_bytes)),
        "replayed_core_and_version_equal": true, "quality_marks_replayed": false,
        "accepted_shared_values_axes_and_as_of_equal": true,
    })
}

#[test]
fn expr_reference_joint_ohlcv_carrier_export_roundtrips_data_owner() {
    let (panel, registry) = real_joint_reference_panel("joint OHLCV reference export");
    let candidate = joint_reference_input(&panel, &registry);
    let encoded = serde_json::to_string(&candidate).unwrap();
    assert!(encoded.len() <= 1024 * 1024);
    println!("reference-joint-ohlcv-input {encoded}");
}

fn real_extrema_reference_panel(anchor: &str) -> (Panel, DatasetRegistry) {
    real_field_panel(
        anchor,
        &["close", "high", "low"],
        alfars_data::testkit::tushare_daily_ohlc_two_symbols_window(
            anchor,
            Date::from_civil(2024, 1, 2).unwrap(),
            Date::from_civil(2024, 6, 14).unwrap(),
            None,
        ),
    )
}

fn extrema_reference_input(panel: &Panel, registry: &DatasetRegistry) -> serde_json::Value {
    use sha2::{Digest, Sha256};

    let fields = ["close", "high", "low"];
    assert_eq!(panel.version().price_basis(), PanelPriceBasis::Raw);
    assert_eq!(panel.fields(), &fields.map(FieldName::new));
    assert_eq!(panel.instruments().len(), 2);
    assert!((61..=165).contains(&panel.dates().len()));
    let dates = panel
        .dates()
        .iter()
        .map(|date| date.date().as_naive().format("%Y-%m-%d").to_string())
        .collect::<Vec<_>>();
    assert_eq!(dates.first().unwrap(), "2024-01-02");
    assert_eq!(dates.last().unwrap(), "2024-06-14");
    assert!(dates.windows(2).all(|pair| pair[0] < pair[1]));
    let instruments = panel.instruments().iter().map(|instrument| {
        let symbol = ["000001.SZ", "000002.SZ"].into_iter().find(|symbol| {
            alfars_data::storage::sources::stable_instrument_id(symbol) == *instrument
        }).expect("authentic extrema instrument");
        serde_json::json!({"symbol": symbol, "instrument_id_u64": instrument.as_u64().to_string()})
    }).collect::<Vec<_>>();
    assert!(panel.instruments().windows(2).all(|pair| pair[0] < pair[1]));
    let cells = panel.dates().len() * panel.instruments().len();
    let mut planes = serde_json::Map::new();
    for name in fields {
        let field = FieldName::new(name);
        let values = panel.field_values(&field).expect("authentic extrema field");
        let missing = panel
            .field_missing(&field)
            .expect("authentic extrema missing plane");
        assert_eq!(values.len(), cells);
        assert_eq!(missing.len(), cells);
        assert!(missing.iter().all(Option::is_none));
        assert!(values.iter().all(|value| value.is_finite() && *value > 0.0));
        planes.insert(name.into(), serde_json::json!(values.iter().zip(missing).map(|(value, reason)| {
            serde_json::json!({"value_f64_bits": format!("{:016x}", value.to_bits()), "missing_reason": reason})
        }).collect::<Vec<_>>()));
    }
    let close = panel.field_values(&FieldName::new("close")).unwrap();
    let high = panel.field_values(&FieldName::new("high")).unwrap();
    let low = panel.field_values(&FieldName::new("low")).unwrap();
    for index in 0..cells {
        assert!(low[index] <= close[index] && close[index] <= high[index]);
    }
    let stable = alfars_data::legacy::research::StablePanelVersion::from_runtime(
        panel.version(),
        panel.dates(),
        panel.instruments(),
        registry,
        "1d",
        None,
        None,
    )
    .expect("Data-owned extrema input version");
    let wire = panel.core().to_wire();
    let wire_bytes = serde_json::to_vec(&wire).unwrap();
    let decoded_wire = serde_json::from_slice(&wire_bytes).unwrap();
    let decoded_stable: alfars_data::legacy::research::StablePanelVersion =
        serde_json::from_slice(&serde_json::to_vec(&stable).unwrap()).unwrap();
    let replay = decoded_stable
        .try_into_panel(&decoded_wire, registry)
        .expect("Data recomputes the extrema carrier version");
    assert_eq!(replay.core(), panel.core());
    assert_eq!(replay.version(), panel.version());
    assert!(replay.marks().is_empty());
    let previous = reference_json(
        &crate::load_evidence_bytes("rolling-v1/carrier.json"),
        "9ce391b39993a4f22264ae5b0cd7b7b53ff83f8493620d8652414898b38624aa",
    );
    assert_eq!(serde_json::json!(dates), previous["row_axis"]["values"]);
    assert_eq!(
        serde_json::json!(instruments),
        previous["instrument_axis"]["values"]
    );
    assert_eq!(planes["close"], previous["values"]["close"]);
    assert_eq!(
        serde_json::json!(stable.as_of_micros),
        previous["data_query"]["as_of_micros"]
    );
    serde_json::json!({
        "schema": "expr-reference-extrema-input-v1",
        "status": "candidate_for_independent_review_not_a_run_receipt",
        "data_query": {"start": "2024-01-02", "end": "2024-06-14", "frequency": "1d", "price_basis": "Raw", "fields": fields, "as_of_micros": stable.as_of_micros},
        "layout": "one row-major date/instrument plane per named field",
        "row_axis": {"values": dates}, "instrument_axis": {"values": instruments},
        "session_count": panel.dates().len(), "cells_per_field": cells,
        "field_count": fields.len(), "value_count": cells * fields.len(),
        "values": planes, "original_quality_marks": panel.marks(),
        "stable_panel_version": stable, "panel_wire": wire,
        "panel_wire_encoding": "serde_json::to_vec(PanelWire)",
        "panel_wire_bytes": wire_bytes.len(),
        "panel_wire_sha256": format!("{:x}", Sha256::digest(&wire_bytes)),
        "replayed_core_and_version_equal": true, "quality_marks_replayed": false,
        "accepted_close_values_and_axes_equal": true,
        "accepted_close_carrier_sha256": "9ce391b39993a4f22264ae5b0cd7b7b53ff83f8493620d8652414898b38624aa",
    })
}

#[test]
fn expr_reference_extrema_carrier_export_roundtrips_data_owner() {
    let (panel, registry) = real_extrema_reference_panel("extrema reference carrier export");
    let candidate = extrema_reference_input(&panel, &registry);
    let encoded = serde_json::to_string(&candidate).unwrap();
    assert!(
        encoded.len() <= 1024 * 1024,
        "bounded extrema carrier export"
    );
    println!("reference-extrema-input {encoded}");
}

fn assert_rolling_reference_output(
    label: &str,
    step: &serde_json::Value,
    value: &FactorValue,
    panel: &Panel,
) {
    assert_eq!(value.dates(), panel.dates(), "{label}: date axis");
    assert_eq!(
        value.instruments(),
        panel.instruments(),
        "{label}: instrument axis"
    );
    let bits = step["value_f64_bits"].as_array().unwrap();
    let missing = step["missing"].as_array().unwrap();
    let cells = panel.dates().len() * panel.instruments().len();
    assert_eq!(bits.len(), cells, "{label}: native cell count");
    assert_eq!(missing.len(), cells, "{label}: native mask count");
    assert_eq!(value.values().len(), cells, "{label}: output cell count");
    assert_eq!(value.missing().len(), cells, "{label}: output mask count");
    // Check the entire missing plane first. A missing NaN payload is not a
    // numeric expectation; only present binary64 outputs are compared below.
    for (index, reason) in value.missing().iter().enumerate() {
        let date = panel.dates()[index / panel.instruments().len()]
            .date()
            .as_naive();
        let instrument = panel.instruments()[index % panel.instruments().len()].as_u64();
        assert_eq!(
            serde_json::to_value(reason).unwrap(),
            missing[index],
            "{label}: first differing missing cell={index}, date={date}, instrument={instrument}"
        );
        assert_eq!(
            bits[index].is_null(),
            reason.is_some(),
            "{label}: null bit encoding at {index}"
        );
    }
    for (index, actual) in value.values().iter().enumerate() {
        if value.missing()[index].is_some() {
            continue;
        }
        let date = panel.dates()[index / panel.instruments().len()]
            .date()
            .as_naive();
        let instrument = panel.instruments()[index % panel.instruments().len()].as_u64();
        assert_eq!(
            format!("{:016x}", actual.to_bits()),
            bits[index].as_str().unwrap(),
            "{label}: first differing present cell={index}, date={date}, instrument={instrument}"
        );
    }
}

#[test]
fn expr_reference_fifteen_rolling_candidates_match_native_python() {
    use crate::eval::PreparedEvalRequest;
    use crate::parser::parse_checked_expression;

    let carrier = reference_json(
        &crate::load_evidence_bytes("rolling-v1/carrier.json"),
        "9ce391b39993a4f22264ae5b0cd7b7b53ff83f8493620d8652414898b38624aa",
    );
    let packet = reference_json(
        &crate::load_evidence_bytes("rolling-v1/packet.json"),
        "9749f8561925d690ba56112686ad4ae36905123e202d1cc313f9f112a3161bba",
    );
    let (panel, data_registry) =
        real_rolling_reference_panel("fifteen rolling reference candidates");
    let actual_input = rolling_reference_input(&panel, &data_registry);
    assert_eq!(
        actual_input.as_object().unwrap().len(),
        carrier.as_object().unwrap().len()
    );
    for (key, expected) in carrier.as_object().unwrap() {
        assert_eq!(
            &actual_input[key], expected,
            "rolling input identity differs at {key}"
        );
    }
    assert_eq!(
        packet["carrier_sha256"],
        "9ce391b39993a4f22264ae5b0cd7b7b53ff83f8493620d8652414898b38624aa"
    );
    assert_eq!(packet["row_axis"], carrier["row_axis"]);
    assert_eq!(packet["instrument_axis"], carrier["instrument_axis"]);
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let cases = packet["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 15);
    assert_eq!(packet["case_count"], cases.len());
    let mut case_count = 0;
    let mut step_count = 0;
    let mut present_count = 0;
    let mut missing_count = 0;
    for (kind, operator) in [("roc", "ts_delay"), ("ma", "ts_mean"), ("std", "ts_std")] {
        for window in [5, 10, 20, 30, 60] {
            let case = &cases[case_count];
            assert_eq!(case["name"], format!("{kind}_{window}"));
            assert_eq!(case["window"], window);
            assert_eq!(case["kind"], kind);
            let sources = [
                format!("{operator}(1d:close, {window})"),
                format!("{operator}(1d:close, {window}) / 1d:close"),
            ];
            let steps = case["steps"].as_array().unwrap();
            assert_eq!(steps.len(), sources.len());
            for (ordinal, (step, source)) in steps.iter().zip(sources).enumerate() {
                assert_eq!(step["ordinal"], ordinal);
                assert_eq!(step["expr_formula"], source);
                let label = format!(
                    "candidate {} step {ordinal}: {source}",
                    case["case_id"].as_str().unwrap()
                );
                let expression = parse_checked_expression(&source, &registry)
                    .unwrap_or_else(|error| panic!("{label}: checked parse: {error:?}"));
                let request = PreparedEvalRequest::new(
                    FactorId::new(42_000 + step_count),
                    expression,
                    vec![ExprInput::panel(panel.clone())],
                    "CN".into(),
                    None,
                    None,
                    &registry,
                )
                .unwrap_or_else(|error| panic!("{label}: preparation: {error:?}"));
                let batch = engine
                    .evaluate_batch(&request)
                    .unwrap_or_else(|error| panic!("{label}: evaluation: {error:?}"));
                assert_rolling_reference_output(&label, step, &batch, &panel);
                let mut stream = engine.evaluate_stream(&request).unwrap();
                let streamed = stream.advance().expect("one rolling stream value").unwrap();
                assert_rolling_reference_output(&label, step, &streamed, &panel);
                assert!(stream.advance().is_none(), "{label}: stream exhaustion");
                let present = batch
                    .missing()
                    .iter()
                    .filter(|reason| reason.is_none())
                    .count();
                let absent = batch.missing().len() - present;
                assert_eq!(step["present_count"], present);
                assert_eq!(step["missing_count"], absent);
                present_count += present;
                missing_count += absent;
                println!(
                    "reference-rolling {}",
                    serde_json::json!({
                        "case_id": case["case_id"], "step": ordinal, "expression": source,
                        "value_f64_bits": batch.values().iter().zip(batch.missing()).map(|(value, reason)| reason.is_none().then(|| format!("{:016x}", value.to_bits()))).collect::<Vec<_>>(),
                        "missing": batch.missing(), "input_version": panel.version().fingerprint(),
                    })
                );
                step_count += 1;
            }
            case_count += 1;
        }
    }
    assert_eq!(step_count, 30);
    assert_eq!(packet["step_count"], step_count);
    assert_eq!((present_count, missing_count), (5900, 520));
}

#[test]
fn expr_reference_fifteen_regression_candidates_match_native_python() {
    use crate::eval::PreparedEvalRequest;
    use crate::parser::parse_checked_expression;

    let carrier = reference_json(
        &crate::load_evidence_bytes("rolling-v1/carrier.json"),
        "9ce391b39993a4f22264ae5b0cd7b7b53ff83f8493620d8652414898b38624aa",
    );
    let packet = reference_json(
        &crate::load_evidence_bytes("regression-v1/packet.json"),
        "88f22f6631436432ab3bf68385736a4d67e084493bab4a9b3797f61141f0e71d",
    );
    let (panel, data_registry) = real_rolling_reference_panel("fifteen OLS reference candidates");
    let actual_input = rolling_reference_input(&panel, &data_registry);
    assert_eq!(
        actual_input.as_object().unwrap().len(),
        carrier.as_object().unwrap().len()
    );
    for (key, expected) in carrier.as_object().unwrap() {
        assert_eq!(
            &actual_input[key], expected,
            "regression input identity differs at {key}"
        );
    }
    assert_eq!(
        packet["carrier_sha256"],
        "9ce391b39993a4f22264ae5b0cd7b7b53ff83f8493620d8652414898b38624aa"
    );
    assert_eq!(packet["row_axis"], carrier["row_axis"]);
    assert_eq!(packet["instrument_axis"], carrier["instrument_axis"]);
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let cases = packet["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 15);
    assert_eq!(packet["case_count"], cases.len());
    let mut case_count = 0;
    let mut step_count = 0;
    let mut present_count = 0;
    let mut missing_count = 0;
    for (kind, operator) in [
        ("beta", "ts_slope"),
        ("rsqr", "ts_rsquare"),
        ("resi", "ts_resi"),
    ] {
        for window in [5, 10, 20, 30, 60] {
            let case = &cases[case_count];
            assert_eq!(case["name"], format!("{kind}_{window}"));
            assert_eq!(case["kind"], kind);
            assert_eq!(case["window"], window);
            let mut sources = vec![format!("{operator}(1d:close, {window})")];
            if kind != "rsqr" {
                sources.push(format!("{operator}(1d:close, {window}) / 1d:close"));
            }
            let steps = case["steps"].as_array().unwrap();
            assert_eq!(steps.len(), sources.len());
            for (ordinal, (step, source)) in steps.iter().zip(sources).enumerate() {
                assert_eq!(step["ordinal"], ordinal);
                assert_eq!(step["expr_formula"], source);
                let label = format!(
                    "candidate {} step {ordinal}: {source}",
                    case["case_id"].as_str().unwrap()
                );
                let expression = parse_checked_expression(&source, &registry)
                    .unwrap_or_else(|error| panic!("{label}: checked parse: {error:?}"));
                let request = PreparedEvalRequest::new(
                    FactorId::new(43_000 + step_count),
                    expression,
                    vec![ExprInput::panel(panel.clone())],
                    "CN".into(),
                    None,
                    None,
                    &registry,
                )
                .unwrap_or_else(|error| panic!("{label}: preparation: {error:?}"));
                let batch = engine
                    .evaluate_batch(&request)
                    .unwrap_or_else(|error| panic!("{label}: evaluation: {error:?}"));
                assert_rolling_reference_output(&label, step, &batch, &panel);
                // The stream wraps batch; this checks API consistency only.
                let mut stream = engine.evaluate_stream(&request).unwrap();
                let streamed = stream.advance().expect("one OLS stream value").unwrap();
                assert_rolling_reference_output(&label, step, &streamed, &panel);
                assert!(stream.advance().is_none(), "{label}: stream exhaustion");
                let present = batch
                    .missing()
                    .iter()
                    .filter(|reason| reason.is_none())
                    .count();
                let absent = batch.missing().len() - present;
                assert_eq!(step["present_count"], present);
                assert_eq!(step["missing_count"], absent);
                present_count += present;
                missing_count += absent;
                println!(
                    "reference-regression {}",
                    serde_json::json!({
                        "case_id": case["case_id"], "step": ordinal, "expression": source,
                        "value_f64_bits": batch.values().iter().zip(batch.missing()).map(|(value, reason)| reason.is_none().then(|| format!("{:016x}", value.to_bits()))).collect::<Vec<_>>(),
                        "missing": batch.missing(), "input_version": panel.version().fingerprint(),
                    })
                );
                step_count += 1;
            }
            case_count += 1;
        }
    }
    assert_eq!(step_count, 25);
    assert_eq!(packet["step_count"], step_count);
    assert_eq!((present_count, missing_count), (5300, 50));
}

#[test]
fn expr_reference_ten_quantile_candidates_match_native_python() {
    use crate::eval::PreparedEvalRequest;
    use crate::parser::parse_checked_expression;

    let carrier = reference_json(
        &crate::load_evidence_bytes("rolling-v1/carrier.json"),
        "9ce391b39993a4f22264ae5b0cd7b7b53ff83f8493620d8652414898b38624aa",
    );
    let packet = reference_json(
        &crate::load_evidence_bytes("quantile-v1/packet.json"),
        "1b8cf97e544eb55e4032158c8e244ba422accaca0f8736dd90119c74d991df7f",
    );
    let (panel, data_registry) = real_rolling_reference_panel("ten quantile reference candidates");
    let actual_input = rolling_reference_input(&panel, &data_registry);
    assert_eq!(
        actual_input, carrier,
        "quantile complete live input identity"
    );
    assert_eq!(
        packet["carrier_sha256"],
        "9ce391b39993a4f22264ae5b0cd7b7b53ff83f8493620d8652414898b38624aa"
    );
    assert_eq!(packet["row_axis"], carrier["row_axis"]);
    assert_eq!(packet["instrument_axis"], carrier["instrument_axis"]);
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let cases = packet["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 10);
    assert_eq!(packet["case_count"], cases.len());
    let mut case_count = 0;
    let mut step_count = 0;
    let mut present_count = 0;
    let mut missing_count = 0;
    for (kind, q) in [("qtlu", "0.8"), ("qtld", "0.2")] {
        for window in [5, 10, 20, 30, 60] {
            let case = &cases[case_count];
            assert_eq!(case["name"], format!("{kind}_{window}"));
            assert_eq!(case["kind"], kind);
            assert_eq!(case["window"], window);
            let sources = [
                format!("ts_quantile(1d:close, {window}, {q})"),
                format!("ts_quantile(1d:close, {window}, {q}) / 1d:close"),
            ];
            let steps = case["steps"].as_array().unwrap();
            assert_eq!(steps.len(), sources.len());
            for (ordinal, (step, source)) in steps.iter().zip(sources).enumerate() {
                assert_eq!(step["ordinal"], ordinal);
                assert_eq!(step["expr_formula"], source);
                let label = format!(
                    "quantile {} step {ordinal}: {source}",
                    case["case_id"].as_str().unwrap()
                );
                let expression = parse_checked_expression(&source, &registry)
                    .unwrap_or_else(|error| panic!("{label}: checked parse: {error:?}"));
                let request = PreparedEvalRequest::new(
                    FactorId::new(44_000 + step_count),
                    expression,
                    vec![ExprInput::panel(panel.clone())],
                    "CN".into(),
                    None,
                    None,
                    &registry,
                )
                .unwrap_or_else(|error| panic!("{label}: preparation: {error:?}"));
                let batch = engine
                    .evaluate_batch(&request)
                    .unwrap_or_else(|error| panic!("{label}: evaluation: {error:?}"));
                assert_rolling_reference_output(&label, step, &batch, &panel);
                // Stream wraps batch; this is API consistency, not another oracle.
                let mut stream = engine.evaluate_stream(&request).unwrap();
                let streamed = stream
                    .advance()
                    .expect("one quantile stream value")
                    .unwrap();
                assert_rolling_reference_output(&label, step, &streamed, &panel);
                assert!(stream.advance().is_none(), "{label}: stream exhaustion");
                let present = batch
                    .missing()
                    .iter()
                    .filter(|reason| reason.is_none())
                    .count();
                let absent = batch.missing().len() - present;
                assert_eq!(step["present_count"], present);
                assert_eq!(step["missing_count"], absent);
                present_count += present;
                missing_count += absent;
                println!(
                    "reference-quantile {}",
                    serde_json::json!({
                        "case_id": case["case_id"], "step": ordinal, "expression": source,
                        "value_f64_bits": batch.values().iter().zip(batch.missing()).map(|(value, reason)| reason.is_none().then(|| format!("{:016x}", value.to_bits()))).collect::<Vec<_>>(),
                        "missing": batch.missing(), "input_version": panel.version().fingerprint(),
                    })
                );
                step_count += 1;
            }
            case_count += 1;
        }
    }
    assert_eq!(step_count, 20);
    assert_eq!(packet["step_count"], step_count);
    assert_eq!((present_count, missing_count), (4280, 0));
}

#[test]
fn expr_reference_fifteen_extrema_candidates_match_native_python() {
    use crate::eval::PreparedEvalRequest;
    use crate::parser::parse_checked_expression;

    let carrier = reference_json(
        &crate::load_evidence_bytes("extrema-v1/carrier.json"),
        "54aeb4966b5471abdbf763eed15b571ad82db8ede66116a7d49f8eb7bd89d64a",
    );
    let packet = reference_json(
        &crate::load_evidence_bytes("extrema-v1/packet.json"),
        "c6a8ba35ba5a8095cfa8c4ddf365d5a290162b1507a2c330213d21e1a435122b",
    );
    let (panel, data_registry) =
        real_extrema_reference_panel("fifteen extrema reference candidates");
    let actual_input = extrema_reference_input(&panel, &data_registry);
    assert_eq!(
        actual_input, carrier,
        "extrema complete live input identity"
    );
    assert_eq!(
        packet["carrier_sha256"],
        "54aeb4966b5471abdbf763eed15b571ad82db8ede66116a7d49f8eb7bd89d64a"
    );
    assert_eq!(packet["row_axis"], carrier["row_axis"]);
    assert_eq!(packet["instrument_axis"], carrier["instrument_axis"]);
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let cases = packet["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 15);
    assert_eq!(packet["case_count"], cases.len());
    let mut case_count = 0;
    let mut step_count = 0;
    let mut present_count = 0;
    let mut missing_count = 0;
    for kind in ["max", "min", "rsv"] {
        for window in [5, 10, 20, 30, 60] {
            let case = &cases[case_count];
            assert_eq!(case["name"], format!("{kind}_{window}"));
            assert_eq!(case["kind"], kind);
            assert_eq!(case["window"], window);
            let low = format!("ts_min(1d:low, {window})");
            let high = format!("ts_max(1d:high, {window})");
            let sources = match kind {
                "max" => vec![high.clone(), format!("{high} / 1d:close")],
                "min" => vec![low.clone(), format!("{low} / 1d:close")],
                "rsv" => vec![
                    low.clone(),
                    high.clone(),
                    format!("1d:close - {low}"),
                    format!("{high} - {low}"),
                    format!("{high} - {low} + 1e-12"),
                    format!("(1d:close - {low}) / ({high} - {low} + 1e-12)"),
                ],
                _ => unreachable!("explicit extrema roster"),
            };
            let steps = case["steps"].as_array().unwrap();
            assert_eq!(steps.len(), sources.len());
            for (ordinal, (step, source)) in steps.iter().zip(sources).enumerate() {
                assert_eq!(step["ordinal"], ordinal);
                assert_eq!(step["expr_formula"], source);
                let label = format!(
                    "extrema {} step {ordinal}: {source}",
                    case["case_id"].as_str().unwrap()
                );
                let expression = parse_checked_expression(&source, &registry)
                    .unwrap_or_else(|error| panic!("{label}: checked parse: {error:?}"));
                let request = PreparedEvalRequest::new(
                    FactorId::new(45_000 + step_count),
                    expression,
                    vec![ExprInput::panel(panel.clone())],
                    "CN".into(),
                    None,
                    None,
                    &registry,
                )
                .unwrap_or_else(|error| panic!("{label}: preparation: {error:?}"));
                let batch = engine
                    .evaluate_batch(&request)
                    .unwrap_or_else(|error| panic!("{label}: evaluation: {error:?}"));
                assert_rolling_reference_output(&label, step, &batch, &panel);
                // Stream wraps batch; this is API consistency, not another oracle.
                let mut stream = engine.evaluate_stream(&request).unwrap();
                let streamed = stream.advance().expect("one extrema stream value").unwrap();
                assert_rolling_reference_output(&label, step, &streamed, &panel);
                assert!(stream.advance().is_none(), "{label}: stream exhaustion");
                let present = batch
                    .missing()
                    .iter()
                    .filter(|reason| reason.is_none())
                    .count();
                let absent = batch.missing().len() - present;
                assert_eq!(step["present_count"], present);
                assert_eq!(step["missing_count"], absent);
                present_count += present;
                missing_count += absent;
                println!(
                    "reference-extrema {}",
                    serde_json::json!({
                        "case_id": case["case_id"], "step": ordinal, "expression": source,
                        "value_f64_bits": batch.values().iter().zip(batch.missing()).map(|(value, reason)| reason.is_none().then(|| format!("{:016x}", value.to_bits()))).collect::<Vec<_>>(),
                        "missing": batch.missing(), "input_version": panel.version().fingerprint(),
                    })
                );
                step_count += 1;
            }
            case_count += 1;
        }
    }
    assert_eq!(step_count, 50);
    assert_eq!(packet["step_count"], step_count);
    assert_eq!((present_count, missing_count), (10700, 0));
}

#[test]
fn expr_reference_fifteen_directional_candidates_match_native_python() {
    use crate::eval::PreparedEvalRequest;
    use crate::parser::parse_checked_expression;

    let carrier = reference_json(
        &crate::load_evidence_bytes("rolling-v1/carrier.json"),
        "9ce391b39993a4f22264ae5b0cd7b7b53ff83f8493620d8652414898b38624aa",
    );
    let packet = reference_json(
        &crate::load_evidence_bytes("directional-v1/packet.json"),
        "bcfd8a984312ff75f6e95a55c2f38496b3c74ebae7db5339d9f900f6487f0bd9",
    );
    let (panel, data_registry) =
        real_rolling_reference_panel("fifteen directional reference candidates");
    let actual_input = rolling_reference_input(&panel, &data_registry);
    assert_eq!(
        actual_input, carrier,
        "directional complete live input identity"
    );
    assert_eq!(
        packet["carrier_sha256"],
        "9ce391b39993a4f22264ae5b0cd7b7b53ff83f8493620d8652414898b38624aa"
    );
    assert_eq!(packet["row_axis"], carrier["row_axis"]);
    assert_eq!(packet["instrument_axis"], carrier["instrument_axis"]);
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let cases = packet["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 15);
    assert_eq!(packet["case_count"], cases.len());
    let mut case_count = 0;
    let mut step_count = 0;
    let mut present_count = 0;
    let mut missing_count = 0;
    for kind in ["sump", "sumn", "sumd"] {
        for window in [5, 10, 20, 30, 60] {
            let case = &cases[case_count];
            assert_eq!(case["name"], format!("{kind}_{window}"));
            assert_eq!(case["kind"], kind);
            assert_eq!(case["window"], window);
            let lag = "ts_delay(1d:close, 1)".to_string();
            let forward = format!("1d:close - {lag}");
            let backward = format!("{lag} - 1d:close");
            let positive = format!("ts_greater({forward}, 0)");
            let negative = format!("ts_greater({backward}, 0)");
            let positive_sum = format!("ts_sum({positive}, {window})");
            let negative_sum = format!("ts_sum({negative}, {window})");
            let absolute = format!("ts_abs({forward})");
            let absolute_sum = format!("ts_sum({absolute}, {window})");
            let denominator = format!("{absolute_sum} + 1e-12");
            let difference = format!("{positive_sum} - {negative_sum}");
            let sources = match kind {
                "sump" => vec![
                    lag,
                    forward,
                    positive,
                    positive_sum.clone(),
                    absolute,
                    absolute_sum,
                    denominator.clone(),
                    format!("{positive_sum} / ({denominator})"),
                ],
                "sumn" => vec![
                    lag,
                    backward,
                    negative,
                    negative_sum.clone(),
                    forward,
                    absolute,
                    absolute_sum,
                    denominator.clone(),
                    format!("{negative_sum} / ({denominator})"),
                ],
                "sumd" => vec![
                    lag,
                    forward,
                    backward,
                    positive,
                    negative,
                    positive_sum,
                    negative_sum,
                    absolute,
                    absolute_sum,
                    difference.clone(),
                    denominator.clone(),
                    format!("({difference}) / ({denominator})"),
                ],
                _ => unreachable!("explicit directional roster"),
            };
            let steps = case["steps"].as_array().unwrap();
            assert_eq!(steps.len(), sources.len());
            for (ordinal, (step, source)) in steps.iter().zip(sources).enumerate() {
                assert_eq!(step["ordinal"], ordinal);
                assert_eq!(step["expr_formula"], source);
                let label = format!(
                    "directional {} step {ordinal}: {source}",
                    case["case_id"].as_str().unwrap()
                );
                let expression = parse_checked_expression(&source, &registry)
                    .unwrap_or_else(|error| panic!("{label}: checked parse: {error:?}"));
                let request = PreparedEvalRequest::new(
                    FactorId::new(46_000 + step_count),
                    expression,
                    vec![ExprInput::panel(panel.clone())],
                    "CN".into(),
                    None,
                    None,
                    &registry,
                )
                .unwrap_or_else(|error| panic!("{label}: preparation: {error:?}"));
                let batch = engine
                    .evaluate_batch(&request)
                    .unwrap_or_else(|error| panic!("{label}: evaluation: {error:?}"));
                assert_rolling_reference_output(&label, step, &batch, &panel);
                // Stream wraps batch; this is API consistency, not another oracle.
                let mut stream = engine.evaluate_stream(&request).unwrap();
                let streamed = stream
                    .advance()
                    .expect("one directional stream value")
                    .unwrap();
                assert_rolling_reference_output(&label, step, &streamed, &panel);
                assert!(stream.advance().is_none(), "{label}: stream exhaustion");
                let present = batch
                    .missing()
                    .iter()
                    .filter(|reason| reason.is_none())
                    .count();
                let absent = batch.missing().len() - present;
                assert_eq!(step["present_count"], present);
                assert_eq!(step["missing_count"], absent);
                present_count += present;
                missing_count += absent;
                println!(
                    "reference-directional {}",
                    serde_json::json!({
                        "case_id": case["case_id"], "step": ordinal, "expression": source,
                        "value_f64_bits": batch.values().iter().zip(batch.missing()).map(|(value, reason)| reason.is_none().then(|| format!("{:016x}", value.to_bits()))).collect::<Vec<_>>(),
                        "missing": batch.missing(), "input_version": panel.version().fingerprint(),
                    })
                );
                step_count += 1;
            }
            case_count += 1;
        }
    }
    assert_eq!(step_count, 145);
    assert_eq!(packet["step_count"], step_count);
    assert_eq!((present_count, missing_count), (30740, 290));
}

#[test]
fn expr_reference_nineteen_abstract_arithmetic_candidates_match_native_python() {
    use crate::eval::PreparedEvalRequest;
    use crate::parser::parse_checked_expression;

    let carrier_bytes = &crate::load_evidence_bytes("extrema-v1/carrier.json");
    let packet_bytes = &crate::load_evidence_bytes("abstract-arithmetic-v1/packet.json");
    assert!(carrier_bytes.len() <= 1024 * 1024);
    assert!(packet_bytes.len() <= 4 * 1024 * 1024);
    let carrier = reference_json(
        carrier_bytes,
        "54aeb4966b5471abdbf763eed15b571ad82db8ede66116a7d49f8eb7bd89d64a",
    );
    let packet = reference_json(
        packet_bytes,
        "86335a05b29623922ff4732a098bfffc77215a999fe5f73b01b35cd3b02e6b38",
    );
    let (panel, data_registry) =
        real_extrema_reference_panel("nineteen abstract arithmetic candidates");
    assert_eq!(
        extrema_reference_input(&panel, &data_registry),
        carrier,
        "abstract arithmetic complete live input identity"
    );
    assert_eq!(
        packet["carrier_sha256"],
        "54aeb4966b5471abdbf763eed15b571ad82db8ede66116a7d49f8eb7bd89d64a"
    );
    assert_eq!(packet["row_axis"], carrier["row_axis"]);
    assert_eq!(packet["instrument_axis"], carrier["instrument_axis"]);
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let cases = packet["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 19);
    assert_eq!(packet["case_count"], 19);
    let mut ids = std::collections::BTreeSet::new();
    let mut families = std::collections::BTreeMap::new();
    let mut binding_count = 0;
    let mut step_count = 0;
    let mut present_count = 0;
    let mut missing_count = 0;
    let mut root_positions = [0_usize; 2];
    for case in cases {
        assert!(ids.insert(case["case_id"].as_str().unwrap()));
        let family = case["family"].as_str().unwrap();
        *families.entry(family).or_insert(0) += 1;
        let roles: Vec<_> = case["roles_in_native_order"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_str().unwrap())
            .collect();
        let role_count = match family {
            "product" | "ratio" | "imbalance" => 2,
            "difference_ratio" | "sum_denominator_ratio" => 3,
            _ => panic!("unreviewed arithmetic family"),
        };
        assert_eq!(roles.len(), role_count);
        let mut expected_fields = Vec::new();
        for a in ["close", "high", "low"] {
            for b in ["close", "high", "low"] {
                if a == b {
                    continue;
                }
                if role_count == 2 {
                    expected_fields.push(vec![a, b]);
                } else {
                    for c in ["close", "high", "low"] {
                        if c != a && c != b {
                            expected_fields.push(vec![a, b, c]);
                        }
                    }
                }
            }
        }
        expected_fields.retain(|fields| {
            roles
                .iter()
                .zip(fields)
                .all(|(role, field)| *role != "close" || *field == "close")
        });
        let bindings = case["bindings"].as_array().unwrap();
        assert_eq!(bindings.len(), expected_fields.len());
        for (binding_ordinal, (binding, fields)) in bindings.iter().zip(expected_fields).enumerate()
        {
            assert_eq!(binding["ordinal"], binding_ordinal);
            let expected_binding: std::collections::BTreeMap<_, _> =
                roles.iter().copied().zip(fields.iter().copied()).collect();
            assert_eq!(
                binding["physical_fields_by_logical_role"],
                serde_json::to_value(expected_binding).unwrap()
            );
            // Only genuine physical fields enter the unchanged Data-owned Panel.
            let a = format!("1d:{}", fields[0]);
            let b = format!("1d:{}", fields[1]);
            let sources = match family {
                "product" => vec![format!("{a} * {b}")],
                "ratio" => vec![
                    format!("{b} + 1e-12"),
                    format!("{a} / {b}"),
                    format!("{a} / ({b} + 1e-12)"),
                ],
                "difference_ratio" => {
                    let c = format!("1d:{}", fields[2]);
                    vec![
                        format!("{a} - {b}"),
                        format!("{c} + 1e-12"),
                        format!("({a} - {b}) / {c}"),
                        format!("({a} - {b}) / ({c} + 1e-12)"),
                    ]
                }
                "sum_denominator_ratio" => {
                    let c = format!("1d:{}", fields[2]);
                    vec![
                        format!("{b} + {c}"),
                        format!("{b} + {c} + 1e-12"),
                        format!("{a} / ({b} + {c})"),
                        format!("{a} / ({b} + {c} + 1e-12)"),
                    ]
                }
                "imbalance" => vec![
                    format!("{a} - {b}"),
                    format!("{a} + {b}"),
                    format!("{a} + {b} + 1e-12"),
                    format!("({a} - {b}) / ({a} + {b})"),
                    format!("({a} - {b}) / ({a} + {b} + 1e-12)"),
                ],
                _ => unreachable!("explicit arithmetic roster"),
            };
            let steps = binding["steps"].as_array().unwrap();
            assert_eq!(steps.len(), sources.len());
            let original = if family == "product" {
                0
            } else {
                steps.len() - 2
            };
            let stabilized = steps.len() - 1;
            assert_eq!(binding["original_root_ordinal"], original);
            assert_eq!(binding["stabilized_root_ordinal"], stabilized);
            for (ordinal, (step, source)) in steps.iter().zip(sources).enumerate() {
                assert_eq!(step["ordinal"], ordinal);
                assert_eq!(step["expr_formula"], source);
                let label = format!(
                    "abstract arithmetic {} binding {binding_ordinal} step {ordinal}: {source}",
                    case["case_id"].as_str().unwrap()
                );
                let expression = parse_checked_expression(&source, &registry)
                    .unwrap_or_else(|error| panic!("{label}: checked parse: {error:?}"));
                let request = PreparedEvalRequest::new(
                    FactorId::new(47_000 + step_count),
                    expression,
                    vec![ExprInput::panel(panel.clone())],
                    "CN".into(),
                    None,
                    None,
                    &registry,
                )
                .unwrap_or_else(|error| panic!("{label}: preparation: {error:?}"));
                let batch = engine
                    .evaluate_batch(&request)
                    .unwrap_or_else(|error| panic!("{label}: evaluation: {error:?}"));
                assert_rolling_reference_output(&label, step, &batch, &panel);
                // Stream wraps batch; this checks API consistency and exhaustion.
                let mut stream = engine.evaluate_stream(&request).unwrap();
                let streamed = stream
                    .advance()
                    .expect("one arithmetic stream value")
                    .unwrap();
                assert_rolling_reference_output(&label, step, &streamed, &panel);
                assert!(stream.advance().is_none(), "{label}: stream exhaustion");
                let present = batch
                    .missing()
                    .iter()
                    .filter(|reason| reason.is_none())
                    .count();
                let absent = batch.missing().len() - present;
                assert_eq!(step["present_count"], present);
                assert_eq!(step["missing_count"], absent);
                present_count += present;
                missing_count += absent;
                root_positions[0] += usize::from(ordinal == original) * present;
                root_positions[1] += usize::from(ordinal == stabilized) * present;
                println!(
                    "reference-abstract-arithmetic {}",
                    serde_json::json!({
                        "case_id": case["case_id"], "binding": binding_ordinal, "step": ordinal, "expression": source,
                        "value_f64_bits": batch.values().iter().zip(batch.missing()).map(|(value, reason)| reason.is_none().then(|| format!("{:016x}", value.to_bits()))).collect::<Vec<_>>(),
                        "missing": batch.missing(), "input_version": panel.version().fingerprint(),
                    })
                );
                step_count += 1;
            }
            binding_count += 1;
        }
    }
    assert_eq!(
        families,
        std::collections::BTreeMap::from([
            ("product", 4),
            ("ratio", 11),
            ("difference_ratio", 2),
            ("sum_denominator_ratio", 1),
            ("imbalance", 1)
        ])
    );
    assert_eq!((binding_count, step_count), (98, 308));
    assert_eq!(packet["binding_count"], binding_count);
    assert_eq!(packet["step_count"], step_count);
    assert_eq!((present_count, missing_count), (65912, 0));
    assert_eq!(root_positions, [20972, 20972]);
}

fn real_volume_reference_panel(anchor: &str) -> (Panel, DatasetRegistry) {
    real_field_panel(
        anchor,
        &["volume"],
        alfars_data::testkit::tushare_daily_two_symbols_window(
            anchor,
            Date::from_civil(2024, 1, 2).unwrap(),
            Date::from_civil(2024, 6, 14).unwrap(),
            None,
        ),
    )
}

fn volume_reference_input(panel: &Panel, registry: &DatasetRegistry) -> serde_json::Value {
    use sha2::{Digest, Sha256};

    let fields = ["volume"];
    assert_eq!(panel.version().price_basis(), PanelPriceBasis::Raw);
    assert_eq!(panel.fields(), &fields.map(FieldName::new));
    assert_eq!(panel.instruments().len(), 2);
    assert!((61..=165).contains(&panel.dates().len()));
    let dates = panel
        .dates()
        .iter()
        .map(|date| date.date().as_naive().format("%Y-%m-%d").to_string())
        .collect::<Vec<_>>();
    assert_eq!(dates.first().unwrap(), "2024-01-02");
    assert_eq!(dates.last().unwrap(), "2024-06-14");
    assert!(dates.windows(2).all(|pair| pair[0] < pair[1]));
    let instruments = panel.instruments().iter().map(|instrument| {
        let symbol = ["000001.SZ", "000002.SZ"].into_iter().find(|symbol| {
            alfars_data::storage::sources::stable_instrument_id(symbol) == *instrument
        }).expect("authentic volume instrument");
        serde_json::json!({"symbol": symbol, "instrument_id_u64": instrument.as_u64().to_string()})
    }).collect::<Vec<_>>();
    assert!(panel.instruments().windows(2).all(|pair| pair[0] < pair[1]));
    let cells = panel.dates().len() * panel.instruments().len();
    let mut planes = serde_json::Map::new();
    for name in fields {
        let field = FieldName::new(name);
        let values = panel.field_values(&field).expect("authentic volume field");
        let missing = panel
            .field_missing(&field)
            .expect("authentic volume missing plane");
        assert_eq!(values.len(), cells);
        assert_eq!(missing.len(), cells);
        assert!(missing.iter().all(Option::is_none));
        assert!(
            values
                .iter()
                .all(|value| value.is_finite() && *value >= 0.0)
        );
        planes.insert(name.into(), serde_json::json!(values.iter().zip(missing).map(|(value, reason)| {
            serde_json::json!({"value_f64_bits": format!("{:016x}", value.to_bits()), "missing_reason": reason})
        }).collect::<Vec<_>>()));
    }
    let stable = alfars_data::legacy::research::StablePanelVersion::from_runtime(
        panel.version(),
        panel.dates(),
        panel.instruments(),
        registry,
        "1d",
        None,
        None,
    )
    .expect("Data-owned volume input version");
    let wire = panel.core().to_wire();
    let wire_bytes = serde_json::to_vec(&wire).unwrap();
    let decoded_wire = serde_json::from_slice(&wire_bytes).unwrap();
    let decoded_stable: alfars_data::legacy::research::StablePanelVersion =
        serde_json::from_slice(&serde_json::to_vec(&stable).unwrap()).unwrap();
    let replay = decoded_stable
        .try_into_panel(&decoded_wire, registry)
        .expect("Data recomputes the volume carrier version");
    assert_eq!(replay.core(), panel.core());
    assert_eq!(replay.version(), panel.version());
    assert!(replay.marks().is_empty());
    let previous = reference_json(
        &crate::load_evidence_bytes("rolling-v1/carrier.json"),
        "9ce391b39993a4f22264ae5b0cd7b7b53ff83f8493620d8652414898b38624aa",
    );
    assert_eq!(serde_json::json!(dates), previous["row_axis"]["values"]);
    assert_eq!(
        serde_json::json!(instruments),
        previous["instrument_axis"]["values"]
    );
    assert_eq!(
        serde_json::json!(stable.as_of_micros),
        previous["data_query"]["as_of_micros"]
    );
    serde_json::json!({
        "schema": "expr-reference-volume-input-v1",
        "status": "candidate_for_independent_review_not_a_run_receipt",
        "data_query": {"start": "2024-01-02", "end": "2024-06-14", "frequency": "1d", "price_basis": "Raw", "fields": fields, "as_of_micros": stable.as_of_micros},
        "layout": "one row-major date/instrument plane per named field",
        "row_axis": {"values": dates}, "instrument_axis": {"values": instruments},
        "session_count": panel.dates().len(), "cells_per_field": cells,
        "field_count": fields.len(), "value_count": cells * fields.len(),
        "values": planes, "original_quality_marks": panel.marks(),
        "stable_panel_version": stable, "panel_wire": wire,
        "panel_wire_encoding": "serde_json::to_vec(PanelWire)",
        "panel_wire_bytes": wire_bytes.len(),
        "panel_wire_sha256": format!("{:x}", Sha256::digest(&wire_bytes)),
        "replayed_core_and_version_equal": true, "quality_marks_replayed": false,
        "accepted_close_axes_and_as_of_equal": true,
        "volume_unit": "shares", "vendor_volume_unit": "hand",
        "data_unit_conversion_scale": alfars_data::unit_scale("hand", "shares").expect("existing Data volume units"),
        "accepted_close_carrier_sha256": "9ce391b39993a4f22264ae5b0cd7b7b53ff83f8493620d8652414898b38624aa",
    })
}

#[test]
fn expr_reference_volume_carrier_export_roundtrips_data_owner() {
    let (panel, registry) = real_volume_reference_panel("volume reference carrier export");
    let candidate = volume_reference_input(&panel, &registry);
    let encoded = serde_json::to_string(&candidate).unwrap();
    assert!(
        encoded.len() <= 1024 * 1024,
        "bounded volume carrier export"
    );
    println!("reference-volume-input {encoded}");
}

#[test]
fn expr_reference_twenty_five_volume_candidates_match_native_python() {
    use crate::eval::PreparedEvalRequest;
    use crate::parser::parse_checked_expression;

    assert!(&crate::load_evidence_bytes("volume-v1/carrier.json").len() <= 1024 * 1024);
    assert!(&crate::load_evidence_bytes("volume-v1/packet.json").len() <= 4 * 1024 * 1024);
    let carrier = reference_json(
        &crate::load_evidence_bytes("volume-v1/carrier.json"),
        "5712b98e11cd0b4bf78dd01a01b60f2af2ba68d9b81b5b4f0e3ebb4ee30ee387",
    );
    let packet = reference_json(
        &crate::load_evidence_bytes("volume-v1/packet.json"),
        "20d1082445b266ce00437d25d2a4c598468a1fa8290e1bc4e2d75c429ff8c4fe",
    );
    let (panel, data_registry) =
        real_volume_reference_panel("twenty-five volume reference candidates");
    let actual_input = volume_reference_input(&panel, &data_registry);
    assert_eq!(actual_input, carrier, "volume complete live input identity");
    assert_eq!(
        packet["carrier_sha256"],
        "5712b98e11cd0b4bf78dd01a01b60f2af2ba68d9b81b5b4f0e3ebb4ee30ee387"
    );
    assert_eq!(packet["row_axis"], carrier["row_axis"]);
    assert_eq!(packet["instrument_axis"], carrier["instrument_axis"]);
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let cases = packet["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 25);
    assert_eq!(packet["case_count"], cases.len());
    let mut case_count = 0;
    let mut step_count = 0;
    let mut present_count = 0;
    let mut missing_count = 0;
    for kind in ["vma", "vstd", "vsump", "vsumn", "vsumd"] {
        for window in [5, 10, 20, 30, 60] {
            let case = &cases[case_count];
            assert_eq!(case["name"], format!("{kind}_{window}"));
            assert_eq!(case["kind"], kind);
            assert_eq!(case["window"], window);
            let lag = "ts_delay(1d:volume, 1)".to_string();
            let forward = format!("1d:volume - {lag}");
            let backward = format!("{lag} - 1d:volume");
            let positive = format!("ts_greater({forward}, 0)");
            let negative = format!("ts_greater({backward}, 0)");
            let positive_sum = format!("ts_sum({positive}, {window})");
            let negative_sum = format!("ts_sum({negative}, {window})");
            let absolute = format!("ts_abs({forward})");
            let absolute_sum = format!("ts_sum({absolute}, {window})");
            let denominator = format!("{absolute_sum} + 1e-12");
            let difference = format!("{positive_sum} - {negative_sum}");
            let sources = match kind {
                "vma" | "vstd" => {
                    let operator = if kind == "vma" { "ts_mean" } else { "ts_std" };
                    let primitive = format!("{operator}(1d:volume, {window})");
                    vec![
                        primitive.clone(),
                        "1d:volume + 1e-12".to_string(),
                        format!("{primitive} / (1d:volume + 1e-12)"),
                    ]
                }
                "vsump" => vec![
                    lag,
                    forward,
                    positive,
                    positive_sum.clone(),
                    absolute,
                    absolute_sum,
                    denominator.clone(),
                    format!("{positive_sum} / ({denominator})"),
                ],
                "vsumn" => vec![
                    lag,
                    backward,
                    negative,
                    negative_sum.clone(),
                    forward,
                    absolute,
                    absolute_sum,
                    denominator.clone(),
                    format!("{negative_sum} / ({denominator})"),
                ],
                "vsumd" => vec![
                    lag,
                    forward,
                    backward,
                    positive,
                    negative,
                    positive_sum,
                    negative_sum,
                    absolute,
                    absolute_sum,
                    difference.clone(),
                    denominator.clone(),
                    format!("({difference}) / ({denominator})"),
                ],
                _ => unreachable!("explicit volume roster"),
            };
            let steps = case["steps"].as_array().unwrap();
            assert_eq!(steps.len(), sources.len());
            for (ordinal, (step, source)) in steps.iter().zip(sources).enumerate() {
                assert_eq!(step["ordinal"], ordinal);
                assert_eq!(step["expr_formula"], source);
                let label = format!(
                    "volume {} step {ordinal}: {source}",
                    case["case_id"].as_str().unwrap()
                );
                let expression = parse_checked_expression(&source, &registry)
                    .unwrap_or_else(|error| panic!("{label}: checked parse: {error:?}"));
                let request = PreparedEvalRequest::new(
                    FactorId::new(48_000 + step_count),
                    expression,
                    vec![ExprInput::panel(panel.clone())],
                    "CN".into(),
                    None,
                    None,
                    &registry,
                )
                .unwrap_or_else(|error| panic!("{label}: preparation: {error:?}"));
                let batch = engine
                    .evaluate_batch(&request)
                    .unwrap_or_else(|error| panic!("{label}: evaluation: {error:?}"));
                assert_rolling_reference_output(&label, step, &batch, &panel);
                // Stream wraps batch; this is API consistency, not another oracle.
                let mut stream = engine.evaluate_stream(&request).unwrap();
                let streamed = stream.advance().expect("one volume stream value").unwrap();
                assert_rolling_reference_output(&label, step, &streamed, &panel);
                assert!(stream.advance().is_none(), "{label}: stream exhaustion");
                let present = batch
                    .missing()
                    .iter()
                    .filter(|reason| reason.is_none())
                    .count();
                let absent = batch.missing().len() - present;
                assert_eq!(step["present_count"], present);
                assert_eq!(step["missing_count"], absent);
                present_count += present;
                missing_count += absent;
                println!(
                    "reference-volume {}",
                    serde_json::json!({
                        "case_id": case["case_id"], "step": ordinal, "expression": source,
                        "value_f64_bits": batch.values().iter().zip(batch.missing()).map(|(value, reason)| reason.is_none().then(|| format!("{:016x}", value.to_bits()))).collect::<Vec<_>>(),
                        "missing": batch.missing(), "input_version": panel.version().fingerprint(),
                    })
                );
                step_count += 1;
            }
            case_count += 1;
        }
    }
    assert_eq!(step_count, 175);
    assert_eq!(packet["step_count"], step_count);
    assert_eq!((present_count, missing_count), (37140, 310));
}

fn real_price_volume_reference_panel(anchor: &str) -> (Panel, DatasetRegistry) {
    real_field_panel(
        anchor,
        &["close", "volume"],
        alfars_data::testkit::tushare_daily_two_symbols_window(
            anchor,
            Date::from_civil(2024, 1, 2).unwrap(),
            Date::from_civil(2024, 6, 14).unwrap(),
            None,
        ),
    )
}

fn price_volume_reference_input(panel: &Panel, registry: &DatasetRegistry) -> serde_json::Value {
    use sha2::{Digest, Sha256};

    let fields = ["close", "volume"];
    assert_eq!(panel.version().price_basis(), PanelPriceBasis::Raw);
    assert_eq!(panel.fields(), &fields.map(FieldName::new));
    assert_eq!(panel.instruments().len(), 2);
    assert!((61..=165).contains(&panel.dates().len()));
    let dates = panel
        .dates()
        .iter()
        .map(|date| date.date().as_naive().format("%Y-%m-%d").to_string())
        .collect::<Vec<_>>();
    assert_eq!(dates.first().unwrap(), "2024-01-02");
    assert_eq!(dates.last().unwrap(), "2024-06-14");
    assert!(dates.windows(2).all(|pair| pair[0] < pair[1]));
    let instruments = panel.instruments().iter().map(|instrument| {
        let symbol = ["000001.SZ", "000002.SZ"].into_iter().find(|symbol| {
            alfars_data::storage::sources::stable_instrument_id(symbol) == *instrument
        }).expect("authentic volume instrument");
        serde_json::json!({"symbol": symbol, "instrument_id_u64": instrument.as_u64().to_string()})
    }).collect::<Vec<_>>();
    assert!(panel.instruments().windows(2).all(|pair| pair[0] < pair[1]));
    let cells = panel.dates().len() * panel.instruments().len();
    let mut planes = serde_json::Map::new();
    for name in fields {
        let field = FieldName::new(name);
        let values = panel.field_values(&field).expect("authentic volume field");
        let missing = panel
            .field_missing(&field)
            .expect("authentic volume missing plane");
        assert_eq!(values.len(), cells);
        assert_eq!(missing.len(), cells);
        assert!(missing.iter().all(Option::is_none));
        assert!(
            values
                .iter()
                .all(|value| value.is_finite() && *value >= 0.0)
        );
        planes.insert(name.into(), serde_json::json!(values.iter().zip(missing).map(|(value, reason)| {
            serde_json::json!({"value_f64_bits": format!("{:016x}", value.to_bits()), "missing_reason": reason})
        }).collect::<Vec<_>>()));
    }
    let stable = alfars_data::legacy::research::StablePanelVersion::from_runtime(
        panel.version(),
        panel.dates(),
        panel.instruments(),
        registry,
        "1d",
        None,
        None,
    )
    .expect("Data-owned volume input version");
    let wire = panel.core().to_wire();
    let wire_bytes = serde_json::to_vec(&wire).unwrap();
    let decoded_wire = serde_json::from_slice(&wire_bytes).unwrap();
    let decoded_stable: alfars_data::legacy::research::StablePanelVersion =
        serde_json::from_slice(&serde_json::to_vec(&stable).unwrap()).unwrap();
    let replay = decoded_stable
        .try_into_panel(&decoded_wire, registry)
        .expect("Data recomputes the volume carrier version");
    assert_eq!(replay.core(), panel.core());
    assert_eq!(replay.version(), panel.version());
    assert!(replay.marks().is_empty());
    let previous = reference_json(
        &crate::load_evidence_bytes("rolling-v1/carrier.json"),
        "9ce391b39993a4f22264ae5b0cd7b7b53ff83f8493620d8652414898b38624aa",
    );
    assert_eq!(serde_json::json!(dates), previous["row_axis"]["values"]);
    assert_eq!(
        serde_json::json!(instruments),
        previous["instrument_axis"]["values"]
    );
    assert_eq!(
        serde_json::json!(stable.as_of_micros),
        previous["data_query"]["as_of_micros"]
    );
    assert_eq!(planes["close"], previous["values"]["close"]);
    let previous_volume = reference_json(
        &crate::load_evidence_bytes("volume-v1/carrier.json"),
        "5712b98e11cd0b4bf78dd01a01b60f2af2ba68d9b81b5b4f0e3ebb4ee30ee387",
    );
    assert_eq!(planes["volume"], previous_volume["values"]["volume"]);
    assert_eq!(previous["row_axis"], previous_volume["row_axis"]);
    assert_eq!(
        previous["instrument_axis"],
        previous_volume["instrument_axis"]
    );
    assert_eq!(
        previous["data_query"]["as_of_micros"],
        previous_volume["data_query"]["as_of_micros"]
    );
    serde_json::json!({
        "schema": "expr-reference-price-volume-input-v1",
        "status": "candidate_for_independent_review_not_a_run_receipt",
        "data_query": {"start": "2024-01-02", "end": "2024-06-14", "frequency": "1d", "price_basis": "Raw", "fields": fields, "as_of_micros": stable.as_of_micros},
        "layout": "one row-major date/instrument plane per named field",
        "row_axis": {"values": dates}, "instrument_axis": {"values": instruments},
        "session_count": panel.dates().len(), "cells_per_field": cells,
        "field_count": fields.len(), "value_count": cells * fields.len(),
        "values": planes, "original_quality_marks": panel.marks(),
        "stable_panel_version": stable, "panel_wire": wire,
        "panel_wire_encoding": "serde_json::to_vec(PanelWire)",
        "panel_wire_bytes": wire_bytes.len(),
        "panel_wire_sha256": format!("{:x}", Sha256::digest(&wire_bytes)),
        "replayed_core_and_version_equal": true, "quality_marks_replayed": false,
        "accepted_close_values_axes_and_as_of_equal": true,
        "accepted_volume_values_axes_and_as_of_equal": true,
        "accepted_volume_carrier_sha256": "5712b98e11cd0b4bf78dd01a01b60f2af2ba68d9b81b5b4f0e3ebb4ee30ee387",
        "volume_unit": "shares", "vendor_volume_unit": "hand",
        "data_unit_conversion_scale": alfars_data::unit_scale("hand", "shares").expect("existing Data volume units"),
        "accepted_close_carrier_sha256": "9ce391b39993a4f22264ae5b0cd7b7b53ff83f8493620d8652414898b38624aa",
    })
}

#[test]
fn expr_reference_price_volume_carrier_export_roundtrips_data_owner() {
    let (panel, registry) =
        real_price_volume_reference_panel("price-volume reference carrier export");
    let candidate = price_volume_reference_input(&panel, &registry);
    let encoded = serde_json::to_string(&candidate).unwrap();
    assert!(
        encoded.len() <= 1024 * 1024,
        "bounded volume carrier export"
    );
    println!("reference-price-volume-input {encoded}");
}

fn assert_price_volume_reference_output(
    label: &str,
    step: &serde_json::Value,
    value: &FactorValue,
    panel: &Panel,
) {
    assert_eq!(value.dates(), panel.dates(), "{label}: date axis");
    assert_eq!(
        value.instruments(),
        panel.instruments(),
        "{label}: instrument axis"
    );
    let bits = step["value_f64_bits"].as_array().unwrap();
    let missing = step["missing"].as_array().unwrap();
    let cells = panel.dates().len() * panel.instruments().len();
    assert_eq!(bits.len(), cells, "{label}: native cell count");
    assert_eq!(missing.len(), cells, "{label}: native mask count");
    assert_eq!(value.values().len(), cells, "{label}: output cell count");
    assert_eq!(value.missing().len(), cells, "{label}: output mask count");
    // Check the entire missing plane first. A missing NaN payload is not a
    // numeric expectation; only present binary64 outputs are compared below.
    for (index, reason) in value.missing().iter().enumerate() {
        let date = panel.dates()[index / panel.instruments().len()]
            .date()
            .as_naive();
        let instrument = panel.instruments()[index % panel.instruments().len()].as_u64();
        assert_eq!(
            serde_json::to_value(reason).unwrap(),
            missing[index],
            "{label}: first differing missing cell={index}, date={date}, instrument={instrument}"
        );
        assert_eq!(
            bits[index].is_null(),
            reason.is_some(),
            "{label}: null bit encoding at {index}"
        );
    }
    for (index, actual) in value.values().iter().enumerate() {
        if value.missing()[index].is_some() {
            continue;
        }
        let date = panel.dates()[index / panel.instruments().len()]
            .date()
            .as_naive();
        let instrument = panel.instruments()[index % panel.instruments().len()].as_u64();
        let expected_bits = u64::from_str_radix(bits[index].as_str().unwrap(), 16).unwrap();
        let expected = f64::from_bits(expected_bits);
        let rule = &step["comparator"];
        assert!(
            actual.is_finite() && expected.is_finite(),
            "{label}: finite present values"
        );
        let boundary = [-1.0, 0.0, 1.0].contains(actual) || [-1.0, 0.0, 1.0].contains(&expected);
        let scalar_ols = rule["kind"] == "scalar_ols_approx";
        if scalar_ols {
            assert_eq!(rule["tolerance"].as_f64(), Some(1e-12));
        }
        if rule["kind"] == "exact_bits" || (boundary && !scalar_ols) {
            assert_eq!(
                actual.to_bits(),
                expected_bits,
                "{label}: exact cell={index}, date={date}, instrument={instrument}"
            );
        } else {
            let tolerance = rule["tolerance"].as_f64().unwrap();
            assert!(tolerance == 1e-12 || tolerance == 2e-14);
            assert!(
                (actual - expected).abs() <= tolerance * expected.abs().max(1.0),
                "{label}: approximate cell={index}, date={date}, instrument={instrument}, actual={actual:?}, native={expected:?}"
            );
        }
    }
}

#[test]
fn expr_reference_fifteen_price_volume_candidates_match_native_python() {
    fn sources_len(kind: &str) -> usize {
        match kind {
            "wvma" => 9,
            "corr" => 3,
            "cord" => 7,
            _ => unreachable!(),
        }
    }
    use crate::eval::PreparedEvalRequest;
    use crate::parser::parse_checked_expression;

    assert!(&crate::load_evidence_bytes("price-volume-v1/carrier.json").len() <= 1024 * 1024);
    assert!(&crate::load_evidence_bytes("price-volume-v1/packet.json").len() <= 4 * 1024 * 1024);
    let carrier = reference_json(
        &crate::load_evidence_bytes("price-volume-v1/carrier.json"),
        "d67a91d5e5b860eb86dfde63764d7cf7c1c42d041b7d67e92ac625713a954381",
    );
    let packet = reference_json(
        &crate::load_evidence_bytes("price-volume-v1/packet.json"),
        "462c90bd623fdc33b41add767ec02faf3957b9a62c2996f6e40d06c0dfc31689",
    );
    let (panel, data_registry) =
        real_price_volume_reference_panel("fifteen joint price-volume reference candidates");
    let actual_input = price_volume_reference_input(&panel, &data_registry);
    assert_eq!(actual_input, carrier, "volume complete live input identity");
    assert_eq!(
        packet["carrier_sha256"],
        "d67a91d5e5b860eb86dfde63764d7cf7c1c42d041b7d67e92ac625713a954381"
    );
    assert_eq!(packet["row_axis"], carrier["row_axis"]);
    assert_eq!(packet["instrument_axis"], carrier["instrument_axis"]);
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let cases = packet["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 15);
    assert_eq!(packet["case_count"], cases.len());
    let mut case_count = 0;
    let mut step_count = 0;
    let mut present_count = 0;
    let mut missing_count = 0;
    for kind in ["wvma", "corr", "cord"] {
        for window in [5, 10, 20, 30, 60] {
            let case = &cases[case_count];
            assert_eq!(case["name"], format!("{kind}_{window}"));
            assert_eq!(case["kind"], kind);
            assert_eq!(case["window"], window);
            let lag_close = "ts_delay(1d:close, 1)".to_string();
            let ratio = format!("1d:close / {lag_close}");
            let sources = match kind {
                "wvma" => {
                    let change = format!("{ratio} - 1");
                    let absolute = format!("ts_abs({change})");
                    let weighted = format!("{absolute} * 1d:volume");
                    let std = format!("ts_std({weighted}, {window})");
                    let mean = format!("ts_mean({weighted}, {window})");
                    let denominator = format!("{mean} + 1e-12");
                    vec![
                        lag_close,
                        ratio,
                        change,
                        absolute,
                        weighted,
                        std.clone(),
                        mean,
                        denominator.clone(),
                        format!("{std} / ({denominator})"),
                    ]
                }
                "corr" => vec![
                    "1d:volume + 1".to_string(),
                    "ts_log(1d:volume + 1)".to_string(),
                    format!("ts_corr(1d:close, ts_log(1d:volume + 1), {window})"),
                ],
                "cord" => {
                    let lag_volume = "ts_delay(1d:volume, 1)".to_string();
                    let volume_ratio = format!("1d:volume / {lag_volume}");
                    let log_input = format!("{volume_ratio} + 1");
                    let log = format!("ts_log({log_input})");
                    vec![
                        lag_close,
                        ratio.clone(),
                        lag_volume,
                        volume_ratio,
                        log_input,
                        log.clone(),
                        format!("ts_corr({ratio}, {log}, {window})"),
                    ]
                }
                _ => unreachable!("explicit joint price/volume roster"),
            };
            let steps = case["steps"].as_array().unwrap();
            assert_eq!(steps.len(), sources.len());
            for (ordinal, (step, source)) in steps.iter().zip(sources).enumerate() {
                assert_eq!(step["ordinal"], ordinal);
                assert_eq!(step["expr_formula"], source);
                let approximate = kind != "wvma" && ordinal >= sources_len(kind) - 2;
                let expected_rule = if approximate {
                    serde_json::json!({"kind": "relative_or_absolute_with_exact_boundaries", "tolerance": 1e-12, "exact_values": [-1.0, 0.0, 1.0]})
                } else {
                    serde_json::json!({"kind": "exact_bits", "tolerance": 0.0})
                };
                assert_eq!(step["comparator"], expected_rule);
                let label = format!(
                    "volume {} step {ordinal}: {source}",
                    case["case_id"].as_str().unwrap()
                );
                let expression = parse_checked_expression(&source, &registry)
                    .unwrap_or_else(|error| panic!("{label}: checked parse: {error:?}"));
                let request = PreparedEvalRequest::new(
                    FactorId::new(49_000 + step_count),
                    expression,
                    vec![ExprInput::panel(panel.clone())],
                    "CN".into(),
                    None,
                    None,
                    &registry,
                )
                .unwrap_or_else(|error| panic!("{label}: preparation: {error:?}"));
                let batch = engine
                    .evaluate_batch(&request)
                    .unwrap_or_else(|error| panic!("{label}: evaluation: {error:?}"));
                assert_price_volume_reference_output(&label, step, &batch, &panel);
                // Stream wraps batch; this is API consistency, not another oracle.
                let mut stream = engine.evaluate_stream(&request).unwrap();
                let streamed = stream.advance().expect("one volume stream value").unwrap();
                assert_price_volume_reference_output(&label, step, &streamed, &panel);
                assert!(stream.advance().is_none(), "{label}: stream exhaustion");
                assert_eq!(batch.input_version, *panel.version());
                assert_eq!(batch.marks, panel.marks());
                assert_eq!(streamed.input_version, batch.input_version);
                assert_eq!(streamed.marks, batch.marks);
                assert_eq!(
                    streamed.expression.canonical(),
                    batch.expression.canonical()
                );
                assert_eq!(streamed.instance_fingerprint, batch.instance_fingerprint);
                assert_eq!(
                    streamed
                        .values()
                        .iter()
                        .map(|x| x.to_bits())
                        .collect::<Vec<_>>(),
                    batch
                        .values()
                        .iter()
                        .map(|x| x.to_bits())
                        .collect::<Vec<_>>()
                );
                let present = batch
                    .missing()
                    .iter()
                    .filter(|reason| reason.is_none())
                    .count();
                let absent = batch.missing().len() - present;
                assert_eq!(step["present_count"], present);
                assert_eq!(step["missing_count"], absent);
                present_count += present;
                missing_count += absent;
                println!(
                    "reference-price-volume {}",
                    serde_json::json!({
                        "case_id": case["case_id"], "step": ordinal, "expression": source,
                        "value_f64_bits": batch.values().iter().zip(batch.missing()).map(|(value, reason)| reason.is_none().then(|| format!("{:016x}", value.to_bits()))).collect::<Vec<_>>(),
                        "missing": batch.missing(), "input_version": batch.input_version.fingerprint(),
                        "comparator": step["comparator"], "quality_marks": batch.marks, "canonical": batch.expression.canonical(), "instance_fingerprint": batch.instance_fingerprint,
                    })
                );
                step_count += 1;
            }
            case_count += 1;
        }
    }
    assert_eq!(step_count, 95);
    assert_eq!(packet["step_count"], step_count);
    assert_eq!((present_count, missing_count), (20130, 200));
}

fn lag_reference_sources(case: &serde_json::Value, fields: &[&str]) -> (Vec<String>, usize) {
    let family = case["family"].as_str().unwrap();
    let periods = case["periods"].as_u64().unwrap();
    assert!([1, 3, 4, 12, 20].contains(&periods));
    let a = format!("1d:{}", fields[0]);
    match family {
        "ratio" | "difference" | "vroc" => {
            assert_eq!(fields.len(), 1);
            let lag = format!("ts_delay({a}, {periods})");
            let change = format!("{a} - {lag}");
            let mut sources = vec![lag.clone(), change.clone()];
            if family == "difference" {
                return (sources, 1);
            }
            let original_abs = case["original_absolute_denominator"].as_bool().unwrap();
            let unified_abs = case["unified_absolute_denominator"].as_bool().unwrap();
            assert!(!original_abs || unified_abs);
            let original_base = if original_abs {
                let absolute = format!("abs({lag})");
                sources.push(absolute.clone());
                absolute
            } else {
                lag.clone()
            };
            let original = format!("({change}) / {original_base}");
            sources.push(original.clone());
            if family == "vroc" {
                assert_eq!(periods, 20);
                sources.push(format!("({original}) * 100"));
            }
            let original_ordinal = sources.len() - 1;
            let base = if unified_abs && !original_abs {
                let absolute = format!("abs({lag})");
                sources.push(absolute.clone());
                absolute
            } else {
                original_base
            };
            let denominator = format!("{base} + 1e-12");
            let stabilized = format!("({change}) / ({denominator})");
            sources.extend([denominator, stabilized.clone()]);
            if family == "vroc" {
                sources.push(format!("({stabilized}) * 100"));
            }
            (sources, original_ordinal)
        }
        "average_assets_ratio" => {
            assert_eq!((fields.len(), periods), (2, 4));
            let b = format!("1d:{}", fields[1]);
            let lag = format!("ts_delay({b}, 4)");
            let sum = format!("{b} + {lag}");
            let mean = format!("({sum}) / 2");
            let original = format!("{a} / ({mean})");
            let denominator = format!("({mean}) + 1e-12");
            let stabilized = format!("{a} / ({denominator})");
            (vec![lag, sum, mean, original, denominator, stabilized], 3)
        }
        "lag_denominator_ratio" => {
            assert_eq!((fields.len(), periods), (3, 1));
            let b = format!("1d:{}", fields[1]);
            let c = format!("1d:{}", fields[2]);
            let lag = format!("ts_delay({c}, 1)");
            let change = format!("{a} - {b}");
            let original = format!("({change}) / {lag}");
            let denominator = format!("{lag} + 1e-12");
            let stabilized = format!("({change}) / ({denominator})");
            (vec![lag, change, original, denominator, stabilized], 2)
        }
        _ => panic!("unreviewed lag arithmetic family"),
    }
}

#[test]
fn expr_reference_seventeen_lag_arithmetic_candidates_match_native_python() {
    use crate::eval::PreparedEvalRequest;
    use crate::parser::parse_checked_expression;

    let extrema_bytes = &crate::load_evidence_bytes("extrema-v1/carrier.json");
    let volume_bytes = &crate::load_evidence_bytes("volume-v1/carrier.json");
    let packet_bytes = &crate::load_evidence_bytes("lag-arithmetic-v1/packet.json");
    assert!(extrema_bytes.len() <= 1024 * 1024 && volume_bytes.len() <= 1024 * 1024);
    assert!(packet_bytes.len() <= 4 * 1024 * 1024);
    let extrema = reference_json(
        extrema_bytes,
        "54aeb4966b5471abdbf763eed15b571ad82db8ede66116a7d49f8eb7bd89d64a",
    );
    let volume = reference_json(
        volume_bytes,
        "5712b98e11cd0b4bf78dd01a01b60f2af2ba68d9b81b5b4f0e3ebb4ee30ee387",
    );
    let packet = reference_json(
        packet_bytes,
        "9a60377babb3f25688e2e2a0f41c5e5012f5057ce52f3e68c6c86fcfe05260e1",
    );
    let (extrema_panel, extrema_registry) = real_extrema_reference_panel("lag abstract operands");
    let (volume_panel, volume_registry) = real_volume_reference_panel("lag actual volume");
    assert_eq!(
        extrema_reference_input(&extrema_panel, &extrema_registry),
        extrema
    );
    assert_eq!(
        volume_reference_input(&volume_panel, &volume_registry),
        volume
    );
    for carrier in [&extrema, &volume] {
        assert_eq!(packet["row_axis"], carrier["row_axis"]);
        assert_eq!(packet["instrument_axis"], carrier["instrument_axis"]);
    }
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let cases = packet["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 17);
    assert_eq!(packet["case_count"], 17);
    let mut ids = std::collections::BTreeSet::new();
    let mut families = std::collections::BTreeMap::new();
    let mut binding_count = 0;
    let mut step_count = 0;
    let mut present_count = 0;
    let mut missing_count = 0;
    let mut roots = (0, 0, 0);
    for case in cases {
        assert!(ids.insert(case["case_id"].as_str().unwrap()));
        let family = case["family"].as_str().unwrap();
        *families.entry(family).or_insert(0) += 1;
        let roles: Vec<_> = case["roles"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_str().unwrap())
            .collect();
        let role_count = match family {
            "ratio" | "difference" | "vroc" => 1,
            "average_assets_ratio" => 2,
            "lag_denominator_ratio" => 3,
            _ => panic!("unreviewed lag family"),
        };
        assert_eq!(roles.len(), role_count);
        let (carrier_name, carrier, panel) = if family == "vroc" {
            assert_eq!(roles, ["volume"]);
            ("volume-v1", &volume, &volume_panel)
        } else {
            ("extrema-v1", &extrema, &extrema_panel)
        };
        assert_eq!(case["carrier"], carrier_name);
        let mut expected_fields = Vec::new();
        if family == "vroc" {
            expected_fields.push(vec!["volume"]);
        } else {
            for a in ["close", "high", "low"] {
                if role_count == 1 {
                    expected_fields.push(vec![a]);
                    continue;
                }
                for b in ["close", "high", "low"] {
                    if a == b {
                        continue;
                    }
                    if role_count == 2 {
                        expected_fields.push(vec![a, b]);
                    } else {
                        for c in ["close", "high", "low"] {
                            if c != a && c != b {
                                expected_fields.push(vec![a, b, c]);
                            }
                        }
                    }
                }
            }
        }
        let bindings = case["bindings"].as_array().unwrap();
        assert_eq!(bindings.len(), expected_fields.len());
        for (binding_ordinal, (binding, fields)) in bindings.iter().zip(expected_fields).enumerate()
        {
            assert_eq!(binding["ordinal"], binding_ordinal);
            let mapping: std::collections::BTreeMap<_, _> =
                roles.iter().copied().zip(fields.iter().copied()).collect();
            assert_eq!(
                binding["physical_fields_by_logical_role"],
                serde_json::to_value(mapping).unwrap()
            );
            assert_eq!(
                binding["carrier_sha256"],
                packet["carrier_sha256"][carrier_name]
            );
            assert_eq!(
                binding["input_version"],
                carrier["stable_panel_version"]["fingerprint"]
            );
            let (sources, original) = lag_reference_sources(case, &fields);
            let steps = binding["steps"].as_array().unwrap();
            assert_eq!(steps.len(), sources.len());
            let stabilized = steps.len() - 1;
            assert_eq!(binding["original_root_ordinal"], original);
            assert_eq!(binding["stabilized_root_ordinal"], stabilized);
            for (ordinal, (step, source)) in steps.iter().zip(sources).enumerate() {
                assert_eq!(step["ordinal"], ordinal);
                assert_eq!(step["expr_formula"], source);
                let label = format!(
                    "lag {} binding {binding_ordinal} step {ordinal}: {source}",
                    case["case_id"].as_str().unwrap()
                );
                let expression = parse_checked_expression(&source, &registry)
                    .unwrap_or_else(|error| panic!("{label}: checked parse: {error:?}"));
                let canonical = expression.canonical().to_owned();
                let request = PreparedEvalRequest::new(
                    FactorId::new(50_000 + step_count),
                    expression,
                    vec![ExprInput::panel(panel.clone())],
                    "CN".into(),
                    None,
                    None,
                    &registry,
                )
                .unwrap_or_else(|error| panic!("{label}: preparation: {error:?}"));
                let batch = engine
                    .evaluate_batch(&request)
                    .unwrap_or_else(|error| panic!("{label}: evaluation: {error:?}"));
                assert_rolling_reference_output(&label, step, &batch, panel);
                assert_eq!(batch.input_version, *panel.version());
                assert_eq!(batch.marks, panel.marks());
                assert_eq!(batch.expression.canonical(), canonical);
                // Stream wraps batch; it checks API consistency and exhaustion.
                let mut stream = engine.evaluate_stream(&request).unwrap();
                let streamed = stream.advance().expect("one lag stream value").unwrap();
                assert_rolling_reference_output(&label, step, &streamed, panel);
                assert!(stream.advance().is_none(), "{label}: stream exhaustion");
                assert_eq!(streamed.input_version, batch.input_version);
                assert_eq!(streamed.marks, batch.marks);
                assert_eq!(
                    streamed.expression.canonical(),
                    batch.expression.canonical()
                );
                assert_eq!(streamed.instance_fingerprint, batch.instance_fingerprint);
                assert_eq!(
                    streamed
                        .values()
                        .iter()
                        .map(|x| x.to_bits())
                        .collect::<Vec<_>>(),
                    batch
                        .values()
                        .iter()
                        .map(|x| x.to_bits())
                        .collect::<Vec<_>>()
                );
                let present = batch
                    .missing()
                    .iter()
                    .filter(|reason| reason.is_none())
                    .count();
                let absent = batch.missing().len() - present;
                assert_eq!(step["present_count"], present);
                assert_eq!(step["missing_count"], absent);
                present_count += present;
                missing_count += absent;
                if ordinal == original || ordinal == stabilized {
                    roots.0 += 1;
                    roots.1 += present;
                    roots.2 += absent;
                }
                println!(
                    "reference-lag-arithmetic {}",
                    serde_json::json!({
                        "case_id": case["case_id"], "binding": binding_ordinal, "step": ordinal, "expression": source,
                        "value_f64_bits": batch.values().iter().zip(batch.missing()).map(|(value, reason)| reason.is_none().then(|| format!("{:016x}", value.to_bits()))).collect::<Vec<_>>(),
                        "missing": batch.missing(), "input_version": batch.input_version.fingerprint(),
                        "quality_marks": batch.marks, "canonical": batch.expression.canonical(), "instance_fingerprint": batch.instance_fingerprint,
                    })
                );
                step_count += 1;
            }
            binding_count += 1;
        }
    }
    assert_eq!(
        families,
        std::collections::BTreeMap::from([
            ("ratio", 8),
            ("difference", 4),
            ("average_assets_ratio", 3),
            ("lag_denominator_ratio", 1),
            ("vroc", 1),
        ])
    );
    assert_eq!((binding_count, step_count), (61, 310));
    assert_eq!(packet["binding_count"], binding_count);
    assert_eq!(packet["step_count"], step_count);
    assert_eq!((present_count, missing_count), (63642, 2698));
    assert_eq!(
        (
            packet["present_count"].as_u64().unwrap(),
            packet["missing_count"].as_u64().unwrap()
        ),
        (63642, 2698)
    );
    assert_eq!(roots, (110, 22596, 944));
    assert_eq!(
        (
            packet["root_present_count"].as_u64().unwrap(),
            packet["root_missing_count"].as_u64().unwrap()
        ),
        (22596, 944)
    );
}

fn mean_delta_log_reference_sources(case: &serde_json::Value, fields: &[&str]) -> Vec<String> {
    let a = format!("1d:{}", fields[0]);
    match case["family"].as_str().unwrap() {
        "delta" => vec![format!("ts_delay({a}, 20)"), format!("ts_delta({a}, 20)")],
        "signed_delta" => {
            let b = format!("1d:{}", fields[1]);
            let dv = format!("ts_delta({b}, 1)");
            let dc = format!("ts_delta({a}, 1)");
            let sign = format!("sign({dv})");
            let negative = format!("-1 * {dc}");
            vec![
                format!("ts_delay({b}, 1)"),
                dv,
                sign.clone(),
                format!("ts_delay({a}, 1)"),
                dc,
                negative.clone(),
                format!("{sign} * ({negative})"),
            ]
        }
        "bias" => {
            let mean = format!("ts_mean({a}, 6)");
            let change = format!("{a} - {mean}");
            let numerator = format!("100 * ({change})");
            let denominator = format!("{mean} + 1e-12");
            let original = format!("{numerator} / {mean}");
            let stabilized = format!("{numerator} / ({denominator})");
            vec![mean, change, numerator, original, denominator, stabilized]
        }
        "mean_sum" => {
            let mut means: Vec<_> = [3, 6, 12, 20]
                .iter()
                .map(|window| format!("ts_mean({a}, {window})"))
                .collect();
            let pair = format!("{} + {}", means[0], means[1]);
            let triple = format!("{pair} + {}", means[2]);
            let total = format!("{triple} + {}", means[3]);
            let result = format!("({total}) / 4");
            means.extend([pair, triple, total, result]);
            means
        }
        "log_product" => {
            let b = format!("1d:{}", fields[1]);
            let product = format!("{a} * {b}");
            let original = format!("log({product})");
            if matches!(
                case["name"].as_str().unwrap(),
                "log_float_cap" | "log_float_marketcap"
            ) {
                let guarded = format!("{product} + 1e-12");
                let stabilized = format!("log({guarded})");
                vec![product, original, guarded, stabilized]
            } else {
                vec![product, original]
            }
        }
        _ => panic!("unreviewed mean/delta/log family"),
    }
}

#[test]
fn expr_reference_nine_mean_delta_log_candidates_match_native_python() {
    use crate::eval::PreparedEvalRequest;
    use crate::parser::parse_checked_expression;

    let extrema_bytes = &crate::load_evidence_bytes("extrema-v1/carrier.json");
    let joint_bytes = &crate::load_evidence_bytes("price-volume-v1/carrier.json");
    let packet_bytes = &crate::load_evidence_bytes("mean-delta-log-v1/packet.json");
    assert!(extrema_bytes.len() <= 1024 * 1024 && joint_bytes.len() <= 1024 * 1024);
    assert!(packet_bytes.len() <= 4 * 1024 * 1024);
    let extrema = reference_json(
        extrema_bytes,
        "54aeb4966b5471abdbf763eed15b571ad82db8ede66116a7d49f8eb7bd89d64a",
    );
    let joint = reference_json(
        joint_bytes,
        "d67a91d5e5b860eb86dfde63764d7cf7c1c42d041b7d67e92ac625713a954381",
    );
    let packet = reference_json(
        packet_bytes,
        "b169ddddb1b60dcb09405002fa9bdcca1d2837399c6f18b9d1d15423c66dddbb",
    );
    let (extrema_panel, extrema_registry) =
        real_extrema_reference_panel("mean/delta/log price operands");
    let (joint_panel, joint_registry) =
        real_price_volume_reference_panel("Alpha12 actual price/volume");
    assert_eq!(
        extrema_reference_input(&extrema_panel, &extrema_registry),
        extrema
    );
    assert_eq!(
        price_volume_reference_input(&joint_panel, &joint_registry),
        joint
    );
    for carrier in [&extrema, &joint] {
        assert_eq!(packet["row_axis"], carrier["row_axis"]);
        assert_eq!(packet["instrument_axis"], carrier["instrument_axis"]);
    }
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let cases = packet["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 9);
    assert_eq!(packet["case_count"], 9);
    let mut ids = std::collections::BTreeSet::new();
    let mut families = std::collections::BTreeMap::new();
    let mut binding_count = 0;
    let mut step_count = 0;
    let mut present_count = 0;
    let mut missing_count = 0;
    let mut approximate_count = 0;
    let mut partial_count = 0;
    let mut roots = (0, 0, 0);
    for case in cases {
        assert!(ids.insert(case["case_id"].as_str().unwrap()));
        let family = case["family"].as_str().unwrap();
        *families.entry(family).or_insert(0) += 1;
        let roles: Vec<_> = case["roles"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_str().unwrap())
            .collect();
        assert_eq!(roles[0], "close");
        let (carrier_name, carrier, panel, expected_fields) = if family == "signed_delta" {
            assert_eq!(roles, ["close", "volume"]);
            (
                "price-volume-v1",
                &joint,
                &joint_panel,
                vec![vec!["close", "volume"]],
            )
        } else if family == "log_product" {
            assert_eq!(roles.len(), 2);
            assert!(matches!(roles[1], "float_shares" | "total_shares"));
            (
                "extrema-v1",
                &extrema,
                &extrema_panel,
                vec![vec!["close", "high"], vec!["close", "low"]],
            )
        } else {
            assert_eq!(roles, ["close"]);
            ("extrema-v1", &extrema, &extrema_panel, vec![vec!["close"]])
        };
        assert_eq!(case["carrier"], carrier_name);
        let bindings = case["bindings"].as_array().unwrap();
        assert_eq!(bindings.len(), expected_fields.len());
        for (binding_ordinal, (binding, fields)) in bindings.iter().zip(expected_fields).enumerate()
        {
            assert_eq!(binding["ordinal"], binding_ordinal);
            let mapping: std::collections::BTreeMap<_, _> =
                roles.iter().copied().zip(fields.iter().copied()).collect();
            assert_eq!(
                binding["physical_fields_by_logical_role"],
                serde_json::to_value(mapping).unwrap()
            );
            assert_eq!(
                binding["carrier_sha256"],
                packet["carrier_sha256"][carrier_name]
            );
            assert_eq!(
                binding["input_version"],
                carrier["stable_panel_version"]["fingerprint"]
            );
            let sources = mean_delta_log_reference_sources(case, &fields);
            let steps = binding["steps"].as_array().unwrap();
            assert_eq!(sources.len(), steps.len());
            let original = match family {
                "bias" => 3,
                "log_product" => 1,
                _ => steps.len() - 1,
            };
            let stabilized = steps.len() - 1;
            assert_eq!(binding["original_root_ordinal"], original);
            assert_eq!(binding["stabilized_root_ordinal"], stabilized);
            let histories = match family {
                "delta" => vec![21; 2],
                "signed_delta" => vec![2; 7],
                "bias" => vec![6; 6],
                "mean_sum" => vec![3, 6, 12, 20, 6, 12, 20, 20],
                "log_product" => vec![1; steps.len()],
                _ => panic!("unreviewed history requirement"),
            };
            for (ordinal, ((step, source), history)) in
                steps.iter().zip(sources).zip(histories).enumerate()
            {
                assert_eq!(step["ordinal"], ordinal);
                assert_eq!(step["expr_formula"], source);
                assert_eq!(step["complete_history_observations"], history);
                let approximate = family == "log_product" && [1, 3].contains(&ordinal);
                let rule = if approximate {
                    serde_json::json!({"kind":"relative_or_absolute_with_exact_boundaries", "tolerance":1e-12, "exact_values":[-1.0,0.0,1.0]})
                } else {
                    serde_json::json!({"kind":"exact_bits", "tolerance":0.0})
                };
                assert_eq!(step["comparator"], rule);
                let label = format!(
                    "mean/delta/log {} binding {binding_ordinal} step {ordinal}: {source}",
                    case["case_id"].as_str().unwrap()
                );
                let expression = parse_checked_expression(&source, &registry)
                    .unwrap_or_else(|error| panic!("{label}: checked parse: {error:?}"));
                let canonical = expression.canonical().to_owned();
                let request = PreparedEvalRequest::new(
                    FactorId::new(51_000 + step_count),
                    expression,
                    vec![ExprInput::panel(panel.clone())],
                    "CN".into(),
                    None,
                    None,
                    &registry,
                )
                .unwrap_or_else(|error| panic!("{label}: preparation: {error:?}"));
                let batch = engine
                    .evaluate_batch(&request)
                    .unwrap_or_else(|error| panic!("{label}: evaluation: {error:?}"));
                assert_price_volume_reference_output(&label, step, &batch, panel);
                assert_eq!(batch.input_version, *panel.version());
                assert_eq!(batch.marks, panel.marks());
                assert_eq!(batch.expression.canonical(), canonical);
                // Streaming wraps batch; verify API consistency and exhaustion.
                let mut stream = engine.evaluate_stream(&request).unwrap();
                let streamed = stream.advance().expect("one mean/delta/log value").unwrap();
                assert_price_volume_reference_output(&label, step, &streamed, panel);
                assert!(stream.advance().is_none(), "{label}: stream exhaustion");
                assert_eq!(streamed.input_version, batch.input_version);
                assert_eq!(streamed.marks, batch.marks);
                assert_eq!(
                    streamed.expression.canonical(),
                    batch.expression.canonical()
                );
                assert_eq!(streamed.instance_fingerprint, batch.instance_fingerprint);
                assert_eq!(
                    streamed
                        .values()
                        .iter()
                        .map(|x| x.to_bits())
                        .collect::<Vec<_>>(),
                    batch
                        .values()
                        .iter()
                        .map(|x| x.to_bits())
                        .collect::<Vec<_>>()
                );
                let present = batch
                    .missing()
                    .iter()
                    .filter(|reason| reason.is_none())
                    .count();
                let absent = batch.missing().len() - present;
                let partial = batch
                    .missing()
                    .chunks(panel.instruments().len())
                    .take(history - 1)
                    .flatten()
                    .filter(|reason| reason.is_none())
                    .count();
                assert_eq!(step["present_count"], present);
                assert_eq!(step["missing_count"], absent);
                assert_eq!(step["partial_window_present_count"], partial);
                assert_eq!(step["mature_present_count"], present - partial);
                present_count += present;
                missing_count += absent;
                partial_count += partial;
                approximate_count += usize::from(approximate) * present;
                if ordinal == original || ordinal == stabilized {
                    roots.0 += 1;
                    roots.1 += present;
                    roots.2 += absent;
                }
                println!(
                    "reference-mean-delta-log {}",
                    serde_json::json!({
                        "case_id":case["case_id"], "binding":binding_ordinal, "step":ordinal, "expression":source,
                        "value_f64_bits":batch.values().iter().zip(batch.missing()).map(|(value,reason)|reason.is_none().then(||format!("{:016x}",value.to_bits()))).collect::<Vec<_>>(),
                        "missing":batch.missing(), "input_version":batch.input_version.fingerprint(), "quality_marks":batch.marks,
                        "canonical":batch.expression.canonical(), "instance_fingerprint":batch.instance_fingerprint, "comparator":rule,
                        "partial_window_present_count":partial,
                    })
                );
                step_count += 1;
            }
            binding_count += 1;
        }
    }
    assert_eq!(
        families,
        std::collections::BTreeMap::from([
            ("delta", 1),
            ("signed_delta", 1),
            ("bias", 1),
            ("mean_sum", 2),
            ("log_product", 4)
        ])
    );
    assert_eq!((binding_count, step_count), (13, 55));
    assert_eq!(packet["binding_count"], binding_count);
    assert_eq!(packet["step_count"], step_count);
    assert_eq!((present_count, missing_count), (11676, 94));
    assert_eq!((approximate_count, partial_count), (2568, 424));
    assert_eq!(roots, (18, 3810, 42));
}

fn cci_diagnostic_reference_sources() -> Vec<String> {
    let pair = "1d:high + 1d:low".to_owned();
    let total = format!("{pair} + 1d:close");
    let typical = format!("({total}) / 3");
    let mean = format!("ts_mean({typical}, 20)");
    let residual = format!("({typical}) - {mean}");
    let absolute = format!("abs({residual})");
    let mad = format!("ts_mean({absolute}, 20)");
    let scaled = format!("0.015 * {mad}");
    let denominator = format!("{scaled} + 1e-12");
    let root = format!("({residual}) / ({denominator})");
    vec![
        pair,
        total,
        typical,
        mean,
        residual,
        absolute,
        mad,
        scaled,
        denominator,
        root,
    ]
}

#[test]
fn expr_reference_cci_unified_diagnostic_matches_native_python() {
    use crate::eval::PreparedEvalRequest;
    use crate::parser::parse_checked_expression;

    let carrier_bytes = &crate::load_evidence_bytes("extrema-v1/carrier.json");
    let packet_bytes = &crate::load_evidence_bytes("cci-diagnostic-v1/packet.json");
    assert!(carrier_bytes.len() <= 1024 * 1024 && packet_bytes.len() <= 4 * 1024 * 1024);
    let carrier = reference_json(
        carrier_bytes,
        "54aeb4966b5471abdbf763eed15b571ad82db8ede66116a7d49f8eb7bd89d64a",
    );
    let packet = reference_json(
        packet_bytes,
        "505f94d9d07aa8f22e706ed5422f75352328b3fc6385847aa3419c53d28de59a",
    );
    let (panel, data_registry) = real_extrema_reference_panel("CCI unified translation diagnosis");
    assert_eq!(extrema_reference_input(&panel, &data_registry), carrier);
    assert_eq!(packet["row_axis"], carrier["row_axis"]);
    assert_eq!(packet["instrument_axis"], carrier["instrument_axis"]);
    assert_eq!(
        packet["input_version"],
        carrier["stable_panel_version"]["fingerprint"]
    );
    assert_eq!(
        packet["roster"]["physical_binding"],
        serde_json::json!({"high":"high","low":"low","close":"close"})
    );
    assert_eq!(packet["roster"]["period"], 20);
    assert_eq!(
        packet["roster"]["case_id"],
        "case-v1-98d95d3393d382e87eb9beef8f2b5bb10277ec251109fedaf7a8284c2931847d"
    );
    assert_eq!(packet["accepted_case_increment"], 0);
    assert_eq!(packet["prior_accepted_count"], 169);
    let steps = packet["steps"].as_array().unwrap();
    assert_eq!(steps.len(), 55);
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let mut counts = (0, 0);
    let sources = cci_diagnostic_reference_sources();
    assert_eq!(sources.len(), 10);
    for (ordinal, (source, step)) in sources.iter().zip(&steps[..10]).enumerate() {
        assert_eq!(step["ordinal"], ordinal);
        assert_eq!(step["expr_formula"], *source);
        let rule = serde_json::json!({"kind":"exact_bits","tolerance":0.0});
        assert_eq!(step["comparator"], rule);
        let label = format!("CCI unified diagnostic step {ordinal}: {source}");
        let expression = parse_checked_expression(source, &registry)
            .unwrap_or_else(|error| panic!("{label}: checked parse: {error:?}"));
        let canonical = expression.canonical().to_owned();
        let request = PreparedEvalRequest::new(
            FactorId::new(52_000 + ordinal as u64),
            expression,
            vec![ExprInput::panel(panel.clone())],
            "CN".into(),
            None,
            None,
            &registry,
        )
        .unwrap_or_else(|error| panic!("{label}: preparation: {error:?}"));
        let batch = engine
            .evaluate_batch(&request)
            .unwrap_or_else(|error| panic!("{label}: evaluation: {error:?}"));
        assert_price_volume_reference_output(&label, step, &batch, &panel);
        assert_eq!(batch.input_version, *panel.version());
        assert_eq!(batch.marks, panel.marks());
        assert_eq!(batch.expression.canonical(), canonical);
        // Streaming wraps batch; this verifies its API consistency and exhaustion.
        let mut stream = engine.evaluate_stream(&request).unwrap();
        let streamed = stream.advance().expect("one CCI diagnostic value").unwrap();
        assert_price_volume_reference_output(&label, step, &streamed, &panel);
        assert!(stream.advance().is_none(), "{label}: stream exhaustion");
        assert_eq!(streamed.input_version, batch.input_version);
        assert_eq!(streamed.marks, batch.marks);
        assert_eq!(
            streamed.expression.canonical(),
            batch.expression.canonical()
        );
        assert_eq!(streamed.instance_fingerprint, batch.instance_fingerprint);
        assert_eq!(
            streamed
                .values()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            batch
                .values()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        let present = batch
            .missing()
            .iter()
            .filter(|reason| reason.is_none())
            .count();
        let missing = batch.missing().len() - present;
        assert_eq!(step["present_count"], present);
        assert_eq!(step["missing_count"], missing);
        counts.0 += present;
        counts.1 += missing;
        println!(
            "reference-cci-diagnostic {}",
            serde_json::json!({
                "case_id":packet["roster"]["case_id"], "step":ordinal,"expression":source,
                "value_f64_bits":batch.values().iter().zip(batch.missing()).map(|(value,reason)|reason.is_none().then(||format!("{:016x}",value.to_bits()))).collect::<Vec<_>>(),
                "missing":batch.missing(),"input_version":batch.input_version.fingerprint(),
                "quality_marks":batch.marks,"canonical":batch.expression.canonical(),
                "instance_fingerprint":batch.instance_fingerprint,"comparator":rule,
            })
        );
    }
    assert_eq!(counts, (2140, 0));
    assert_eq!(packet["unified_present_count"], counts.0);
    assert_eq!(packet["unified_missing_count"], counts.1);
}

fn reference_json(bytes: &[u8], expected_sha: &str) -> serde_json::Value {
    use sha2::{Digest, Sha256};
    assert_eq!(format!("{:x}", Sha256::digest(bytes)), expected_sha);
    serde_json::from_slice(bytes).expect("authenticated reference JSON")
}

fn reference_carrier() -> serde_json::Value {
    reference_json(
        include_bytes!("../../../tests/golden/math_dossier/expr_carrier_daily_ohlc_v1.json"),
        "2040b940d9bc0e794e1d1c7d448977ab17b96810fbf8ecf78a03957aa244a789",
    )
}

fn match_reference_inputs(panel: &Panel, expected: &serde_json::Value) -> Result<(), String> {
    let dates = panel
        .dates()
        .iter()
        .map(|date| date.date().as_naive().format("%Y-%m-%d").to_string())
        .collect::<Vec<_>>();
    if serde_json::json!(dates) != expected["row_axis"]["values"] {
        return Err("reference input date axis differs".into());
    }
    let instruments = expected["instrument_axis"]["values"]
        .as_array()
        .ok_or("reference instrument axis is absent")?;
    if panel.instruments().len() != instruments.len()
        || panel
            .instruments()
            .iter()
            .zip(instruments)
            .any(|(actual, expected)| {
                expected["instrument_id_u64"].as_str() != Some(actual.as_u64().to_string().as_str())
            })
    {
        return Err("reference input instrument axis differs".into());
    }
    if panel.version().price_basis() != PanelPriceBasis::Raw
        || expected["data_query"]["price_basis"] != "Raw"
        || expected["data_query"]["frequency"] != "1d"
    {
        return Err("reference input price basis/frequency differs".into());
    }
    if panel
        .fields()
        .iter()
        .map(FieldName::as_str)
        .collect::<Vec<_>>()
        != REFERENCE_FIELDS
    {
        return Err("reference input field set differs".into());
    }
    for field in REFERENCE_FIELDS {
        let name = FieldName::new(field);
        let values = panel
            .field_values(&name)
            .map_err(|error| format!("{error:?}"))?;
        let missing = panel
            .field_missing(&name)
            .map_err(|error| format!("{error:?}"))?;
        let expected_cells = expected["values"][field]
            .as_array()
            .ok_or("reference field is absent")?;
        if values.len() != expected_cells.len() || missing.len() != values.len() {
            return Err(format!("reference input {field} cell count differs"));
        }
        for (index, ((value, reason), cell)) in
            values.iter().zip(missing).zip(expected_cells).enumerate()
        {
            let date = &dates[index / panel.instruments().len()];
            let instrument = panel.instruments()[index % panel.instruments().len()].as_u64();
            if reason.is_some() || !cell["missing_reason"].is_null() {
                return Err(format!(
                    "reference input {field}[{index}], date={date}, instrument={instrument}: missing reason differs: expected={}, actual={reason:?}",
                    cell["missing_reason"]
                ));
            }
            if cell["value_f64_bits"].as_str() != Some(format!("{:016x}", value.to_bits()).as_str())
            {
                return Err(format!(
                    "reference input {field}[{index}], date={date}, instrument={instrument}: numeric bits differ: expected={}, actual={:016x}",
                    cell["value_f64_bits"],
                    value.to_bits()
                ));
            }
        }
    }
    Ok(())
}

fn assert_reference_output(
    label: &str,
    step: &serde_json::Value,
    value: &FactorValue,
    panel: &Panel,
) {
    assert_eq!(value.dates(), panel.dates(), "{label}: output dates");
    assert_eq!(
        value.instruments(),
        panel.instruments(),
        "{label}: output instruments"
    );
    let bits = step["value_f64_bits"]
        .as_array()
        .expect("native Python output bits");
    let missing = step["missing"]
        .as_array()
        .expect("native Python missing plane");
    assert_eq!(bits.len(), 6, "{label}: authentic cell count");
    assert_eq!(missing.len(), bits.len(), "{label}: expected missing count");
    assert_eq!(
        value.values().len(),
        bits.len(),
        "{label}: output cell count"
    );
    assert_eq!(
        value.missing().len(),
        bits.len(),
        "{label}: missing cell count"
    );
    for (index, actual) in value.values().iter().enumerate() {
        let date = panel.dates()[index / panel.instruments().len()]
            .date()
            .as_naive();
        let instrument = panel.instruments()[index % panel.instruments().len()].as_u64();
        assert!(
            value.missing()[index].is_none() && missing[index].is_null(),
            "{label}: first differing cell {index}, date={date}, instrument={instrument}, expected missing={}, actual missing={:?}",
            missing[index],
            value.missing()[index]
        );
        assert_eq!(
            format!("{:016x}", actual.to_bits()),
            bits[index].as_str().unwrap(),
            "{label}: first differing cell {index}, date={date}, instrument={instrument}"
        );
    }
}

#[test]
fn expr_reference_eight_arithmetic_cases_match_native_python() {
    use crate::eval::PreparedEvalRequest;
    use crate::parser::parse_checked_expression;

    let trace = reference_json(
        include_bytes!("../../../tests/golden/math_dossier/expr_reference_arithmetic_v1.json"),
        "40fbbb4a86f5a7d253b647191f8193f02e4a6d833f7b2d9b875a4b9b6fc06822",
    );
    let packet = reference_json(
        &crate::load_evidence_bytes("packet.json"),
        "477296a85392b5170ac84fe37e07bd8f44e81e3576e8ba8e8c99a85e78cb3fee",
    );
    let carrier = reference_carrier();
    let (panel, _) = real_reference_panel("eight approved reference arithmetic cases");
    match_reference_inputs(&panel, &carrier)
        .expect("live Data inputs equal the approved native inputs");
    assert_eq!(trace["row_axis"], carrier["row_axis"]);
    assert_eq!(trace["instrument_axis"], carrier["instrument_axis"]);
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let cases = trace["cases"].as_array().unwrap();
    let approved = packet["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 8);
    assert_eq!(approved.len(), cases.len());
    let mut step_count = 0;
    for (case, approved) in cases.iter().zip(approved) {
        assert_eq!(case["case_id"], approved["case_id"]);
        assert_eq!(case["name"], approved["name"]);
        let steps = case["steps"].as_array().unwrap();
        assert!(!steps.is_empty());
        assert_eq!(
            steps.last().unwrap()["value_f64_bits"],
            approved["direct_python_output_bits"]
        );
        for (ordinal, step) in steps.iter().enumerate() {
            assert_eq!(step["ordinal"], ordinal);
            let source = step["expr_formula"].as_str().unwrap();
            let label = format!(
                "{} step {ordinal}: {source}",
                case["case_id"].as_str().unwrap()
            );
            let expression = parse_checked_expression(source, &registry)
                .unwrap_or_else(|error| panic!("{label}: checked parse failed: {error:?}"));
            let request = PreparedEvalRequest::new(
                FactorId::new(40_000 + step_count),
                expression,
                vec![ExprInput::panel(panel.clone())],
                "CN".into(),
                None,
                None,
                &registry,
            )
            .unwrap_or_else(|error| panic!("{label}: preparation failed: {error:?}"));
            let batch = engine
                .evaluate_batch(&request)
                .unwrap_or_else(|error| panic!("{label}: evaluation failed: {error:?}"));
            assert_reference_output(&label, step, &batch, &panel);
            // This API wraps batch evaluation; it is not an independent oracle.
            let mut stream = engine.evaluate_stream(&request).unwrap();
            let streamed = stream.advance().expect("one stream value").unwrap();
            assert_reference_output(&label, step, &streamed, &panel);
            assert!(stream.advance().is_none(), "{label}: stream exhaustion");
            println!(
                "reference-arithmetic {}",
                serde_json::json!({
                    "case_id": case["case_id"], "step": ordinal, "expression": source,
                "value_f64_bits": batch.values().iter().map(|value| format!("{:016x}", value.to_bits())).collect::<Vec<_>>(),
                "missing": batch.missing(),
                    "input_version": panel.version().fingerprint(),
                })
            );
            step_count += 1;
        }
    }
    assert_eq!(step_count, 16);
    assert_eq!(trace["step_count"], step_count);
}

#[test]
fn expr_reference_live_input_comparison_rejects_structural_drift() {
    let (panel, _) = real_reference_panel("reference live-input comparison");
    let authentic = reference_carrier();
    match_reference_inputs(&panel, &authentic).unwrap();
    // Alter only the comparator's expected description after authentication;
    // the actual Data-owned Panel and every market observation stay untouched.
    for (pointer, replacement, detail) in [
        (
            "/values/close/0/value_f64_bits",
            serde_json::json!("0000000000000000"),
            "numeric bits",
        ),
        (
            "/values/close/0/missing_reason",
            serde_json::json!("Undefined"),
            "missing reason",
        ),
        (
            "/row_axis/values/0",
            authentic["row_axis"]["values"][1].clone(),
            "date axis",
        ),
        (
            "/instrument_axis/values/0/instrument_id_u64",
            authentic["instrument_axis"]["values"][1]["instrument_id_u64"].clone(),
            "instrument axis",
        ),
        (
            "/data_query/price_basis",
            serde_json::json!("Adjusted"),
            "price basis",
        ),
        (
            "/data_query/frequency",
            serde_json::json!("5m"),
            "frequency",
        ),
    ] {
        let mut changed = authentic.clone();
        *changed.pointer_mut(pointer).unwrap() = replacement;
        let error = match_reference_inputs(&panel, &changed).unwrap_err();
        assert!(error.contains(detail), "{pointer}: {error}");
    }
}

#[test]
fn expr_reference_six_candlestick_candidates_match_native_python() {
    use crate::eval::PreparedEvalRequest;
    use crate::parser::parse_checked_expression;

    // Candidate agreement is provisional evidence; the anchor rule is
    // separate. This packet is not an accepted full-corpus run receipt.
    let packet = reference_json(
        &crate::load_evidence_bytes("candlestick-v1/packet.json"),
        "a4ab21577be8be7405f90031bb791f2667e6f5a74bca0bc28dc97dcc4d58cb55",
    );
    let carrier = reference_carrier();
    let (panel, _) = real_reference_panel("six candlestick candidate comparisons");
    match_reference_inputs(&panel, &carrier).expect("candidate inputs equal native inputs");
    assert_eq!(packet["row_axis"], carrier["row_axis"]);
    assert_eq!(packet["instrument_axis"], carrier["instrument_axis"]);
    let expressions: [(&str, &[&str]); 6] = [
        (
            "kmid_2",
            &[
                "1d:close-1d:open",
                "1d:high-1d:low",
                "(1d:high-1d:low)+1e-12",
                "(1d:close-1d:open)/((1d:high-1d:low)+1e-12)",
            ],
        ),
        (
            "kup",
            &[
                "max(1d:open,1d:close)",
                "1d:high-max(1d:open,1d:close)",
                "(1d:high-max(1d:open,1d:close))/1d:open",
            ],
        ),
        (
            "kup_2",
            &[
                "max(1d:open,1d:close)",
                "1d:high-max(1d:open,1d:close)",
                "1d:high-1d:low",
                "(1d:high-1d:low)+1e-12",
                "(1d:high-max(1d:open,1d:close))/((1d:high-1d:low)+1e-12)",
            ],
        ),
        (
            "klow",
            &[
                "min(1d:open,1d:close)",
                "min(1d:open,1d:close)-1d:low",
                "(min(1d:open,1d:close)-1d:low)/1d:open",
            ],
        ),
        (
            "klow_2",
            &[
                "min(1d:open,1d:close)",
                "min(1d:open,1d:close)-1d:low",
                "1d:high-1d:low",
                "(1d:high-1d:low)+1e-12",
                "(min(1d:open,1d:close)-1d:low)/((1d:high-1d:low)+1e-12)",
            ],
        ),
        (
            "ksft_2",
            &[
                "1d:close*2",
                "1d:close*2-1d:high",
                "1d:close*2-1d:high-1d:low",
                "1d:high-1d:low",
                "(1d:high-1d:low)+1e-12",
                "(1d:close*2-1d:high-1d:low)/((1d:high-1d:low)+1e-12)",
            ],
        ),
    ];
    let cases = packet["cases"].as_array().unwrap();
    assert_eq!(cases.len(), expressions.len());
    assert_eq!(packet["case_count"], cases.len());
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let mut step_count = 0;
    for (case, (name, sources)) in cases.iter().zip(expressions) {
        assert_eq!(case["name"], name);
        let steps = case["steps"].as_array().unwrap();
        assert_eq!(steps.len(), sources.len());
        assert_eq!(
            steps.last().unwrap()["value_f64_bits"],
            case["direct_python_output_bits"]
        );
        for (ordinal, (step, source)) in steps.iter().zip(sources).enumerate() {
            assert_eq!(step["python_formula"], source.replace("1d:", ""));
            let label = format!(
                "candidate {} step {ordinal}: {source}",
                case["case_id"].as_str().unwrap()
            );
            let expression = parse_checked_expression(source, &registry)
                .unwrap_or_else(|error| panic!("{label}: checked parse failed: {error:?}"));
            let request = PreparedEvalRequest::new(
                FactorId::new(41_000 + step_count),
                expression,
                vec![ExprInput::panel(panel.clone())],
                "CN".into(),
                None,
                None,
                &registry,
            )
            .unwrap_or_else(|error| panic!("{label}: preparation failed: {error:?}"));
            let batch = engine
                .evaluate_batch(&request)
                .unwrap_or_else(|error| panic!("{label}: evaluation failed: {error:?}"));
            assert_reference_output(&label, step, &batch, &panel);
            // The stream wraps batch; this checks consistency and exhaustion.
            let mut stream = engine.evaluate_stream(&request).unwrap();
            let streamed = stream
                .advance()
                .expect("one candidate stream value")
                .unwrap();
            assert_reference_output(&label, step, &streamed, &panel);
            assert!(stream.advance().is_none(), "{label}: stream exhaustion");
            println!(
                "reference-candlestick {}",
                serde_json::json!({
                    "case_id": case["case_id"], "step": ordinal, "expression": source,
                    "value_f64_bits": batch.values().iter().map(|value| format!("{:016x}", value.to_bits())).collect::<Vec<_>>(),
                    "missing": batch.missing(), "input_version": panel.version().fingerprint(),
                })
            );
            step_count += 1;
        }
    }
    assert_eq!(step_count, 26);
    assert_eq!(packet["step_count"], step_count);
}

fn strict_qcut_value(anchor: &str, expression: Expr) -> FactorValue {
    let (input, registry) = real_close_panel(anchor);
    let engine = EvalEngine::new(&platform());
    let request = EvalRequest {
        factor_id: FactorId::new(7201),
        expression,
        inputs: vec![ExprInput::panel(input)],
        market: "CN".to_string(),
        window: None,
        participation: None,
    };
    let mut value = engine
        .evaluate_batch(&request)
        .expect("strict qcut real panel evaluates");
    let wire = alfars_data::legacy::research::StablePanelVersion::from_runtime(
        value.input_version(),
        value.dates(),
        value.instruments(),
        &registry,
        "1d",
        None,
        None,
    )
    .expect("stable panel-version projection");
    value
        .bind_input_version_wire(wire)
        .expect("stable panel-version binding");
    value
}

#[test]
fn expr_strict_qcut_labels_single_materialization_real_data() {
    let value = strict_qcut_value(
        "expr_strict_qcut_labels_single_materialization_real_data",
        parse("1d:close"),
    );
    let labels = crate::factor_qcut_labels(&value, crate::FactorDirection::Long, 2, 1 << 20)
        .expect("one strict label carrier");
    assert_eq!(
        labels.labels.len(),
        value.dates().len() * value.instruments().len()
    );
    assert!(
        labels
            .formation
            .iter()
            .all(|state| *state == crate::QcutFormationState::Available)
    );
    let roundtrip =
        serde_json::from_str::<crate::QcutLabels>(&serde_json::to_string(&labels).unwrap())
            .unwrap();
    assert_eq!(roundtrip, labels);
}

#[test]
fn expr_factor_publish_preserves_verified_input_version_for_qcut() {
    let value = strict_qcut_value(
        "expr_factor_publish_preserves_verified_input_version_for_qcut",
        parse("1d:close"),
    );
    let wire = value
        .input_version_wire()
        .expect("strict fixture carries a verified stable input version")
        .clone();
    let published = value
        .publish(RevisionReason::ImplementationChange)
        .expect("factor revision publication");
    assert_eq!(published.input_version_wire(), Some(&wire));
    assert_eq!(published.input_version().fingerprint(), wire.fingerprint);
    crate::factor_qcut_labels(&published, crate::FactorDirection::Long, 2, 1 << 20)
        .expect("published value retains strict qcut provenance");
}

#[test]
fn expr_strict_qcut_leading_formation_policy_real_data() {
    let value = strict_qcut_value(
        "expr_strict_qcut_leading_formation_policy_real_data",
        parse("ts_delay(1d:close, 1)"),
    );
    let labels = crate::factor_qcut_labels(&value, crate::FactorDirection::Long, 2, 1 << 20)
        .expect("leading missing row is formation warmup");
    assert_eq!(
        labels.formation[0],
        crate::QcutFormationState::UnavailableFormation
    );
    assert!(
        labels.formation[1..]
            .iter()
            .all(|state| *state == crate::QcutFormationState::Available)
    );
    let weights = crate::signed_top_bottom_weights(&labels, 1 << 20).unwrap();
    assert!(
        weights.weights[..value.instruments().len()]
            .iter()
            .all(|weight| *weight == 0.0)
    );
}

#[test]
fn expr_strict_signed_top_bottom_only_real_data() {
    let value = strict_qcut_value(
        "expr_strict_signed_top_bottom_only_real_data",
        parse("1d:close"),
    );
    let labels =
        crate::factor_qcut_labels(&value, crate::FactorDirection::Long, 2, 1 << 20).unwrap();
    let weights = crate::signed_top_bottom_weights(&labels, 1 << 20).unwrap();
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
fn factor_direction_applied_exactly_once_real_data() {
    let long = strict_qcut_value(
        "factor_direction_applied_exactly_once_real_data-long",
        parse("1d:close"),
    );
    let reverse = strict_qcut_value(
        "factor_direction_applied_exactly_once_real_data-reverse",
        parse("neg(1d:close)"),
    );
    let long_labels =
        crate::factor_qcut_labels(&long, crate::FactorDirection::Long, 2, 1 << 20).unwrap();
    let reverse_labels =
        crate::factor_qcut_labels(&reverse, crate::FactorDirection::Reverse, 2, 1 << 20).unwrap();
    for (long, reverse) in long_labels.labels.iter().zip(&reverse_labels.labels) {
        assert_eq!(long.map(|label| 1 - label), *reverse);
    }
}

#[test]
fn expr_strict_qcut_public_shapes_compile() {
    fn labels(value: &FactorValue) -> Result<crate::QcutLabels, FactorError> {
        crate::factor_qcut_labels(value, crate::FactorDirection::Long, 2, 1024)
    }
    fn weights(value: &crate::QcutLabels) -> Result<crate::FactorWeightMatrix, FactorError> {
        crate::signed_top_bottom_weights(value, 1024)
    }
    let _ = (labels, weights);
}

#[test]
fn expr_strict_qcut_wire_roundtrip() {
    let value = strict_qcut_value("expr_strict_qcut_wire_roundtrip", parse("1d:close"));
    let labels =
        crate::factor_qcut_labels(&value, crate::FactorDirection::Long, 2, 1 << 20).unwrap();
    let weights = crate::signed_top_bottom_weights(&labels, 1 << 20).unwrap();
    let encoded = serde_json::to_string(&weights).unwrap();
    assert_eq!(
        serde_json::from_str::<crate::FactorWeightMatrix>(&encoded).unwrap(),
        weights
    );
}

#[test]
fn expr_cs_pipeline_preserves_verified_input_version_for_downstream_qcut() {
    let value = strict_qcut_value(
        "expr_cs_pipeline_preserves_verified_input_version_for_downstream_qcut",
        parse("1d:close"),
    );
    let original_wire = value
        .input_version_wire()
        .expect("strict fixture binds a Data-owned wire")
        .clone();
    let declaration = CsPipelineDecl {
        winsorize: None,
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
    let processed = CsPipeline::new()
        .apply(
            &declaration,
            &value,
            &CsCtx {
                estimation_as_of: *value.dates().last().expect("non-empty authentic axis"),
            },
        )
        .expect("no-op CS declaration preserves the value");
    assert_eq!(processed.input_version_wire(), Some(&original_wire));
    crate::factor_qcut_labels(&processed, crate::FactorDirection::Long, 2, 1 << 20)
        .expect("verified input provenance remains available after CS processing");
}

#[test]
fn expr_qcut_weight_construction_rejects_tampered_or_invalid_carriers_real_data() {
    let value = strict_qcut_value(
        "expr_qcut_weight_construction_rejects_tampered_or_invalid_carriers_real_data",
        parse("1d:close"),
    );
    let labels = crate::factor_qcut_labels(&value, crate::FactorDirection::Long, 2, 1 << 20)
        .expect("authentic qcut labels");

    let mut tampered = labels.clone();
    tampered.labels[0] = tampered.labels[0].map(|label| 1 - label);
    assert!(matches!(
        crate::signed_top_bottom_weights(&tampered, 1 << 20),
        Err(FactorError::ContractViolation { .. })
    ));

    let mut out_of_range = labels.clone();
    out_of_range.labels[0] = Some(out_of_range.rule.bins as u32);
    out_of_range.payload_fingerprint = out_of_range
        .computed_payload_fingerprint()
        .expect("recomputed adversarial carrier fingerprint");
    assert!(matches!(
        crate::signed_top_bottom_weights(&out_of_range, 1 << 20),
        Err(FactorError::ContractViolation { .. })
    ));

    let mut wrong_axes = labels.clone();
    wrong_axes.instruments.reverse();
    wrong_axes.payload_fingerprint = wrong_axes
        .computed_payload_fingerprint()
        .expect("recomputed adversarial axes fingerprint");
    assert!(matches!(
        crate::signed_top_bottom_weights(&wrong_axes, 1 << 20),
        Err(FactorError::ContractViolation { .. })
    ));

    let mut weights =
        crate::signed_top_bottom_weights(&labels, 1 << 20).expect("authentic factor weights");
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

    let mut trailing_unavailable =
        crate::signed_top_bottom_weights(&labels, 1 << 20).expect("authentic factor weights");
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
        crate::factor_qcut_labels(
            &value,
            crate::FactorDirection::Long,
            value.instruments().len() + 1,
            1,
        ),
        Err(FactorError::ContractViolation { .. })
    ));
}

#[test]
fn expr_strict_qcut_signature_shapes_compile() {
    let label_ref = crate::QcutLabelId {
        carrier_schema_version: "qcut-label-carrier.v1".into(),
        rule: crate::QcutRule {
            bins: 2,
            rank_method: crate::QcutRankMethod::AverageRankAlpha,
            rule_version: "alpha-qcut.v1".into(),
        },
        payload_fingerprint: "fp".into(),
    };
    assert_eq!(label_ref.carrier_schema_version, "qcut-label-carrier.v1");
}

#[test]
fn panel_eval_axis_value_version_and_fingerprint_real_data() {
    let (input, _) = real_close_panel("panel_eval_axis_value_version_and_fingerprint_real_data");
    let expected_dates = input.dates().to_vec();
    let expected_instruments = input.instruments().to_vec();
    let expected_version = input.version().clone();
    let expected_values = input
        .field_values(&FieldName::new("close"))
        .expect("real close field")
        .iter()
        .map(|value| value.to_bits())
        .collect::<Vec<_>>();
    let engine = EvalEngine::new(&platform());
    let request = EvalRequest {
        factor_id: FactorId::new(6001),
        expression: parse("1d:close"),
        inputs: vec![ExprInput::panel(input.clone())],
        market: "CN".to_string(),
        window: None,
        participation: None,
    };
    let value = engine
        .evaluate_batch(&request)
        .expect("real Panel evaluates");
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
    let negated = engine
        .evaluate_batch(&EvalRequest {
            expression: parse("neg(1d:close)"),
            ..request
        })
        .expect("real negated Panel evaluates");
    assert_ne!(value.instance_fingerprint(), negated.instance_fingerprint());
}

#[test]
fn panel_eval_migration_parity_real_data() {
    let (input, _) = real_close_panel("panel_eval_migration_parity_real_data");
    let expected = input
        .field_values(&FieldName::new("close"))
        .expect("real close field")
        .iter()
        .map(|value| value.to_bits())
        .collect::<Vec<_>>();
    let engine = EvalEngine::new(&platform());
    let value = engine
        .evaluate_batch(&EvalRequest {
            factor_id: FactorId::new(6002),
            expression: parse("1d:close"),
            inputs: vec![ExprInput::panel(input)],
            market: "CN".to_string(),
            window: None,
            participation: None,
        })
        .expect("real Panel evaluates");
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
fn panel_eval_empty_factor_axes_rejected_real_data() {
    let (input, registry) = real_close_panel("panel_eval_empty_factor_axes_rejected_real_data");
    let empty_dates = PanelCore::try_new(
        1,
        Vec::new(),
        input.instruments().to_vec(),
        Vec::new(),
        Vec::new(),
    )
    .expect("query-layer PanelCore permits an empty date axis");
    let empty_dates_version = PanelVersion::try_new(
        &registry,
        input.version().fields().to_vec(),
        input.version().inputs().to_vec(),
        input.version().as_of(),
        input.version().calendar().clone(),
        input.version().universe().cloned(),
        input.version().price_basis(),
        &empty_dates,
    )
    .expect("empty query result retains real input lineage");
    let empty_dates_panel = Panel::try_new(empty_dates, Vec::new(), empty_dates_version)
        .expect("empty query Panel remains structurally valid");

    let engine = EvalEngine::new(&platform());
    let error = engine
        .evaluate_batch(&EvalRequest {
            factor_id: FactorId::new(6003),
            expression: parse("1d:close"),
            inputs: vec![ExprInput::panel(empty_dates_panel)],
            market: "CN".to_string(),
            window: None,
            participation: None,
        })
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
        &registry,
        input.version().fields().to_vec(),
        Vec::new(),
        input.version().as_of(),
        input.version().calendar().clone(),
        input.version().universe().cloned(),
        input.version().price_basis(),
        &empty_instruments,
    )
    .expect("empty-universe query result retains real calendar lineage");
    let empty_instruments_panel =
        Panel::try_new(empty_instruments, Vec::new(), empty_instruments_version)
            .expect("empty-universe query Panel remains structurally valid");
    let error = engine
        .evaluate_batch(&EvalRequest {
            factor_id: FactorId::new(6004),
            expression: parse("1d:close"),
            inputs: vec![ExprInput::panel(empty_instruments_panel)],
            market: "CN".to_string(),
            window: None,
            participation: None,
        })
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
        window: DateRange {
            start: Date(0),
            end: Date(rows as u32),
        },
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

fn eval_request(expr: Expr, inputs: Vec<ExprInput>) -> EvalRequest {
    eval_request_with_mask(expr, inputs, None)
}

fn eval_request_with_mask(
    expr: Expr,
    inputs: Vec<ExprInput>,
    participation: Option<crate::eval::Participation>,
) -> EvalRequest {
    let market = inputs
        .iter()
        .find_map(|input| match input {
            ExprInput::Panel(panel) => Some(panel.version().calendar().market().to_string()),
            _ => None,
        })
        .expect("expression evaluator tests require one authoritative Panel market");
    EvalRequest {
        factor_id: FactorId::new(1),
        expression: expr,
        inputs,
        market,
        window: None,
        participation,
    }
}

#[test]
fn lane2_platform_operator_evaluator_disposition_closure() {
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let (authentic_panel, _) =
        real_close_panel("lane2_platform_operator_evaluator_disposition_closure");
    let authentic_rows = authentic_panel.dates().to_vec();
    for case in PLATFORM_OPERATOR_CASES {
        // Dispatch is exercised on the configured authentic Tushare Panel.
        // Numeric truth is owned separately by the pandas/NumPy/SciPy math
        // dossier; this roster test is an internal dispatch lower bound.
        let authentic_source = case
            .source
            .replace("1d:cap", "1d:close")
            .replace("1d:x", "1d:close")
            .replace("1d:y", "1d:close");
        let expression = parse_expression(&authentic_source, &registry).unwrap();
        let mut inputs = vec![ExprInput::panel(authentic_panel.clone())];
        if case.disposition == PlatformEvalDisposition::Vector {
            // One aligned slice is required per authentic instrument by the
            // positional DEBT-060 boundary. Every lane is derived from that
            // instrument's authentic Tushare close; no fabricated market
            // observations enter the public-path dispatch anchor.
            let closes = authentic_panel
                .field_values(&FieldName::new("close"))
                .expect("authentic close field");
            let instrument_count = authentic_panel.instruments().len();
            for instrument_offset in 0..authentic_panel.instruments().len() {
                let mut slice = vector_slice(
                    authentic_rows.len(),
                    "book",
                    3,
                    (0..authentic_rows.len())
                        .map(|row| {
                            let close = closes[row * instrument_count + instrument_offset];
                            vec![close, close, close]
                        })
                        .collect(),
                );
                slice.rows.clone_from(&authentic_rows);
                slice.window = DateRange {
                    start: Date(authentic_rows.first().unwrap().days() as u32),
                    end: Date(authentic_rows.last().unwrap().days() as u32),
                };
                inputs.push(ExprInput::Vector(slice));
            }
        }
        if case.disposition == PlatformEvalDisposition::NeighborVisibilityUnsupported {
            let instruments = authentic_panel.instruments();
            assert!(
                instruments.len() >= 2,
                "authentic dispatch panel must expose at least two instruments"
            );
            let version = authentic_panel
                .version()
                .inputs()
                .first()
                .expect("authentic panel has input lineage")
                .version()
                .clone();
            inputs.push(ExprInput::Neighbor(NeighborView {
                at: authentic_panel.version().as_of(),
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
        let result = engine.evaluate_batch(&eval_request(expression, inputs));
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
fn expr_public_evaluator_dispatch_matches_golden_anchored_kernels_real_data() {
    fn expected_ts(panel: &Panel, kernel: impl Fn(&[f64]) -> Vec<f64>) -> Vec<f64> {
        let rows = panel.dates().len();
        let instruments = panel.instruments().len();
        let close = panel
            .field_values(&FieldName::new("close"))
            .expect("authentic close field");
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
    let (panel, _) = real_close_panel(
        "expr_public_evaluator_dispatch_matches_golden_anchored_kernels_real_data",
    );
    let close = panel
        .field_values(&FieldName::new("close"))
        .expect("authentic close field")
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
            expected_ts(&panel, |column| super::kernels::ts_count(column, 3)),
        ),
        (
            "ts_correlation",
            "ts_correlation(1d:close, 1d:close, 3)",
            expected_ts(&panel, |column| super::kernels::ts_corr(column, column, 3)),
        ),
        (
            "sma",
            "sma(1d:close, 3, 1)",
            expected_ts(&panel, |column| super::kernels::sma(column, 3, 1.0 / 3.0)),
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
        let expression = parse_expression(source, &registry).unwrap();
        let request = EvalRequest {
            factor_id: FactorId::new(9_002),
            expression,
            inputs: vec![ExprInput::panel(panel.clone())],
            market: "CN".to_string(),
            window: None,
            participation: None,
        };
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
    let (panel, _) = real_close_panel("all_missing_public_evaluator_contract_values");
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
        let request = EvalRequest {
            factor_id: FactorId::new(9_003),
            expression,
            inputs: vec![ExprInput::panel(panel.clone())],
            market: "CN".to_string(),
            window: None,
            participation: None,
        };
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

    // Mathematical-vector operator fixture. The scalar axes come from the
    // authentic panel; the vectors claim no market-data provenance.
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
    let (panel, _) = real_close_panel("expr_eval_let_demand_cache_and_first_error_order");

    let unused_binding = Arc::new(Expr::Column("1d:not_bound".to_string()));
    let unused = Expr::Let {
        name: "unused".to_string(),
        binding: unused_binding,
        body: Arc::new(Expr::Literal(Literal::Integer(7))),
    };
    let unused_output = engine
        .evaluate_batch(&EvalRequest {
            factor_id: FactorId::new(9_004),
            expression: unused,
            inputs: vec![ExprInput::panel(panel.clone())],
            market: "CN".to_string(),
            window: None,
            participation: None,
        })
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
    let body_first_result = engine.evaluate_batch(&EvalRequest {
        factor_id: FactorId::new(9_005),
        expression,
        inputs: vec![ExprInput::panel(panel.clone())],
        market: "CN".to_string(),
        window: None,
        participation: None,
    });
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
        parse_expression("cs_zscore(1d:close, 1)", &registry),
        Err(FactorError::ContractViolation { detail })
            if detail == "operator 'cs_zscore' expects exactly 1 argument after CR-100 optional-n removal"
    ));
    assert!(matches!(
        parse_expression("cs_cap_neu(1d:close, 1d:total_mv, 1)", &registry),
        Err(FactorError::ContractViolation { detail })
            if detail == "operator 'cs_cap_neu' expects exactly 2 arguments after CR-100 optional-n removal"
    ));
}

#[test]
fn expr_ast_resource_near_limit_validate_canonical_eval_drop_real_data() {
    let (panel, _) =
        real_close_panel("expr_ast_resource_near_limit_validate_canonical_eval_drop_real_data");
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
            let expression = parse_expression(&source, &registry).expect("near-limit parse");
            let stats = expression.admit().expect("near-limit admission");
            assert_eq!(stats.unique_nodes, pair_count * 2 + 1);
            expression.validate(&registry).expect("near-limit validate");
            let canonical = expression.canonical();
            assert!(canonical.starts_with("neg(neg("));
            let dates = panel.dates().to_vec();
            let instruments = panel.instruments().to_vec();
            let close = panel
                .field_values(&FieldName::new("close"))
                .expect("authentic close")
                .to_vec();
            let missing = panel
                .field_missing(&FieldName::new("close"))
                .expect("authentic close missing reasons")
                .to_vec();
            let engine = EvalEngine::new(&registry);
            let output = engine
                .evaluate_batch(&EvalRequest {
                    factor_id: FactorId::new(9_006),
                    expression,
                    inputs: vec![ExprInput::panel(panel)],
                    market: "CN".to_string(),
                    window: None,
                    participation: None,
                })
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
    assert!(parse_expression(&exact_source, &registry).is_ok());
    let over_source = format!(" {exact_source}");
    assert!(matches!(
        parse_expression(&over_source, &registry),
        Err(FactorError::ResourceLimit { .. })
    ));

    let delimiter_pairs = (MAX_LEXICAL_TOKENS - 2) / 2;
    let exact_tokens = format!(
        "{}1{}",
        "(".repeat(delimiter_pairs),
        ")".repeat(delimiter_pairs)
    );
    assert!(parse_expression(&exact_tokens, &registry).is_ok());
    let over_tokens = format!("{exact_tokens}\n");
    assert!(matches!(
        parse_expression(&over_tokens, &registry),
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
        super::registry::FactorContract {
            id: super::registry::FactorId::new(0),
            expression,
            output_freq,
            market_params: super::registry::MarketParamsDecl {
                markets: Vec::new(),
            },
            coverage: super::registry::CoverageDecl {
                covered_range: None,
                min_coverage: 0.8,
                expected_missing_ratio: 0.1,
                changes_watch: false,
            },
            premise: super::registry::PremiseDecl {
                premises: Vec::new(),
            },
            dependencies: Vec::new(),
            cs_pipeline: None,
            operator_refs,
        }
    };
    let graph = super::deps::DependencyGraph::new();
    let mut factor_registry =
        super::registry::FactorRegistry::new(&graph, &OperatorRegistry::platform());
    assert!(
        factor_registry
            .register(raw_contract(exact_nodes), &gate_evidence())
            .is_ok(),
        "raw FactorContract at the exact structural limit is admitted"
    );
    assert!(matches!(
        factor_registry.register(
            raw_contract(unary_chain(MAX_PROGRAM_NODES)),
            &gate_evidence()
        ),
        Err(FactorError::ResourceLimit { .. })
    ));

    let eval_rejects_before_binding = |expression: Expr, boundary: &str| {
        let engine = super::eval::EvalEngine::new(&registry);
        let result = engine.evaluate_batch(&super::eval::EvalRequest {
            factor_id: super::registry::FactorId::new(9_009),
            expression,
            inputs: Vec::new(),
            market: "CN".to_string(),
            window: None,
            participation: None,
        });
        assert!(
            matches!(result, Err(FactorError::ResourceLimit { .. })),
            "{boundary} plus one must fail common admission before EvalEngine input binding/output allocation: {result:?}"
        );
    };
    eval_rejects_before_binding(flat_call(MAX_PROGRAM_NODES), "node");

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
    eval_rejects_before_binding(shared_call(MAX_PROGRAM_EDGES - 1), "edge");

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
    eval_rejects_before_binding(depth_chain(MAX_PROGRAM_DEPTH - 1), "depth");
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
        if relative.ends_with("/tests.rs") || relative == "src/expr/property_tests.rs" {
            continue;
        }
        let source = sanitize_rust(
            &std::fs::read_to_string(path)
                .expect("read production source")
                .replace("\r\n", "\n"),
        );
        // This file's only direct Expr use is inside its terminal cfg(test)
        // module; pin the disposition so a production use before it is found.
        let production = if relative == "src/lab/package.rs" {
            let marker = "#[cfg(test)]\nmod lane6_tests";
            &source[..source
                .find(marker)
                .expect("lab package test-only disposition stays explicit")]
        } else {
            &source
        };
        if direct_expr_consumer(production) {
            consumers.insert(relative);
        }
    }

    let expected = [
        "src/expr/ast.rs",
        "src/expr/checked.rs",
        "src/expr/corpus.rs",
        "src/expr/eval.rs",
        "src/expr/factor_warehouse.rs",
        "src/expr/mine.rs",
        "src/expr/parser.rs",
        "src/expr/registry.rs",
        "src/lab/factor_research.rs",
        "src/lab/scheduler.rs",
        "src/mine/gp.rs",
        "src/mine/mod.rs",
        "src/mine/panel.rs",
        "src/pybind.rs",
    ]
    .into_iter()
    .map(str::to_string)
    .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(consumers, expected, "direct production Expr roster drift");

    let retired_helpers = [
        "canonical_inner",
        "collect_operators",
        "collect_inputs",
        "validate_inner",
        "eval_vec_panel",
    ];
    for path in &sources {
        let source =
            sanitize_rust(&std::fs::read_to_string(path).expect("read source for retired helpers"));
        for name in retired_helpers {
            let definition = format!("fn{name}(");
            assert!(
                !compact(&source).contains(&definition),
                "retired recursive Expr helper '{name}' returned in {}",
                path.display()
            );
        }
    }

    for relative in &expected {
        let source = sanitize_rust(
            &std::fs::read_to_string(manifest.join(relative))
                .expect("read inventoried Expr consumer"),
        );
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

    // CR-100 permits raw nodes only in the AST/checker/parser owners and in
    // GP's source-private draft implementation. Every outward production
    // carrier is checked before it crosses those boundaries.
    let raw_owner_allowlist = [
        "src/expr/ast.rs",
        "src/expr/checked.rs",
        "src/expr/parser.rs",
        "src/mine/gp.rs",
    ]
    .into_iter()
    .map(str::to_string)
    .collect::<std::collections::BTreeSet<_>>();
    let expected_raw_owners = ["src/expr/ast.rs", "src/expr/checked.rs", "src/mine/gp.rs"]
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
        if relative.ends_with("/tests.rs") || relative == "src/expr/property_tests.rs" {
            continue;
        }
        let source = std::fs::read_to_string(&path).expect("read production source");
        let production = source.split("#[cfg(test)]").next().unwrap_or(&source);
        let compact = compact(production);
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

        if !matches!(
            relative.as_str(),
            "src/expr/parser.rs" | "src/expr/checked.rs" | "src/expr/factor_warehouse.rs"
        ) {
            assert!(
                !compact.contains("parse_expression(") && !compact.contains("parse_program("),
                "production caller uses deprecated raw parser shim in {relative}"
            );
        }
        if relative != "src/expr/eval.rs" {
            assert!(
                !compact.contains("EvalRequest{"),
                "production raw EvalRequest literal escaped in {relative}"
            );
        }
    }

    assert_eq!(
        observed_raw_owners, expected_raw_owners,
        "reviewed raw-construction owner inventory drifted"
    );
}

#[test]
fn debt013_estimate_memory_overflow_typed() {
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let (panel, _) = real_close_panel("debt013_estimate_memory_overflow_typed");
    let expression = Expr::Call {
        name: "ts_mean".to_string(),
        args: vec![
            Arc::new(Expr::Column("1d:close".to_string())),
            Arc::new(Expr::Literal(Literal::Integer(i64::MAX))),
        ],
    };
    assert!(matches!(
        engine.estimate_memory(&EvalRequest {
            factor_id: FactorId::new(9_007),
            expression,
            inputs: vec![ExprInput::panel(panel)],
            market: "CN".to_string(),
            window: None,
            participation: None,
        }),
        Err(FactorError::ResourceLimit { detail })
            if detail == "DEBT-013 memory estimate overflow"
    ));
}

#[test]
fn debt013_estimate_memory_ignores_unused_let_window() {
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let (panel, _) = real_close_panel("debt013_estimate_memory_ignores_unused_let_window");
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
            .expect("authentic close field")
    );
}

#[test]
fn debt013_estimate_memory_contract_violation_typed() {
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let (panel, _) = real_close_panel("debt013_estimate_memory_contract_violation_typed");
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
fn lane2_batch_stream_bitwise_identical() {
    let reg = platform();
    let engine = EvalEngine::new(&reg);
    let expr = parse("ts_mean(1d:close, 3)");
    let request = eval_request(
        expr,
        vec![ExprInput::panel(regression_panel(vec![(
            "close",
            vec![vec![1.0, 2.0, 3.0, 4.0, f64::NAN, 6.0]],
        )]))],
    );
    let batch = engine.evaluate_batch(&request).unwrap();
    let mut stream = engine.evaluate_stream(&request).unwrap();
    let replay = stream.replay().unwrap();
    assert_eq!(batch.values(), replay.values());
    let mut rows = Vec::new();
    while let Some(Ok(row)) = stream.advance() {
        rows.push(row.values().to_vec());
    }
    assert_eq!(batch.values(), rows.concat());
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
    let bad = eval_request(
        parse("vec_index(vec(book), 5)"),
        vec![
            ExprInput::panel(regression_panel(vec![("close", vec![vec![1.0, 1.0, 1.0]])])),
            ExprInput::Vector(vector_slice(3, "book", 3, vec![vec![1.0, 2.0, 3.0]; 3])),
        ],
    );
    assert!(matches!(
        engine.evaluate_batch(&bad),
        Err(FactorError::ContractViolation { .. })
    ));
}

#[test]
fn lane2_cs_undefined_window_winsor_and_mark_semantics_fail_closed() {
    let pipeline = CsPipeline::new();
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
        pipeline.validate(&winsor),
        Err(FactorError::ContractViolation { ref detail })
            if detail.contains("WinsorDecl.bounds has no frozen numeric application")
    ));

    let mut multirow = winsor.clone();
    multirow.winsorize = None;
    multirow.statistics_window.length = 4;
    assert!(matches!(
        pipeline.validate(&multirow),
        Err(FactorError::ContractViolation { ref detail })
            if detail.contains("Rolling/Expanding estimation semantics are not frozen")
    ));

    let mut marked = multirow;
    marked.statistics_window.length = 1;
    marked.missing.mapping = vec![(MissingReason::Missing, MissingAction::Mark)];
    assert!(matches!(
        pipeline.validate(&marked),
        Err(FactorError::ContractViolation { ref detail })
            if detail.contains("authoritative QualityMark source/time provenance")
    ));
}

#[test]
fn lane2_cs_pipeline_rejects_nonfinite_or_unordered_configuration() {
    let pipeline = CsPipeline::new();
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
                pipeline.validate(&invalid),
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
            pipeline.validate(&valid_but_unsupported),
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
        pipeline.validate(&empty_neutralize_field),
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
        pipeline.validate(&declared_neutralization),
        Err(FactorError::ContractViolation { ref detail })
            if detail.contains("requires external factor columns")
    ));
}

#[test]
fn lane2_nan_inf_no_silent_propagation() {
    let reg = platform();
    let engine = EvalEngine::new(&reg);
    // exp(710) overflows to inf → Numerical rejection.
    let big = eval_request(
        parse("exp(1d:x)"),
        vec![ExprInput::panel(regression_panel(vec![(
            "x",
            vec![vec![710.0]],
        )]))],
    );
    assert!(matches!(
        engine.evaluate_batch(&big),
        Err(FactorError::Numerical { .. })
    ));
    // log(-1) → NaN (missing placeholder), not an error.
    let neg = eval_request(
        parse("log(1d:x)"),
        vec![ExprInput::panel(regression_panel(vec![(
            "x",
            vec![vec![-1.0]],
        )]))],
    );
    let out = engine.evaluate_batch(&neg).unwrap();
    assert!(out.values()[0].is_nan());
    assert_eq!(out.missing()[0], Some(MissingReason::Missing));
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

use super::deps::{ChangeKind, Dependency, DependencyGraph, DependencyKind, UpstreamChange};
use super::mine::MineLanding;
use super::registry::{
    CollinearVerdict, CoverageDecl, FactorContract, FactorId, FactorRegistry, GateEvidence,
    MarketParams, MarketParamsDecl, Premise, PremiseDecl,
};
use super::version::{GoldenBaseline, RevisionReason};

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
        registry.register(contract, &ev),
        Err(FactorError::GateRejected { .. })
    ));
    let contract = make_contract(parse("1d:close"), Vec::new(), Vec::new());
    let id = registry.register(contract, &gate_evidence()).unwrap();
    assert!(registry.get(&id).is_some());
}

#[test]
fn lane2_coverage_declared_and_watched() {
    let mut registry = FactorRegistry::new(&DependencyGraph::new(), &OperatorRegistry::platform());
    let mut contract = make_contract(parse("1d:close"), Vec::new(), Vec::new());
    contract.coverage = CoverageDecl {
        covered_range: Some(DateRange {
            start: Date(1),
            end: Date(100),
        }),
        min_coverage: 0.9,
        expected_missing_ratio: 0.05,
        changes_watch: true,
    };
    let id = registry.register(contract, &gate_evidence()).unwrap();
    let c = registry.coverage(&id);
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
    let id = registry.register(contract, &gate_evidence()).unwrap();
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
    let id1 = registry.register(c1, &gate_evidence()).unwrap();
    let id2 = registry.register(c2, &gate_evidence()).unwrap();
    assert_ne!(id1, id2);
    assert_eq!(registry.markets(&id2).markets[0].market, "hk");
}

#[test]
fn seam_b23_same_semantic_same_id() {
    let mut registry = FactorRegistry::new(&DependencyGraph::new(), &OperatorRegistry::platform());
    let c1 = make_contract(parse("1d:close"), Vec::new(), Vec::new());
    let c2 = make_contract(parse("1d:close"), Vec::new(), Vec::new());
    let id1 = registry.register(c1, &gate_evidence()).unwrap();
    let id2 = registry.register(c2, &gate_evidence()).unwrap();
    assert_eq!(id1, id2, "B23: same semantic => same id");
}

#[test]
fn seam_b23_semantic_change_new_id() {
    let mut registry = FactorRegistry::new(&DependencyGraph::new(), &OperatorRegistry::platform());
    let c1 = make_contract(parse("1d:close"), Vec::new(), Vec::new());
    let c2 = make_contract(parse("1d:high"), Vec::new(), Vec::new());
    let id1 = registry.register(c1, &gate_evidence()).unwrap();
    let id2 = registry.register(c2, &gate_evidence()).unwrap();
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
    let first_id = registry.register(first, &first_evidence).unwrap();
    let second_id = registry.register(second, &second_evidence).unwrap();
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
        registry.register(dependent("1d:high", FactorId::new(999)), &gate_evidence()),
        Err(FactorError::ContractViolation { .. })
    ));

    let upstream = registry
        .register(
            make_contract(parse("1d:close"), Vec::new(), Vec::new()),
            &gate_evidence(),
        )
        .unwrap();
    assert!(
        registry
            .register(dependent("1d:high", upstream.clone()), &gate_evidence())
            .is_ok()
    );
    registry.deregister(&upstream).unwrap();
    assert!(matches!(
        registry.register(dependent("1d:low", upstream), &gate_evidence()),
        Err(FactorError::ContractViolation { .. })
    ));
}

#[test]
fn seam_serde_roundtrip_identity_types() {
    use crate::FactorId;
    use crate::audit::ApprovalId;
    use crate::risk::{ConstraintDeclId, Exposure, RiskModelId};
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
        (
            "ApprovalId".into(),
            serde_json::to_value(ApprovalId::new(2)).unwrap(),
        ),
        (
            "ConstraintDeclId".into(),
            serde_json::to_value(ConstraintDeclId::new(4)).unwrap(),
        ),
        (
            "RiskModelId".into(),
            serde_json::to_value(RiskModelId::new(6)).unwrap(),
        ),
        (
            "Exposure".into(),
            serde_json::to_value(Exposure {
                model: RiskModelId::new(6),
                dimension: "d".into(),
                value: 0.5,
                at: Timestamp::from_micros(1),
            })
            .unwrap(),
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
    let id = registry.register(contract, &gate_evidence()).unwrap();
    let engine = EvalEngine::new(&platform());
    let request = eval_request(
        parse("1d:close"),
        vec![ExprInput::panel(regression_panel(vec![(
            "close",
            vec![vec![1.0, 2.0]],
        )]))],
    );
    let mut r = request;
    r.factor_id = id.clone();
    let fv = engine.evaluate_batch(&r).unwrap();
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
    // Golden baseline diff.
    let mut baseline = GoldenBaseline::new(1e-12);
    baseline.register(&v1).unwrap();
    let same = baseline.diff(&v1);
    assert!(same.matched);
    let mut v3 = v1.clone();
    v3.replace_cell_for_test(1, Some(100.0)).unwrap();
    let drift = baseline.diff(&v3);
    assert!(!drift.matched);
    assert!(drift.max_delta >= 98.0);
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
fn expr_golden_baseline_invalid_tolerance_fails_closed() {
    let value = eval_close(vec![1.0, 2.0, 3.0]);
    for tolerance in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
        let mut baseline = GoldenBaseline::new(tolerance);
        assert!(matches!(
            baseline.register(&value),
            Err(FactorError::ContractViolation { .. })
        ));
        let report = baseline.diff(&value);
        assert!(!report.matched);
        assert_eq!(report.max_delta, f64::INFINITY);
    }
    let mut exact = GoldenBaseline::new(0.0);
    exact.register(&value).expect("zero tolerance is valid");
    assert!(exact.diff(&value).matched);
}

#[test]
fn expr_factor_registry_deregister_preserves_history_without_dangling_semantic_id() {
    let graph = DependencyGraph::new();
    let operators = OperatorRegistry::platform();
    let mut registry = FactorRegistry::new(&graph, &operators);
    let contract = make_contract(parse("1d:close"), Vec::new(), Vec::new());
    let id = registry
        .register(contract.clone(), &gate_evidence())
        .expect("initial registration");

    registry.deregister(&id).expect("deregister live factor");
    assert!(registry.get(&id).is_some(), "history remains queryable");
    assert!(!registry.list().contains(&id), "retired id is not live");
    assert!(registry.resolve_u64(id.as_u64()).is_none());

    let reactivated = registry
        .register(contract, &gate_evidence())
        .expect("same semantic identity reactivates");
    assert_eq!(reactivated, id);
    assert_eq!(registry.list(), vec![id]);
}

#[test]
fn expr_factor_registry_deregister_retires_downstream_live_closure() {
    let operators = OperatorRegistry::platform();
    let mut registry = FactorRegistry::new(&DependencyGraph::new(), &operators);
    let upstream = make_contract(parse("1d:close"), Vec::new(), Vec::new());
    let upstream_id = registry
        .register(upstream.clone(), &gate_evidence())
        .unwrap();
    let downstream = make_contract(
        parse("1d:open"),
        Vec::new(),
        vec![Dependency {
            kind: DependencyKind::Factor(upstream_id.clone()),
            role: "upstream factor".to_string(),
        }],
    );
    let downstream_id = registry
        .register(downstream.clone(), &gate_evidence())
        .unwrap();

    registry.deregister(&upstream_id).unwrap();
    assert!(registry.list().is_empty());
    assert!(registry.get(&upstream_id).is_some());
    assert!(registry.get(&downstream_id).is_some());
    assert!(matches!(
        registry.register(downstream.clone(), &gate_evidence()),
        Err(FactorError::ContractViolation { ref detail })
            if detail.contains("is not a live registration")
    ));

    assert_eq!(
        registry.register(upstream, &gate_evidence()).unwrap(),
        upstream_id
    );
    assert_eq!(
        registry.register(downstream, &gate_evidence()).unwrap(),
        downstream_id
    );
    assert_eq!(registry.list(), vec![upstream_id, downstream_id]);
}

#[test]
fn expr_dependency_graph_direct_edges_are_unique_and_deterministic() {
    let upstream = FactorId::new(41);
    let mut dependent = make_contract(
        parse("1d:close"),
        Vec::new(),
        vec![Dependency {
            kind: DependencyKind::Factor(upstream.clone()),
            role: "upstream".to_string(),
        }],
    );
    dependent.id = FactorId::new(43);
    let mut graph = DependencyGraph::new();
    graph.register(&dependent);
    graph.register(&dependent);
    assert_eq!(graph.dependents(&upstream), vec![dependent.id]);
}

#[test]
fn lane2_cascade_invalidation() {
    let mut graph = DependencyGraph::new();
    let a = make_contract(parse("1d:a"), Vec::new(), Vec::new());
    let id_a = FactorId::new(1);
    let mut b = make_contract(
        parse("1d:b"),
        Vec::new(),
        vec![Dependency {
            kind: DependencyKind::Factor(id_a.clone()),
            role: "a".to_string(),
        }],
    );
    b.id = FactorId::new(2);
    let mut c = make_contract(
        parse("1d:c"),
        Vec::new(),
        vec![Dependency {
            kind: DependencyKind::Factor(FactorId::new(2)),
            role: "b".to_string(),
        }],
    );
    c.id = FactorId::new(3);
    graph.register(&a);
    graph.register(&b);
    graph.register(&c);
    let invalid = graph.invalidate(&UpstreamChange {
        kind: ChangeKind::Factor(id_a.clone()),
        at: Timestamp(0),
    });
    assert_eq!(invalid, vec![id_a, FactorId::new(2), FactorId::new(3)]);
    // Operator reverse index (F-1).
    let op = parse("ts_mean(1d:x, 2)").operators().remove(0);
    let mut d = make_contract(parse("ts_mean(1d:x, 2)"), vec![op.clone()], Vec::new());
    d.id = FactorId::new(4);
    graph.register(&d);
    let invalid_op = graph.invalidate(&UpstreamChange {
        kind: ChangeKind::Operator(op),
        at: Timestamp(0),
    });
    assert!(invalid_op.contains(&FactorId::new(4)));
}

#[test]
fn lane2_dual_engine_compare_before_landing() {
    let reg = platform();
    let landing = MineLanding::new(&reg);
    let expr = parse("ts_mean(1d:close, 2)");
    let checked_expression = reg.check_expr(expr.clone()).unwrap();
    let explicit_dependencies = vec![Dependency {
        kind: DependencyKind::Data(DatasetHandle(77)),
        role: "daily close input".into(),
    }];
    let checked_contract = landing
        .convert_checked(&checked_expression, explicit_dependencies.clone())
        .unwrap();
    assert_eq!(
        checked_contract.explicit_dependencies(),
        explicit_dependencies
    );
    let contract = landing.convert(&expr).unwrap();
    assert_eq!(contract.output_freq, expr.output_freq());
    assert!(contract.dependencies.is_empty());
    let engine = EvalEngine::new(&reg);
    let request = eval_request(
        expr,
        vec![ExprInput::panel(regression_panel(vec![(
            "close",
            vec![vec![1.0, 2.0, 4.0]],
        )]))],
    );
    let mine = engine.evaluate_batch(&request).unwrap();
    let prod = engine.evaluate_batch(&request).unwrap();
    assert!(landing.compare(&contract, &mine, &prod).is_ok());
    let mut drifted = prod.clone();
    drifted.replace_cell_for_test(0, Some(999.0)).unwrap();
    assert!(matches!(
        landing.compare(&contract, &mine, &drifted),
        Err(FactorError::GoldenDrift { .. })
    ));
    let mut wrong_expression = prod.clone();
    wrong_expression.expression = parse("1d:high");
    assert!(matches!(
        landing.compare(&contract, &mine, &wrong_expression),
        Err(FactorError::ContractViolation { .. })
    ));
}

#[test]
fn lane2_collinearity_declared_overlap() {
    let mut registry = FactorRegistry::new(&DependencyGraph::new(), &OperatorRegistry::platform());
    let op = parse("ts_mean(1d:x, 2)").operators().remove(0);
    let c1 = make_contract(parse("ts_mean(1d:x, 2)"), vec![op.clone()], Vec::new());
    let c2 = make_contract(parse("ts_mean(1d:y, 2)"), vec![op.clone()], Vec::new());
    let id1 = registry.register(c1, &gate_evidence()).unwrap();
    let _id2 = registry.register(c2, &gate_evidence()).unwrap();
    let report = registry.collinearity(&id1);
    assert!(report.verdict == CollinearVerdict::Redundant);
    assert!(report.peers.iter().all(|peer| peer.correlation == 0.5));
    // Disjoint operators → Independent.
    let mut registry2 = FactorRegistry::new(&DependencyGraph::new(), &OperatorRegistry::platform());
    let op_a = parse("ts_mean(1d:x, 2)").operators().remove(0);
    let op_b = parse("cs_rank(1d:y)").operators().remove(0);
    let a = make_contract(parse("ts_mean(1d:x, 2)"), vec![op_a], Vec::new());
    let b = make_contract(parse("cs_rank(1d:y)"), vec![op_b], Vec::new());
    let ida = registry2.register(a, &gate_evidence()).unwrap();
    let _idb = registry2.register(b, &gate_evidence()).unwrap();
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
    let cn_id = registry3.register(cn, &gate_evidence()).unwrap();
    let hk_id = registry3.register(hk, &gate_evidence()).unwrap();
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

fn math_dossier_dir() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/math_dossier")
}

fn golden_float_vec(value: &serde_json::Value, case: &str, field: &str) -> Vec<f64> {
    value
        .as_array()
        .unwrap_or_else(|| panic!("{case}: {field} is not an array"))
        .iter()
        .map(|v| match v.as_f64() {
            Some(x) => x,
            None if v.is_null() => f64::NAN,
            None => panic!("{case}: {field} contains a non-numeric non-null value"),
        })
        .collect()
}

fn golden_assert_close(actual: f64, expected: f64, case: &str, field: &str, index: usize) {
    if actual.is_nan() || expected.is_nan() {
        assert!(
            actual.is_nan() && expected.is_nan(),
            "{case}: {field}[{index}] {actual} != golden {expected}"
        );
        return;
    }
    assert!(
        (actual - expected).abs() <= 1e-12,
        "{case}: {field}[{index}] {actual} != golden {expected}"
    );
}

#[test]
fn math_dossier_ts_golden_matches_pandas_scipy() {
    let raw = std::fs::read_to_string(math_dossier_dir().join("ts_golden.json"))
        .expect("ts_golden.json should be committed");
    let golden: serde_json::Value =
        serde_json::from_str(&raw).expect("ts_golden.json is valid JSON");
    assert_eq!(
        golden["schema"].as_str(),
        Some("math-dossier-ts-golden.v3"),
        "golden schema pinned"
    );
    assert_eq!(
        golden["data_class"].as_str(),
        Some("mathematical-vector"),
        "D1 ts cases are mathematical vectors, not market data"
    );
    let cases = golden["cases"].as_array().expect("golden cases array");
    assert!(!cases.is_empty(), "golden must contain cases");
    for case in cases {
        let label = case["label"].as_str().expect("case label");
        let x = golden_float_vec(&case["x"], label, "x");
        let w = case["w"].as_u64().expect("case w") as usize;
        let expected_mean = golden_float_vec(&case["ts_mean"], label, "ts_mean");
        let expected_std = golden_float_vec(&case["ts_std"], label, "ts_std");
        let expected_rank = golden_float_vec(&case["ts_rank"], label, "ts_rank");
        let mean = super::kernels::ts_mean(&x, w);
        let std = super::kernels::ts_std(&x, w);
        let rank = super::kernels::ts_rank(&x, w);
        assert_eq!(mean.len(), expected_mean.len(), "{label}: ts_mean len");
        assert_eq!(std.len(), expected_std.len(), "{label}: ts_std len");
        assert_eq!(rank.len(), expected_rank.len(), "{label}: ts_rank len");
        for i in 0..mean.len() {
            golden_assert_close(mean[i], expected_mean[i], label, "ts_mean", i);
            golden_assert_close(std[i], expected_std[i], label, "ts_std", i);
            golden_assert_close(rank[i], expected_rank[i], label, "ts_rank", i);
        }
    }

    let extended_cases = golden["extended_cases"]
        .as_array()
        .expect("extended golden cases array");
    assert_eq!(extended_cases.len(), 5, "extended reference-vector pin");
    for case in extended_cases {
        let label = case["label"].as_str().expect("extended case label");
        let x = golden_float_vec(&case["x"], label, "x");
        let y = golden_float_vec(&case["y"], label, "y");
        let w = case["w"].as_u64().expect("extended case w") as usize;
        let expected_corr = golden_float_vec(&case["ts_correlation"], label, "ts_correlation");
        let expected_resi = golden_float_vec(&case["ts_resi"], label, "ts_resi");
        let expected_count = golden_float_vec(&case["ts_count"], label, "ts_count");
        let expected_decay = golden_float_vec(&case["ts_decay_linear"], label, "ts_decay_linear");
        let corr = super::kernels::ts_corr(&x, &y, w);
        let (_, _, resi) = super::kernels::ts_regression(&x, w);
        let count = super::kernels::ts_count(&x, w);
        let decay = super::kernels::ts_decay_linear(&x, w);
        for i in 0..x.len() {
            golden_assert_close(corr[i], expected_corr[i], label, "ts_correlation", i);
            golden_assert_close(resi[i], expected_resi[i], label, "ts_resi", i);
            golden_assert_close(count[i], expected_count[i], label, "ts_count", i);
            golden_assert_close(decay[i], expected_decay[i], label, "ts_decay_linear", i);
        }
    }

    let sma_cases = golden["sma_cases"]
        .as_array()
        .expect("SMA golden cases array");
    assert_eq!(sma_cases.len(), 1, "SMA reference-vector pin");
    for case in sma_cases {
        let label = case["label"].as_str().expect("SMA case label");
        let x = golden_float_vec(&case["x"], label, "x");
        let w = case["w"].as_u64().expect("SMA case w") as usize;
        let m = case["m"].as_f64().expect("SMA case m");
        let expected = golden_float_vec(&case["sma"], label, "sma");
        let actual = super::kernels::sma(&x, w, m / w as f64);
        for i in 0..x.len() {
            golden_assert_close(actual[i], expected[i], label, "sma", i);
        }
    }

    let elementwise_cases = golden["elementwise_cases"]
        .as_array()
        .expect("elementwise golden cases array");
    assert_eq!(
        elementwise_cases.len(),
        1,
        "elementwise reference-vector pin"
    );
    for case in elementwise_cases {
        let label = case["label"].as_str().expect("elementwise case label");
        let x = golden_float_vec(&case["x"], label, "x");
        let y = golden_float_vec(&case["y"], label, "y");
        let expected_sign = golden_float_vec(&case["sign"], label, "sign");
        let expected_min = golden_float_vec(&case["min"], label, "min");
        let expected_max = golden_float_vec(&case["max"], label, "max");
        let left = ndarray::Array2::from_shape_vec((1, x.len()), x).unwrap();
        let right = ndarray::Array2::from_shape_vec((1, y.len()), y).unwrap();
        let sign = super::kernels::elementwise_unary(left.view(), "sign").unwrap();
        let minimum = super::kernels::elementwise_binary(left.view(), right.view(), "min").unwrap();
        let maximum = super::kernels::elementwise_binary(left.view(), right.view(), "max").unwrap();
        for i in 0..expected_sign.len() {
            golden_assert_close(sign[[0, i]], expected_sign[i], label, "sign", i);
            golden_assert_close(minimum[[0, i]], expected_min[i], label, "min", i);
            golden_assert_close(maximum[[0, i]], expected_max[i], label, "max", i);
            if expected_sign[i] == 0.0 {
                assert_eq!(
                    sign[[0, i]].to_bits(),
                    expected_sign[i].to_bits(),
                    "{label}: sign[{i}] signed-zero drift"
                );
            }
        }
    }

    let boolean_cases = golden["boolean_cases"]
        .as_array()
        .expect("boolean golden cases array");
    assert_eq!(boolean_cases.len(), 1, "boolean reference-table pin");
    for case in boolean_cases {
        let label = case["label"].as_str().expect("boolean case label");
        let x = golden_float_vec(&case["x"], label, "x");
        let y = golden_float_vec(&case["y"], label, "y");
        let left = ndarray::Array2::from_shape_vec((1, x.len()), x).unwrap();
        let right = ndarray::Array2::from_shape_vec((1, y.len()), y).unwrap();
        for op in ["gt", "ge", "lt", "le", "eq", "ne", "and", "or"] {
            let expected = golden_float_vec(&case[op], label, op);
            let actual = super::kernels::elementwise_binary(left.view(), right.view(), op).unwrap();
            for (index, expected) in expected.into_iter().enumerate() {
                assert_eq!(
                    actual[[0, index]].to_bits(),
                    expected.to_bits(),
                    "{label}: {op}[{index}]"
                );
            }
        }
        let expected = golden_float_vec(&case["not"], label, "not");
        let actual = super::kernels::elementwise_unary(left.view(), "not").unwrap();
        for (index, expected) in expected.into_iter().enumerate() {
            assert_eq!(
                actual[[0, index]].to_bits(),
                expected.to_bits(),
                "{label}: not[{index}]"
            );
        }
    }

    let vector_count_cases = golden["vector_count_cases"]
        .as_array()
        .expect("vector-count golden cases array");
    assert_eq!(vector_count_cases.len(), 4, "vector-count fixture pin");
    for case in vector_count_cases {
        let label = case["label"].as_str().expect("vector-count case label");
        let vector = golden_float_vec(&case["vector"], label, "vector");
        let expected = case["vec_count"].as_f64().expect("vec_count value");
        let actual = super::kernels::vec_reduce(&vector, super::VecReduceOp::Count);
        assert_eq!(actual.to_bits(), expected.to_bits(), "{label}: vec_count");
    }
}

#[test]
fn math_dossier_ts_manifest_pins_generator_versions_and_hash() {
    use sha2::{Digest, Sha256};

    let manifest_raw = std::fs::read_to_string(math_dossier_dir().join("ts_manifest.json"))
        .expect("ts_manifest.json should be committed");
    let manifest: serde_json::Value =
        serde_json::from_str(&manifest_raw).expect("ts_manifest.json is valid JSON");
    assert_eq!(
        manifest["schema"].as_str(),
        Some("math-dossier-ts-manifest.v3")
    );
    assert_eq!(manifest["python"].as_str(), Some("3.14.0"));
    assert_eq!(manifest["numpy"].as_str(), Some("2.5.2"));
    assert_eq!(manifest["pandas"].as_str(), Some("3.0.5"));
    assert_eq!(manifest["scipy"].as_str(), Some("1.17.0"));
    assert_eq!(manifest["output"]["case_count"].as_u64(), Some(5040));
    assert_eq!(manifest["output"]["extended_case_count"].as_u64(), Some(5));
    assert_eq!(manifest["output"]["sma_case_count"].as_u64(), Some(1));
    assert_eq!(
        manifest["output"]["elementwise_case_count"].as_u64(),
        Some(1)
    );
    assert_eq!(manifest["output"]["boolean_case_count"].as_u64(), Some(1));
    assert_eq!(
        manifest["output"]["vector_count_case_count"].as_u64(),
        Some(4)
    );
    let golden_bytes = std::fs::read(math_dossier_dir().join("ts_golden.json")).unwrap();
    let computed = Sha256::digest(golden_bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    assert_eq!(
        manifest["output"]["sha256"].as_str(),
        Some(computed.as_str()),
        "manifest hash must pin the exact committed golden"
    );
    let apis = manifest["reference_apis"]
        .as_array()
        .expect("reference API list")
        .iter()
        .filter_map(serde_json::Value::as_str)
        .collect::<Vec<_>>();
    for required in [
        "pandas.Series.rolling(window=w, min_periods=2).corr(other)",
        "scipy.stats.linregress(x=valid_window_indices, y=valid_values)",
        "numpy.count_nonzero(~numpy.isnan(window))",
        concat!(
            "weights = numpy.arange(w-size+1, w+1, dtype='float64'); ",
            "valid = ~numpy.isnan(window); ",
            "numpy.dot(window[valid], weights[valid]) / weights[valid].sum()"
        ),
        "numpy.sign / numpy.minimum / numpy.maximum",
        "numpy.greater / greater_equal / less / less_equal / equal / not_equal",
        "numpy.logical_and / logical_or / logical_not",
        "numpy.count_nonzero(~numpy.isnan(vector))",
        "pandas.Series.ewm(alpha=m/w, adjust=False).mean()",
    ] {
        assert!(
            apis.contains(&required),
            "missing reference API pin: {required}"
        );
    }
}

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
        let mean = super::kernels::ts_mean(&x, w);
        let std = super::kernels::ts_std(&x, w);
        let rank = super::kernels::ts_rank(&x, w);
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
// cr-064 (expr I-31): per-day PIT participation mask — real-lake anchors.
// ---------------------------------------------------------------------------

/// Real lake close series for one extra (non-fixture) symbol over the
/// fixture window: read straight from the tushare daily hive partitions
/// through the organ's parquet reader (same rows the TushareHiveSource
/// serves — no synthetic values).
fn lake_close_series(root: &std::path::Path, symbol: &str, days: &[i64]) -> Vec<Option<f64>> {
    use arrow::array::{Array, Float32Array, Float64Array};
    let mut out = Vec::with_capacity(days.len());
    for day in days {
        let path = root
            .join("hive")
            .join("daily")
            .join(format!("trade_date={day}"))
            .join(format!("{day}.parquet"));
        let batch = alfars_data::legacy::research::universe::read_batch(&path, "hive/daily")
            .unwrap_or_else(|e| panic!("lake day file {path:?} unreadable: {e:?}"));
        let mut hit: Option<f64> = None;
        for row in 0..batch.num_rows() {
            let code = alfars_data::legacy::research::universe::cell_str(&batch, "ts_code", row)
                .unwrap_or_else(|| panic!("ts_code missing on row {row}"));
            if code != symbol {
                continue;
            }
            if let Some(col) = batch.column_by_name("close") {
                if let Some(values) = col.as_any().downcast_ref::<Float64Array>() {
                    if !values.is_null(row) {
                        hit = Some(values.value(row));
                    }
                } else if let Some(values) = col.as_any().downcast_ref::<Float32Array>() {
                    if !values.is_null(row) {
                        hit = Some(values.value(row) as f64);
                    }
                }
            }
            break;
        }
        out.push(hit);
    }
    out
}

/// Build a Participation over the panel rows from the organ's per-day
/// membership for `base` (real index_weight), mapped onto panel instrument
/// ids; the extra non-member symbol is excluded by id (recomputed from the
/// organ, never pinned).
/// Golden constants (recomputed from the lake, 2026-08-16, ds review-2):
/// hs300 historical member union = 949; revision segments = 64 (avg 4.0
/// days); survivor overlap of the current 300 with historical members:
/// 20160630 = 139, 20181228 = 181, 20221230 = 223 — the static-list bias
/// the mask eliminates.
fn real_participation(
    rows: &[TradingDate],
    instruments: &[InstrumentId],
    symbols: &[String],
    extra: &str,
) -> crate::eval::Participation {
    let organ =
        alfars_data::legacy::research::universe::UniverseLake::from_config_root().expect("organ");
    let dates: Vec<Date> = rows
        .iter()
        .map(|r| Date::from_days(r.days() as u32))
        .collect();
    let mask = organ
        .participation("000300.SH", &[], &dates)
        .expect("real hs300 (000300.SH) mask");
    let extra_id = if extra.is_empty() {
        None
    } else {
        Some(alfars_data::storage::sources::stable_instrument_id(extra))
    };
    let members: Vec<std::collections::BTreeSet<InstrumentId>> = mask
        .iter()
        .map(|(_, names)| {
            instruments
                .iter()
                .enumerate()
                .filter(|(i, id)| Some(**id) != extra_id && names.contains(&symbols[*i]))
                .map(|(_, id)| *id)
                .collect()
        })
        .collect();
    let fingerprint =
        alfars_data::legacy::research::universe::UniverseLake::participation_fingerprint(
            "000300.SH",
            &[],
            &mask,
        );
    crate::eval::Participation {
        members,
        min_count: 0,
        fingerprint,
    }
}

#[test]
fn cs_rank_universe_mask_per_day_real_data() {
    const ANCHOR: &str = "cs_rank_universe_mask_per_day_real_data";
    let (panel, _registry) = real_close_panel(ANCHOR);
    let rows: Vec<TradingDate> = panel.dates().to_vec();
    let mut instruments = panel.instruments().to_vec();
    let mut symbols = vec!["000001.SZ".to_string(), "000002.SZ".to_string()];
    // A real non-member: first candidate the organ itself excludes today.
    let organ =
        alfars_data::legacy::research::universe::UniverseLake::from_config_root().expect("organ");
    let d0 = Date::from_days(rows[0].days() as u32);
    let day0_members: std::collections::BTreeSet<String> = organ
        .members("000300.SH", &[], d0)
        .expect("members")
        .into_iter()
        .collect();
    let extra = ["600731.SH", "000005.SZ", "600000.SH", "600006.SH"]
        .into_iter()
        .find(|c| !day0_members.contains(*c))
        .expect("at least one candidate outside hs300");
    // Real close values for the extra symbol from the lake day files.
    let root = alfars_data::testkit::require_tushare_root(ANCHOR);
    let days: Vec<i64> = rows
        .iter()
        .map(|r| {
            let d = Date::from_days(r.days() as u32);
            let y = 1970 + d.days() / 365;
            let _ = y;
            date_to_yyyymmdd(d)
        })
        .collect();
    let extra_close = lake_close_series(&root, extra, &days);
    assert!(
        extra_close.iter().all(Option::is_some),
        "{ANCHOR}: extra symbol must have real rows on all fixture days"
    );
    let extra_id0 = alfars_data::storage::sources::stable_instrument_id(extra);
    let _ = extra_id0;
    instruments.push(extra_id0);
    symbols.push(extra.to_string());
    // PanelCore requires the instrument axis strictly increasing — order
    // the (id, column) pairs by id before flattening.
    let mut order: Vec<usize> = (0..instruments.len()).collect();
    order.sort_by_key(|&i| instruments[i].as_u64());

    // Reassemble the panel with the third (non-member) instrument column.
    let n0 = panel.instruments().len();
    let values0: Vec<f64> = panel
        .field_values(&FieldName::new("close"))
        .expect("real close field")
        .to_vec();
    let missing0: Vec<Option<MissingReason>> = panel
        .field_missing(&FieldName::new("close"))
        .expect("real close missing")
        .to_vec();
    let n = instruments.len();
    let mut values = Vec::with_capacity(rows.len() * n);
    let mut missing: Vec<Option<MissingReason>> = Vec::with_capacity(rows.len() * n);
    let mut sorted_instruments = Vec::with_capacity(instruments.len());
    let mut sorted_symbols = Vec::with_capacity(instruments.len());
    for &i in &order {
        sorted_instruments.push(instruments[i]);
        sorted_symbols.push(symbols[i].clone());
    }
    let extra_col = order.iter().position(|&i| i == n0).expect("extra column");
    let extra_id_sorted = sorted_instruments[extra_col];
    for r in 0..rows.len() {
        for &i in &order {
            if i < n0 {
                values.push(values0[r * n0 + i]);
                missing.push(missing0[r * n0 + i].clone());
            } else {
                values.push(extra_close[r].expect("real close"));
                missing.push(None);
            }
        }
    }
    let core = PanelCore::try_new(1, rows.clone(), sorted_instruments.clone(), values, missing)
        .expect("extended real panel");
    let version = panel.version().clone();
    let extended = Panel::try_new(core, Vec::new(), version).expect("extended panel");

    let reg = platform();
    let engine = crate::eval::EvalEngine::new(&reg);
    let expr = parse("cs_rank(close)");
    let mask = real_participation(&rows, &sorted_instruments, &sorted_symbols, extra);
    // Participation counts recomputed independently: the organ's day set
    // intersected with the two fixture symbols (the extra is excluded).
    let organ2 =
        alfars_data::legacy::research::universe::UniverseLake::from_config_root().expect("organ");
    for (r, row) in rows.iter().enumerate() {
        let d = Date::from_days(row.days() as u32);
        let names: std::collections::BTreeSet<String> = organ2
            .members("000300.SH", &[], d)
            .expect("members")
            .into_iter()
            .collect();
        let expected = ["000001.SZ", "000002.SZ"]
            .iter()
            .filter(|s| names.contains(**s))
            .count();
        assert_eq!(
            mask.members[r].len(),
            expected,
            "{ANCHOR}: day {r} participation count = organ members ∩ panel symbols"
        );
    }
    let request =
        eval_request_with_mask(expr, vec![ExprInput::panel(extended)], Some(mask.clone()));
    let value = engine
        .evaluate_batch(&request)
        .unwrap_or_else(|e| panic!("{ANCHOR}: masked cs_rank failed: {e:?}"));
    // Non-member cells: NaN + NotInUniverse on EVERY fixture day; member
    // cells (per the organ's own day set — the fixture pair may be partial
    // members) are finite with no NotInUniverse.
    for r in 0..rows.len() {
        let offset = r * n + extra_col;
        assert!(
            value.values()[offset].is_nan(),
            "{ANCHOR}: non-member cell must be NaN"
        );
        assert_eq!(
            value.missing()[offset],
            Some(MissingReason::NotInUniverse),
            "{ANCHOR}: non-member cell must carry NotInUniverse"
        );
        for i in 0..n {
            let offset = r * n + i;
            if mask.members[r].contains(&sorted_instruments[i]) {
                assert!(
                    value.values()[offset].is_finite(),
                    "{ANCHOR}: member cell must be finite (day {r}, col {i})"
                );
                assert_ne!(
                    value.missing()[offset],
                    Some(MissingReason::NotInUniverse),
                    "{ANCHOR}: member cell must not be NotInUniverse"
                );
            } else {
                assert_eq!(
                    value.missing()[offset],
                    Some(MissingReason::NotInUniverse),
                    "{ANCHOR}: fixture non-member must be NotInUniverse (day {r}, col {i})"
                );
            }
        }
        let _ = extra_id_sorted;
    }
}

#[test]
fn cs_participation_floor_fail_closed() {
    const ANCHOR: &str = "cs_participation_floor_fail_closed";
    let (panel, _registry) = real_close_panel(ANCHOR);
    let rows: Vec<TradingDate> = panel.dates().to_vec();
    let instruments = panel.instruments().to_vec();
    let symbols = vec!["000001.SZ".to_string(), "000002.SZ".to_string()];
    let mut mask = real_participation(&rows, &instruments, &symbols, "");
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
    let (panel, _registry) = real_close_panel(ANCHOR);
    let rows: Vec<TradingDate> = panel.dates().to_vec();
    let instruments = panel.instruments().to_vec();
    let symbols = vec!["000001.SZ".to_string(), "000002.SZ".to_string()];
    let mask = real_participation(&rows, &instruments, &symbols, "");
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
    // Same definition + same lake ⇒ same fingerprint (recompute).
    let again = real_participation(&rows, &instruments, &symbols, "");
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
        vec![ExprInput::panel(real_close_panel(&format!("{ANCHOR}-b")).0)],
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

fn date_to_yyyymmdd(d: Date) -> i64 {
    // Civil from days: reuse the temporal conversion via as_naive-equivalent
    // through the existing formatting helper used in mod.rs (fmt_day).
    let text = format!(
        "{}",
        alfars_core::time::Date::from_days(d.days())
            .as_naive()
            .format("%Y%m%d")
    );
    text.parse().expect("yyyymmdd")
}

fn oracle_numeric_vector(case: &serde_json::Value, name: &str) -> Vec<f64> {
    case["inputs"][name]
        .as_array()
        .unwrap_or_else(|| panic!("oracle case lacks input {name}"))
        .iter()
        .map(|bits| {
            f64::from_bits(
                u64::from_str_radix(bits.as_str().expect("hexadecimal f64 bits"), 16)
                    .expect("valid hexadecimal f64 bits"),
            )
        })
        .collect()
}

fn oracle_numeric_matrix(case: &serde_json::Value, name: &str) -> Vec<Vec<f64>> {
    case["inputs"][name]
        .as_array()
        .unwrap_or_else(|| panic!("oracle case lacks matrix input {name}"))
        .iter()
        .map(|row| {
            row.as_array()
                .expect("oracle matrix row")
                .iter()
                .map(|bits| {
                    f64::from_bits(
                        u64::from_str_radix(bits.as_str().expect("hexadecimal f64 bits"), 16)
                            .expect("valid hexadecimal f64 bits"),
                    )
                })
                .collect()
        })
        .collect()
}

fn kernel_oracle_output(operator: &str, case: &serde_json::Value) -> Vec<f64> {
    use crate::ast::VecReduceOp;
    use crate::kernels::{self, CsAgg};

    let x = oracle_numeric_vector(case, "x_f64_bits");
    let y = oracle_numeric_vector(case, "y_f64_bits");
    let parameters = &case["parameters"];
    let w = parameters["w"].as_u64().unwrap_or(3) as usize;
    let q = parameters["q"].as_f64().unwrap_or(0.5);
    let n = parameters["n"].as_f64().unwrap_or(1.0);
    let m = parameters["m"].as_f64().unwrap_or(1.0);
    let k = parameters["k"].as_u64().unwrap_or(3) as usize;
    match operator {
        "add" | "sub" | "mul" | "div" | "pow" | "power" | "gt" | "ge" | "lt" | "le" | "eq"
        | "ne" | "and" | "or" | "min" | "max" => x
            .iter()
            .zip(&y)
            .map(|(left, right)| {
                kernels::binary_value(
                    *left,
                    *right,
                    if operator == "power" { "pow" } else { operator },
                )
                .expect("registered binary kernel")
            })
            .collect(),
        "neg" | "abs" | "sign" | "log" | "log10" | "exp" | "sqrt" | "not" => x
            .iter()
            .map(|value| kernels::unary_value(*value, operator).expect("registered unary kernel"))
            .collect(),
        "returns" => kernels::returns(&x),
        "quesval" => kernels::quesval(
            &oracle_numeric_vector(case, "threshold_f64_bits"),
            &oracle_numeric_vector(case, "c_f64_bits"),
            &oracle_numeric_vector(case, "a_f64_bits"),
            &oracle_numeric_vector(case, "b_f64_bits"),
        ),
        "quesval2" => kernels::quesval2(
            &x,
            &y,
            &oracle_numeric_vector(case, "a_f64_bits"),
            &oracle_numeric_vector(case, "b_f64_bits"),
        ),
        "ts_mean" => kernels::ts_mean(&x, w),
        "ts_sum" => kernels::ts_sum(&x, w),
        "ts_count" => kernels::ts_count(&x, w),
        "ts_std" => kernels::ts_std(&x, w),
        "ts_max" => kernels::ts_max(&x, w),
        "ts_min" => kernels::ts_min(&x, w),
        "ts_rank" => kernels::ts_rank(&x, w),
        "ts_delta" => kernels::ts_delta(&x, w),
        "ts_delay" => kernels::ts_delay(&x, w),
        "ts_product" => kernels::ts_product(&x, w),
        "ts_slope" | "ts_rsquare" | "ts_resi" => {
            let (slope, rsquare, residual) = kernels::ts_regression(&x, w);
            match operator {
                "ts_slope" => slope,
                "ts_rsquare" => rsquare,
                _ => residual,
            }
        }
        "ts_decay_linear" | "ts_wma" => kernels::ts_decay_linear(&x, w),
        "ts_argmax" => kernels::ts_argmax(&x, w),
        "ts_argmin" => kernels::ts_argmin(&x, w),
        "ts_correlation" => kernels::ts_corr(&x, &y, w),
        "ts_cov" => kernels::ts_cov(&x, &y, w),
        "ts_quantile" => kernels::ts_quantile(&x, w, q),
        "sma" => kernels::sma(&x, w, m / w as f64),
        "cs_rank" | "cs_scale" | "cs_zscore" | "cs_winsor" | "cs_cap_neu" | "cs_mean"
        | "cs_sum" | "cs_max" | "cs_min" | "cs_median" | "cs_quantile" => {
            let panel = x.iter().map(|value| vec![*value]).collect::<Vec<_>>();
            let output = match operator {
                "cs_rank" => kernels::cs_rank(&panel),
                "cs_scale" => kernels::cs_scale(&panel),
                "cs_zscore" => kernels::cs_zscore(&panel),
                "cs_winsor" => kernels::cs_winsor(&panel, n),
                "cs_cap_neu" => {
                    let cap = oracle_numeric_vector(case, "cap_f64_bits")
                        .into_iter()
                        .map(|value| vec![value])
                        .collect::<Vec<_>>();
                    kernels::cs_cap_neu(&panel, &cap)
                }
                "cs_mean" => kernels::cs_aggregate(&panel, CsAgg::Mean),
                "cs_sum" => kernels::cs_aggregate(&panel, CsAgg::Sum),
                "cs_max" => kernels::cs_aggregate(&panel, CsAgg::Max),
                "cs_min" => kernels::cs_aggregate(&panel, CsAgg::Min),
                "cs_median" => kernels::cs_aggregate(&panel, CsAgg::Median),
                _ => kernels::cs_aggregate(&panel, CsAgg::Quantile(q)),
            };
            output.into_iter().map(|column| column[0]).collect()
        }
        "vec_std" | "vec_mean" | "vec_sum" | "vec_min" | "vec_max" | "vec_count" => {
            let reduction = match operator {
                "vec_std" => VecReduceOp::Std,
                "vec_mean" => VecReduceOp::Mean,
                "vec_sum" => VecReduceOp::Sum,
                "vec_min" => VecReduceOp::Min,
                "vec_max" => VecReduceOp::Max,
                _ => VecReduceOp::Count,
            };
            oracle_numeric_matrix(case, "vector_f64_bits")
                .iter()
                .map(|row| kernels::vec_reduce(row, reduction))
                .collect()
        }
        "vec_index" => oracle_numeric_matrix(case, "vector_f64_bits")
            .iter()
            .map(|row| kernels::vec_index(row, k).expect("in-range oracle vec_index"))
            .collect(),
        other => panic!("no direct numerical kernel for {other}"),
    }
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
fn expr_operator_oracle_v2_v3_successor_identity_is_pinned() {
    use sha2::{Digest, Sha256};

    const KERNEL_V2: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/golden/math_dossier/expr_operator_kernel_oracle_v2.json"
    ));
    const PUBLIC_V2: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/golden/math_dossier/expr_operator_public_oracle_v2.json"
    ));
    const KERNEL_V3: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/golden/math_dossier/expr_operator_kernel_oracle_v3.json"
    ));
    const PUBLIC_V3: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/golden/math_dossier/expr_operator_public_oracle_v3.json"
    ));

    assert_eq!(
        format!("{:x}", Sha256::digest(KERNEL_V2)),
        "fa8a1f3d25d58fa25251ee4ecf236e8e41219e42ef0b5caca5df0821750563f6"
    );
    assert_eq!(
        format!("{:x}", Sha256::digest(PUBLIC_V2)),
        "50546e8c1c6c752abe38cc59efe1fa6882c72ff8dda65a91d52cd9a98241b3e9"
    );
    assert_eq!(
        format!("{:x}", Sha256::digest(KERNEL_V3)),
        "42c35bdc342a2863fc4ac79284a3deb2d5641bd2a308e454fa17d90f7de94796"
    );
    assert_eq!(
        format!("{:x}", Sha256::digest(PUBLIC_V3)),
        "783b6d31f12050234c1db11fb1ef5218fb653567c512e88a78adcd2109b98e5d"
    );

    let v2: serde_json::Value = serde_json::from_slice(KERNEL_V2).expect("kernel v2 JSON");
    let v3: serde_json::Value = serde_json::from_slice(KERNEL_V3).expect("kernel v3 JSON");
    let signed_zero_bits = |oracle: &serde_json::Value| {
        oracle["operators"]
            .as_array()
            .expect("operator rows")
            .iter()
            .find(|row| row["operator"] == "ts_quantile")
            .expect("ts_quantile row")["cases"]
            .as_array()
            .expect("ts_quantile cases")
            .iter()
            .find(|case| case["category"] == "signed-zero")
            .expect("signed-zero case")["expected_outcome"]["f64_bits"]
            .as_array()
            .expect("signed-zero bits")
            .iter()
            .map(|bits| bits.as_str().expect("hex bits").to_string())
            .collect::<Vec<_>>()
    };
    let v2_bits = signed_zero_bits(&v2);
    let v3_bits = signed_zero_bits(&v3);
    assert_eq!(v2_bits[0], "0000000000000000");
    assert_eq!(v2_bits[2], "0000000000000000");
    assert_eq!(v3_bits[0], "8000000000000000");
    assert_eq!(v3_bits[2], "8000000000000000");
}

#[test]
fn expr_operator_oracle_v3_v4_successor_identity_and_delta_are_pinned() {
    use sha2::{Digest, Sha256};

    const KERNEL_V3: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/golden/math_dossier/expr_operator_kernel_oracle_v3.json"
    ));
    const PUBLIC_V3: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/golden/math_dossier/expr_operator_public_oracle_v3.json"
    ));
    const KERNEL_V4: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/golden/math_dossier/expr_operator_kernel_oracle_v4.json"
    ));
    const PUBLIC_V4: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/golden/math_dossier/expr_operator_public_oracle_v4.json"
    ));

    assert_eq!(
        format!("{:x}", Sha256::digest(KERNEL_V4)),
        "3fbe93c689bea75c36936a5564c89f143ec1a1738ce0073b55fa8203ec25b981"
    );
    assert_eq!(
        format!("{:x}", Sha256::digest(PUBLIC_V4)),
        "e3ca259d1e4ead81710d10bf3976f878191e8dde03fdd7edd5030135e07d71d0"
    );

    let kernel_v3: serde_json::Value = serde_json::from_slice(KERNEL_V3).expect("kernel v3 JSON");
    let mut kernel_v4: serde_json::Value =
        serde_json::from_slice(KERNEL_V4).expect("kernel v4 JSON");
    assert_eq!(kernel_v3["case_count"], 438);
    assert_eq!(kernel_v4["case_count"], 444);
    assert_eq!(
        kernel_v4["generator"],
        "scripts/math_dossier/gen_expr_operator_oracle_v4.py"
    );
    assert_eq!(kernel_v4["schema"], "alfars.expr-operator-kernel-oracle.v4");

    let counterexample_operators = ["ts_quantile", "cs_median", "cs_quantile"];
    for operator in counterexample_operators {
        let old_case_count = kernel_v3["operators"]
            .as_array()
            .expect("v3 operator rows")
            .iter()
            .find(|row| row["operator"] == operator)
            .unwrap_or_else(|| panic!("v3 lacks {operator}"))["cases"]
            .as_array()
            .expect("v3 numerical cases")
            .len();
        let cases = kernel_v4["operators"]
            .as_array_mut()
            .expect("v4 operator rows")
            .iter_mut()
            .find(|row| row["operator"] == operator)
            .unwrap_or_else(|| panic!("v4 lacks {operator}"))["cases"]
            .as_array_mut()
            .expect("v4 numerical cases");
        assert_eq!(cases.len(), old_case_count + 2, "{operator} additions");

        let additions = &cases[old_case_count..];
        assert_eq!(
            additions
                .iter()
                .map(|case| case["case_id"].as_str().expect("counterexample case id"))
                .collect::<Vec<_>>(),
            vec![
                format!("expr-oracle/{operator}/signed-zero/002"),
                format!("expr-oracle/{operator}/signed-zero/003"),
            ]
        );
        assert_eq!(
            additions[0]["inputs"]["x_f64_bits"],
            serde_json::json!(["0000000000000000", "8000000000000000", "bff0000000000000"])
        );
        assert_eq!(
            additions[1]["inputs"]["x_f64_bits"],
            serde_json::json!(["0000000000000000", "8000000000000000", "3ff0000000000000"])
        );
        assert_eq!(
            additions[0]["external_authority"]["ordered_f64_bits"],
            serde_json::json!(["bff0000000000000", "0000000000000000", "8000000000000000"])
        );
        assert_eq!(
            additions[1]["external_authority"]["ordered_f64_bits"],
            serde_json::json!(["0000000000000000", "8000000000000000", "3ff0000000000000"])
        );
        assert_eq!(
            additions[0]["external_authority"]["selected_f64_bits"],
            "0000000000000000"
        );
        assert_eq!(
            additions[1]["external_authority"]["selected_f64_bits"],
            "8000000000000000"
        );
        assert!(
            additions
                .iter()
                .all(|case| case["comparison_mode"] == "exact_f64_bits_or_both_nan"),
            "{operator} signed-zero cases remain exact-bit comparisons"
        );
        cases.truncate(old_case_count);
    }

    kernel_v4["case_count"] = kernel_v3["case_count"].clone();
    kernel_v4["generator"] = kernel_v3["generator"].clone();
    kernel_v4["schema"] = kernel_v3["schema"].clone();
    assert_eq!(
        kernel_v4, kernel_v3,
        "kernel v4 delta is exactly metadata plus six counterexamples"
    );

    let public_v3: serde_json::Value = serde_json::from_slice(PUBLIC_V3).expect("public v3 JSON");
    let mut public_v4: serde_json::Value =
        serde_json::from_slice(PUBLIC_V4).expect("public v4 JSON");
    assert_eq!(
        public_v4["generator"],
        "scripts/math_dossier/gen_expr_operator_oracle_v4.py"
    );
    assert_eq!(public_v4["schema"], "alfars.expr-operator-public-oracle.v4");
    public_v4["generator"] = public_v3["generator"].clone();
    public_v4["schema"] = public_v3["schema"].clone();
    assert_eq!(
        public_v4, public_v3,
        "public v4 changes only immutable successor metadata because mathematical vectors cannot make market-path claims"
    );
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

fn kernel_oracle_mismatches(
    operator: &str,
    case: &serde_json::Value,
    actual: &[f64],
) -> Vec<String> {
    let expected = case["expected_outcome"]["f64_bits"]
        .as_array()
        .expect("kernel value bits");
    assert_eq!(actual.len(), expected.len(), "{operator} kernel length");
    case["comparison_mode"]
        .as_str()
        .expect("kernel case comparison mode");
    let tau = case["tau"].as_f64().unwrap_or(0.0);
    let expected_count = expected.len();
    let mut mismatches = Vec::new();
    for (offset, (actual, bits)) in actual.iter().zip(expected).enumerate() {
        let expected = f64::from_bits(
            u64::from_str_radix(bits.as_str().expect("kernel f64 bits"), 16)
                .expect("valid kernel f64 bits"),
        );
        let mode = oracle_value_comparison_mode(case, offset, expected_count);
        if let Some(detail) = oracle_value_mismatch(*actual, expected, mode, tau) {
            mismatches.push(format!(
                "{operator} mismatch in {} at offset {offset} ({mode}): {detail}",
                case["case_id"]
            ));
        }
    }
    mismatches
}

#[test]
fn expr_operator_oracle_kernel_closure() {
    const ORACLE: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/golden/math_dossier/expr_operator_kernel_oracle_v4.json"
    ));
    let oracle: serde_json::Value = serde_json::from_str(ORACLE).expect("kernel oracle JSON");
    let rows = oracle["operators"]
        .as_array()
        .expect("kernel operator rows");
    assert_eq!(rows.len(), 68, "approved CR-100 kernel roster");
    let mut numerical_cases = 0;
    let mut construction_or_hygiene_cases = 0;
    let mut mismatches = Vec::new();
    for row in rows {
        let operator = row["operator"].as_str().expect("kernel operator");
        if row["status"] == "typed-rejection" {
            continue;
        }
        for case in row["cases"].as_array().expect("kernel cases") {
            if case["expected_outcome"]["kind"] == "error" {
                construction_or_hygiene_cases += 1;
                continue;
            }
            numerical_cases += 1;
            let actual = kernel_oracle_output(operator, case);
            mismatches.extend(kernel_oracle_mismatches(operator, case, &actual));
        }
    }
    assert_eq!(numerical_cases, 387, "every approved direct numerical case");
    assert_eq!(
        construction_or_hygiene_cases, 57,
        "error cases are checked at construction/engine hygiene, never invented by pure kernels"
    );
    assert!(
        mismatches.is_empty(),
        "direct kernel oracle mismatches:\n{}",
        mismatches.join("\n")
    );
}

#[test]
fn expr_ts_rank_missing_current_is_missing() {
    let actual = super::kernels::ts_rank(&[1.0, f64::NAN, 3.0, 4.0], 3);
    assert_eq!(actual[0], 0.5, "one valid current sample ranks at 0.5");
    assert!(
        actual[1].is_nan(),
        "a missing current value has no current-window percentile"
    );
    assert_eq!(actual[2], 1.0);
    assert_eq!(actual[3], 1.0);
}

fn construction_error_source(operator: &str) -> Option<String> {
    let source = match operator {
        "ts_mean" | "ts_sum" | "ts_count" | "ts_std" | "ts_max" | "ts_min" | "ts_rank"
        | "ts_delta" | "ts_delay" | "ts_product" | "ts_slope" | "ts_rsquare" | "ts_resi"
        | "ts_decay_linear" | "ts_wma" | "ts_argmax" | "ts_argmin" => {
            format!("{operator}(1d:close, 0)")
        }
        "ts_correlation" | "ts_cov" => {
            format!("{operator}(1d:close, 1d:open, 0)")
        }
        "ts_quantile" => "ts_quantile(1d:close, 3, -0.1)".to_string(),
        "sma" => "sma(1d:close, 0, 1)".to_string(),
        "cs_zscore" => "cs_zscore(1d:close, 1)".to_string(),
        "cs_winsor" => "cs_winsor(1d:close, -1)".to_string(),
        "cs_cap_neu" => "cs_cap_neu(1d:close, 1d:total_mv, 1)".to_string(),
        "cs_quantile" => "cs_quantile(1d:close, -0.1)".to_string(),
        "vec_std" | "vec_mean" | "vec_sum" | "vec_min" | "vec_max" | "vec_count" => {
            format!("{operator}(1d:close)")
        }
        "vec_index" => "vec_index(1d:close, 3)".to_string(),
        _ => return None,
    };
    Some(source)
}

fn assert_exact_oracle_error(operator: &str, case: &serde_json::Value, actual: FactorError) {
    let expected = &case["expected_outcome"];
    if let Some(detail) = oracle_error_mismatch(&actual, expected) {
        panic!("{operator} error mismatch in {}: {detail}", case["case_id"]);
    }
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
fn expr_operator_oracle_construction_and_hygiene_closure() {
    use crate::eval::{ExprInput, PreparedEvalRequest, operator_output_hygiene};
    use crate::parser::parse_checked_expression;
    use crate::registry::FactorId;

    const ORACLE: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/golden/math_dossier/expr_operator_kernel_oracle_v4.json"
    ));
    let oracle: serde_json::Value = serde_json::from_str(ORACLE).expect("kernel oracle JSON");
    let registry = platform();
    let carriers = alfars_data::legacy::research::oracle_export::expr_oracle_test_carriers()
        .expect("approved authentic Tushare carrier");
    let mut checked = 0;
    for row in oracle["operators"].as_array().expect("kernel rows") {
        let operator = row["operator"].as_str().expect("operator id");
        if row["status"] != "executable" {
            continue;
        }
        for case in row["cases"].as_array().expect("kernel cases") {
            if case["expected_outcome"]["kind"] != "error" {
                continue;
            }
            checked += 1;
            let expected_variant = case["expected_outcome"]["variant"]
                .as_str()
                .expect("expected error variant");
            let actual = if expected_variant == "Numerical" {
                let values = kernel_oracle_output(operator, case);
                operator_output_hygiene(values)
                    .expect_err("oracle numerical case must fail operator-exit hygiene")
            } else if operator == "vec_index" && case["category"] == "parameter-boundary" {
                let expression = parse_checked_expression("vec_index(vec(ohlc4), 4)", &registry)
                    .expect("index syntax and type are construction-valid before input dimensions");
                PreparedEvalRequest::new(
                    FactorId::new(98_004),
                    expression,
                    carriers
                        .vectors
                        .iter()
                        .cloned()
                        .map(ExprInput::Vector)
                        .collect(),
                    "CN".to_string(),
                    None,
                    None,
                    &registry,
                )
                .expect_err("vector index must reject against prepared input dimension")
            } else {
                let source = construction_error_source(operator)
                    .unwrap_or_else(|| panic!("no construction oracle source for {operator}"));
                parse_checked_expression(&source, &registry)
                    .expect_err("construction oracle case must reject before preparation")
            };
            assert_exact_oracle_error(operator, case, actual);
        }
    }
    assert_eq!(checked, 57, "all approved construction/hygiene errors");
}

fn public_oracle_expression(case: &serde_json::Value) -> String {
    let public_path = case["public_path_case"]
        .as_str()
        .expect("public oracle case needs public_path_case");
    let source = public_path
        .split_once("parse/check/prepare ")
        .or_else(|| public_path.split_once("parse/check succeeds for "))
        .map(|(_, source)| source)
        .unwrap_or_else(|| panic!("public oracle path has no construction marker: {public_path}"));
    let end = [
        " with authentic",
        "; optional-n",
        " selects authentic",
        "; PreparedEvalRequest",
    ]
    .into_iter()
    .filter_map(|suffix| source.find(suffix))
    .min()
    .unwrap_or(source.len());
    source[..end].to_string()
}

fn assert_public_oracle_value(
    operator: &str,
    case: &serde_json::Value,
    actual: &crate::eval::FactorValue,
) {
    let expected = &case["expected_outcome"];
    let expected_bits = expected["f64_bits"]
        .as_array()
        .expect("value oracle needs f64_bits");
    let expected_missing = expected["missing_reasons"]
        .as_array()
        .expect("value oracle needs missing reasons");
    assert_eq!(
        actual.values().len(),
        expected_bits.len(),
        "{operator} values"
    );
    assert_eq!(
        actual.missing().len(),
        expected_missing.len(),
        "{operator} missing plane"
    );
    let tau = case["tau"].as_f64().unwrap_or(0.0);
    for (offset, ((actual_value, expected_cell), expected_reason)) in actual
        .values()
        .iter()
        .zip(expected_bits)
        .zip(expected_missing)
        .enumerate()
    {
        let bits = u64::from_str_radix(
            expected_cell
                .as_str()
                .expect("oracle f64 bits must be hexadecimal"),
            16,
        )
        .expect("valid oracle f64 bits");
        let expected_value = f64::from_bits(bits);
        let mode = oracle_value_comparison_mode(case, offset, expected_bits.len());
        if let Some(detail) = oracle_value_mismatch(*actual_value, expected_value, mode, tau) {
            panic!("{operator} value mismatch at offset {offset} ({mode}): {detail}");
        }
        match expected_reason.as_str() {
            None if expected_reason.is_null() => assert!(
                actual.missing()[offset].is_none(),
                "{operator} unexpected missing reason at offset {offset}: {:?}",
                actual.missing()[offset]
            ),
            Some(reason) => assert_eq!(
                actual.missing()[offset]
                    .as_ref()
                    .map(|actual| format!("{actual:?}"))
                    .as_deref(),
                Some(reason),
                "{operator} missing reason at offset {offset}"
            ),
            _ => panic!("{operator} malformed missing oracle at offset {offset}"),
        }
    }

    let expected_dates = case["axes"]["row_axis"]["values"]
        .as_array()
        .expect("oracle row axis");
    let actual_dates = actual
        .dates()
        .iter()
        .map(|date| date.date().as_naive().format("%Y-%m-%d").to_string())
        .collect::<Vec<_>>();
    assert_eq!(
        actual_dates,
        expected_dates
            .iter()
            .map(|date| date.as_str().expect("date string").to_string())
            .collect::<Vec<_>>(),
        "{operator} date axis"
    );
    let expected_instruments = case["axes"]["instrument_axis"]["values"]
        .as_array()
        .expect("oracle instrument axis");
    assert_eq!(
        actual
            .instruments()
            .iter()
            .map(|instrument| instrument.as_u64().to_string())
            .collect::<Vec<_>>(),
        expected_instruments
            .iter()
            .map(|instrument| instrument["instrument_id_u64"]
                .as_str()
                .expect("instrument id")
                .to_string())
            .collect::<Vec<_>>(),
        "{operator} instrument axis"
    );
    assert_eq!(
        actual.marks.len(),
        case["quality_marks"]
            .as_array()
            .expect("quality mark array")
            .len(),
        "{operator} quality marks"
    );
}

#[test]
fn expr_operator_oracle_public_closure() {
    use crate::eval::{EvalEngine, ExprInput, Participation, PreparedEvalRequest};
    use crate::parser::parse_checked_expression;
    use crate::registry::FactorId;

    const ORACLE: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/golden/math_dossier/expr_operator_public_oracle_v4.json"
    ));
    let oracle: serde_json::Value = serde_json::from_str(ORACLE).expect("public oracle JSON");
    let cases = oracle["operators"].as_array().expect("operator rows");
    assert_eq!(cases.len(), 68, "approved CR-100 public roster");

    let carriers = alfars_data::legacy::research::oracle_export::expr_oracle_test_carriers()
        .expect("approved authentic Tushare carriers");
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    for (case_index, case) in cases.iter().enumerate() {
        let operator = case["operator"].as_str().expect("operator id");
        let source = public_oracle_expression(case);
        let expression = parse_checked_expression(&source, &registry)
            .unwrap_or_else(|error| panic!("{operator} checked parse failed: {error:?}"));
        let repeated = parse_checked_expression(&source, &registry)
            .unwrap_or_else(|error| panic!("{operator} repeated parse failed: {error:?}"));
        assert_eq!(
            expression.canonical(),
            repeated.canonical(),
            "{operator} canonical"
        );
        assert_eq!(expression.key(), repeated.key(), "{operator} FactorKey");
        let actual_closure = expression
            .operator_construction_closure()
            .iter()
            .map(|entry| entry.operator().0.as_str())
            .collect::<Vec<_>>();
        let expected_closure = case["operator_closure"]
            .as_array()
            .map(|closure| {
                closure
                    .iter()
                    .map(|entry| entry.as_str().expect("closure id"))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_else(|| vec![operator]);
        assert_eq!(actual_closure, expected_closure, "{operator} closure");

        if case["status"] == "typed-rejection" {
            let error = PreparedEvalRequest::new(
                FactorId::new(10_000 + case_index as u64),
                expression,
                Vec::new(),
                "CN".to_string(),
                None,
                None,
                &registry,
            )
            .unwrap_err();
            let expected = &case["expected_outcome"];
            match error {
                FactorError::ContractViolation { detail } => {
                    assert_eq!(
                        expected["variant"], "ContractViolation",
                        "{operator} variant"
                    );
                    assert_eq!(
                        detail,
                        expected["detail"].as_str().expect("exact error detail"),
                        "{operator} detail"
                    );
                }
                other => panic!("{operator} wrong capability error: {other:?}"),
            }
            continue;
        }

        let carrier_id = case["carrier_id"].as_str().expect("carrier id");
        let (panel, mut inputs, participation) = match carrier_id {
            "daily-ohlc-v1" => (carriers.daily_ohlc.clone(), Vec::new(), None),
            "daily-cs-v1" => (
                carriers.daily_cs.clone(),
                Vec::new(),
                Some(Participation {
                    members: carriers.cs_members.clone(),
                    min_count: 2,
                    fingerprint: carriers.cs_participation_fingerprint.clone(),
                }),
            ),
            "daily-ohlc-vector-v1" => (
                carriers.daily_ohlc.clone(),
                carriers
                    .vectors
                    .iter()
                    .cloned()
                    .map(ExprInput::Vector)
                    .collect::<Vec<_>>(),
                None,
            ),
            other => panic!("{operator} unknown carrier {other}"),
        };
        inputs.insert(0, ExprInput::panel(panel));
        let request = PreparedEvalRequest::new(
            FactorId::new(10_000 + case_index as u64),
            expression,
            inputs,
            "CN".to_string(),
            None,
            participation,
            &registry,
        )
        .unwrap_or_else(|error| panic!("{operator} preparation failed: {error:?}"));
        let batch = engine
            .evaluate_batch(&request)
            .unwrap_or_else(|error| panic!("{operator} batch evaluation failed: {error:?}"));
        assert_public_oracle_value(operator, case, &batch);
        let mut stream = engine
            .evaluate_stream(&request)
            .unwrap_or_else(|error| panic!("{operator} stream evaluation failed: {error:?}"));
        let streamed = stream
            .advance()
            .expect("one complete stream value")
            .unwrap_or_else(|error| panic!("{operator} stream advance failed: {error:?}"));
        assert_eq!(
            batch
                .values()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            streamed
                .values()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            "{operator} batch/stream values"
        );
        assert_eq!(
            batch.missing(),
            streamed.missing(),
            "{operator} batch/stream missing"
        );
        assert_eq!(
            batch.dates(),
            streamed.dates(),
            "{operator} batch/stream dates"
        );
        assert_eq!(
            batch.instruments(),
            streamed.instruments(),
            "{operator} batch/stream instruments"
        );
        assert_eq!(stream.advance(), None, "{operator} stream terminates");
    }
}
