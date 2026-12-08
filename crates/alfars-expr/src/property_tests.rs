//! Deterministic CR-100 construction properties.
//!
//! These are internal regression anchors. Numerical correctness remains owned
//! by the independently frozen operator oracle and authentic Data carriers.

use std::panic::{AssertUnwindSafe, catch_unwind};

use proptest::prelude::*;
use proptest::test_runner::{Config, FileFailurePersistence, RngSeed, TestRunner};

use super::Literal;
use super::eval::{EvalEngine, ExprInput, PreparedEvalRequest};
use super::operator::{OperatorId, OperatorRegistry};
use super::parser::parse_checked_expression;
use super::registry::FactorId;

const PROPERTY_CASES: u32 = 1_024;

fn runner(test_name: &'static str, seed: u64) -> TestRunner {
    TestRunner::new(Config {
        cases: PROPERTY_CASES,
        failure_persistence: Some(Box::new(FileFailurePersistence::SourceParallel(
            "proptest-regressions",
        ))),
        source_file: Some(file!()),
        test_name: Some(test_name),
        rng_seed: RngSeed::Fixed(seed),
        ..Config::default()
    })
}

fn parse_canonical(source: &str, registry: &OperatorRegistry) -> (String, super::FactorKey) {
    let checked = parse_checked_expression(source, registry)
        .unwrap_or_else(|error| panic!("checked parse failed for {source:?}: {error:?}"));
    (checked.canonical().to_string(), checked.key().clone())
}

#[test]
fn expr_construction_proptest_precedence_associativity_1024() {
    let registry = OperatorRegistry::platform();
    let operators = [
        ("|", 1_u8, false),
        ("&", 2, false),
        (">", 3, false),
        (">=", 3, false),
        ("<", 3, false),
        ("<=", 3, false),
        ("==", 3, false),
        ("!=", 3, false),
        ("+", 4_u8, false),
        ("-", 4, false),
        ("*", 5, false),
        ("/", 5, false),
        ("^", 7, true),
    ];
    let assert_pair =
        |left_index: usize, right_index: usize, base: i16| -> Result<(), TestCaseError> {
            let (left_op, left_precedence, left_right_associative) = operators[left_index];
            let (right_op, right_precedence, _) = operators[right_index];
            let a = i64::from(base);
            let b = a + 1;
            let c = a + 2;
            let surface = format!("{a} {left_op} {b} {right_op} {c}");
            let explicit = if left_precedence < right_precedence
                || (left_precedence == right_precedence && left_right_associative)
            {
                format!("{a} {left_op} ({b} {right_op} {c})")
            } else {
                format!("({a} {left_op} {b}) {right_op} {c}")
            };
            let actual = parse_canonical(&surface, &registry);
            let expected = parse_canonical(&explicit, &registry);
            prop_assert_eq!(actual, expected);
            Ok(())
        };

    // Exhaust the complete binary precedence/associativity table once.  The
    // 1,024-case property run below then varies operands over the same table.
    for left_index in 0..operators.len() {
        for right_index in 0..operators.len() {
            assert_pair(left_index, right_index, 7)
                .expect("every registered infix precedence pair is coherent");
        }
    }
    let strategy = (
        0_usize..operators.len(),
        0_usize..operators.len(),
        1_i16..33,
    );
    runner(
        "expr_construction_proptest_precedence_associativity_1024",
        0xC1_00_0001,
    )
    .run(&strategy, |(left_index, right_index, base)| {
        assert_pair(left_index, right_index, base)
    })
    .expect("1,024 deterministic precedence/associativity cases");
}

#[test]
fn expr_construction_proptest_alias_call_infix_parentheses_1024() {
    let registry = OperatorRegistry::platform();
    let cases = [
        (
            "1d:close + 1d:open",
            "add(1d:close, 1d:open)",
            "((1d:close) + (1d:open))",
        ),
        (
            "1d:close - 1d:open",
            "sub(1d:close, 1d:open)",
            "((1d:close) - (1d:open))",
        ),
        (
            "1d:close * 1d:open",
            "mul(1d:close, 1d:open)",
            "((1d:close) * (1d:open))",
        ),
        (
            "1d:close / 1d:open",
            "div(1d:close, 1d:open)",
            "((1d:close) / (1d:open))",
        ),
        ("1d:close ^ 2", "pow(1d:close, 2)", "((1d:close) ^ (2))"),
        (
            "1d:close > 1d:open",
            "gt(1d:close, 1d:open)",
            "((1d:close) gt (1d:open))",
        ),
        (
            "1d:close >= 1d:open",
            "ge(1d:close, 1d:open)",
            "((1d:close) ge (1d:open))",
        ),
        (
            "1d:close < 1d:open",
            "lt(1d:close, 1d:open)",
            "((1d:close) lt (1d:open))",
        ),
        (
            "1d:close <= 1d:open",
            "le(1d:close, 1d:open)",
            "((1d:close) le (1d:open))",
        ),
        (
            "1d:close == 1d:open",
            "eq(1d:close, 1d:open)",
            "((1d:close) eq (1d:open))",
        ),
        (
            "1d:close != 1d:open",
            "ne(1d:close, 1d:open)",
            "((1d:close) ne (1d:open))",
        ),
        (
            "1d:close & 1d:open",
            "and(1d:close, 1d:open)",
            "((1d:close) and (1d:open))",
        ),
        (
            "1d:close | 1d:open",
            "or(1d:close, 1d:open)",
            "((1d:close) or (1d:open))",
        ),
        (
            "~(1d:close > 0)",
            "not(gt(1d:close, 0))",
            "(~(((1d:close) > (0))))",
        ),
        (
            "delay(1d:close, 2)",
            "ts_delay(1d:close, 2)",
            "(delay((1d:close), (2)))",
        ),
        (
            "highday(1d:close, 3)",
            "ts_argmax(1d:close, 3)",
            "(highday((1d:close), (3)))",
        ),
        (
            "lowday(1d:close, 3)",
            "ts_argmin(1d:close, 3)",
            "(lowday((1d:close), (3)))",
        ),
        (
            "ts_corr(1d:close, 1d:open, 3)",
            "ts_correlation(1d:close, 1d:open, 3)",
            "(ts_corr((1d:close), (1d:open), (3)))",
        ),
        (
            "ts_covariance(1d:close, 1d:open, 3)",
            "ts_cov(1d:close, 1d:open, 3)",
            "(ts_covariance((1d:close), (1d:open), (3)))",
        ),
        (
            "ts_sma(1d:close, 3, 1)",
            "sma(1d:close, 3, 1)",
            "(ts_sma((1d:close), (3), (1)))",
        ),
        ("rank(1d:close)", "cs_rank(1d:close)", "(rank((1d:close)))"),
        (
            "zscore(1d:close)",
            "cs_zscore(1d:close)",
            "(zscore((1d:close)))",
        ),
        (
            "winsor(1d:close, 2)",
            "cs_winsor(1d:close, 2)",
            "(winsor((1d:close), (2)))",
        ),
        (
            "cap_neu(1d:close, 1d:total_mv)",
            "cs_cap_neu(1d:close, 1d:total_mv)",
            "(cap_neu((1d:close), (1d:total_mv)))",
        ),
    ];
    for (alias, canonical, parenthesized) in cases {
        let alias = parse_canonical(alias, &registry);
        let canonical = parse_canonical(canonical, &registry);
        let parenthesized = parse_canonical(parenthesized, &registry);
        assert_eq!(alias, canonical, "alias/canonical closure");
        assert_eq!(alias, parenthesized, "alias/parentheses closure");
    }
    let strategy = 0_usize..cases.len();
    runner(
        "expr_construction_proptest_alias_call_infix_parentheses_1024",
        0xC1_00_0002,
    )
    .run(&strategy, |selector| {
        let (alias, canonical, parenthesized) = cases[selector];
        let alias = parse_canonical(alias, &registry);
        let canonical = parse_canonical(canonical, &registry);
        let parenthesized = parse_canonical(parenthesized, &registry);
        prop_assert_eq!(&alias, &canonical);
        prop_assert_eq!(&alias, &parenthesized);
        Ok(())
    })
    .expect("1,024 deterministic alias/call/infix/parenthesis cases");
}

#[test]
fn expr_construction_proptest_ast_builder_evaluation_equivalence_1024() {
    let carriers = alfars_data::legacy::research::oracle_export::expr_oracle_test_carriers()
        .expect("approved authentic Tushare carrier");
    let registry = OperatorRegistry::platform();
    let engine = EvalEngine::new(&registry);
    let strategy = (0_usize..5, 1_i64..9);
    runner(
        "expr_construction_proptest_ast_builder_evaluation_equivalence_1024",
        0xC1_00_0003,
    )
    .run(&strategy, |(selector, literal)| {
        let (operator, surface) = match selector {
            0 => ("add", "+"),
            1 => ("sub", "-"),
            2 => ("mul", "*"),
            3 => ("div", "/"),
            _ => ("pow", "^"),
        };
        let parsed = parse_checked_expression(&format!("1d:close {surface} {literal}"), &registry)
            .expect("valid checked source");

        let mut builder = registry.builder();
        let column = builder
            .column("1d:close".to_string())
            .expect("column draft");
        let parameter = builder
            .literal(Literal::Integer(literal))
            .expect("literal draft");
        let root = builder
            .binary(OperatorId::from_name(operator), column, parameter)
            .expect("binary draft");
        let built = builder.finish(root).expect("checked builder result");

        prop_assert_eq!(parsed.canonical(), built.canonical());
        prop_assert_eq!(parsed.key(), built.key());
        prop_assert_eq!(
            parsed.operator_construction_closure(),
            built.operator_construction_closure()
        );

        let parsed_request = PreparedEvalRequest::new(
            FactorId::new(91_001),
            parsed,
            vec![ExprInput::panel(carriers.daily_ohlc.clone())],
            "CN".to_string(),
            None,
            None,
            &registry,
        )
        .expect("parsed request prepares");
        let built_request = PreparedEvalRequest::new(
            FactorId::new(91_002),
            built,
            vec![ExprInput::panel(carriers.daily_ohlc.clone())],
            "CN".to_string(),
            None,
            None,
            &registry,
        )
        .expect("builder request prepares");
        let parsed_value = engine
            .evaluate_batch(&parsed_request)
            .expect("parsed expression evaluates");
        let built_value = engine
            .evaluate_batch(&built_request)
            .expect("builder expression evaluates");
        prop_assert_eq!(
            parsed_value
                .values()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            built_value
                .values()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        prop_assert_eq!(parsed_value.dates(), built_value.dates());
        prop_assert_eq!(parsed_value.instruments(), built_value.instruments());
        prop_assert_eq!(parsed_value.missing(), built_value.missing());
        prop_assert_eq!(parsed_value.marks, built_value.marks);
        Ok(())
    })
    .expect("1,024 deterministic AST/builder/evaluation cases");
}

#[test]
fn expr_construction_proptest_bounded_tokens_never_panic_1024() {
    let registry = OperatorRegistry::platform();
    let alphabet =
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_:+-*/^<>=!&|~(),.; \n"
            .chars()
            .collect::<Vec<_>>();
    let strategy = proptest::collection::vec(proptest::sample::select(alphabet), 0..129)
        .prop_map(|tokens| tokens.into_iter().collect::<String>());
    runner(
        "expr_construction_proptest_bounded_tokens_never_panic_1024",
        0xC1_00_0004,
    )
    .run(&strategy, |source| {
        let result = catch_unwind(AssertUnwindSafe(|| {
            parse_checked_expression(&source, &registry)
        }));
        prop_assert!(
            result.is_ok(),
            "parser panicked for bounded source {source:?}"
        );
        // The inner result is statically a Result<CheckedExpr, FactorError>:
        // any rejection is therefore typed and no raw parser state escapes.
        let _typed_result = result.expect("panic checked above");
        Ok(())
    })
    .expect("1,024 deterministic bounded-token cases");
}
