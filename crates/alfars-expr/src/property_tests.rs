//! Deterministic construction properties.
//!
//! These are offline internal regression anchors over explicit synthetic
//! fixtures. Independent cross-language numerical verification is owned by
//! `py-alfars/tests/test_expr_semantics.py` and `test_human_oracles.py`.

use std::collections::BTreeSet;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use alfars_contracts::domain_ids::expr::FactorId;
use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::InstrumentId;
use alfars_core::time::TradingDate;
use alfars_data::{FieldName, Panel, PanelCore, PanelPriceBasis};
use proptest::prelude::*;
use proptest::test_runner::{Config, FileFailurePersistence, RngSeed, TestRunner};

use super::ast::MAX_PROGRAM_DEPTH;
use super::error::FactorError;
use super::eval::{EvalEngine, ExprInput, FactorValue, PreparedEvalRequest};
use super::operator::OperatorRegistry;
use super::parser::{
    LabelFwdOpKind, parse_checked_expression, parse_checked_label_expression,
    parse_checked_program, reject_label_only_ops,
};
use super::{Expr, Literal};

const PROPERTY_CASES: u32 = 1_024;

fn runner(test_name: &'static str, seed: u64) -> TestRunner {
    runner_with_cases(test_name, seed, PROPERTY_CASES)
}

fn runner_with_cases(test_name: &'static str, seed: u64, cases: u32) -> TestRunner {
    TestRunner::new(Config {
        cases,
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
            if left_precedence == 3 && right_precedence == 3 {
                // Chained comparisons (e.g. `7 > 8 > 9`, `7 == 8 != 9`) are rejected fail-closed;
                // explicit parentheses on either grouping must still parse cleanly.
                prop_assert!(
                    matches!(
                        parse_checked_expression(&surface, &registry),
                        Err(super::FactorError::Parse { .. })
                    ),
                    "chained comparison {surface:?} must be rejected without explicit parentheses"
                );
                let left_grouped = format!("({a} {left_op} {b}) {right_op} {c}");
                let right_grouped = format!("{a} {left_op} ({b} {right_op} {c})");
                let l_canon = parse_canonical(&left_grouped, &registry);
                let r_canon = parse_canonical(&right_grouped, &registry);
                prop_assert_ne!(l_canon, r_canon);
                return Ok(());
            }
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
    // Unparenthesized prefix logical negation (`not` / `~`) inside any comparison
    // is rejected fail-closed, while explicit call or parenthesized forms succeed.
    for cmp in [
        ">", ">=", "<", "<=", "==", "!=", "gt", "ge", "lt", "le", "eq", "ne",
    ] {
        for bad in [
            format!("not 1d:close {cmp} 1d:open"),
            format!("~1d:close {cmp} 1d:open"),
            format!("1d:close {cmp} not 1d:open"),
            format!("1d:close {cmp} ~1d:open"),
            format!("~~1d:close {cmp} 1d:open"),
        ] {
            assert!(
                matches!(
                    parse_checked_expression(&bad, &registry),
                    Err(super::FactorError::Parse { .. })
                ),
                "ambiguous negation-in-comparison {bad:?} must be rejected"
            );
        }
        for good in [
            format!("not(1d:close {cmp} 1d:open)"),
            format!("~(1d:close {cmp} 1d:open)"),
            format!("(not 1d:close) {cmp} 1d:open"),
            format!("(~1d:close) {cmp} 1d:open"),
            format!("not(1d:close) {cmp} 1d:open"),
            format!("1d:close {cmp} (not 1d:open)"),
            format!("1d:close {cmp} not(1d:open)"),
            format!("1d:close {cmp} 1d:open & ~1d:volume"),
        ] {
            assert!(
                parse_checked_expression(&good, &registry).is_ok(),
                "explicitly parenthesized/call form {good:?} must parse cleanly"
            );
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

/// Explicit synthetic 2-instrument × 4-session daily OHLC panel for offline
/// AST/builder evaluation-equivalence property checks.
fn synthetic_daily_ohlc_panel() -> alfars_data::Panel {
    use alfars_core::ids::InstrumentId;
    use alfars_core::time::TradingDate;
    use alfars_data::{FieldName, Panel, PanelCore, PanelPriceBasis};

    let dates = (19_886..19_890)
        .map(TradingDate::from_days)
        .collect::<Vec<_>>();
    let instruments = vec![InstrumentId::new(1), InstrumentId::new(2)];
    let close = vec![10.25, 20.50, 10.40, 20.25, 10.15, 20.80, 10.60, 21.10];
    let missing = vec![None; close.len()];
    let core = PanelCore::try_new(1, dates, instruments, close, missing)
        .expect("valid synthetic PanelCore");
    Panel::try_new_ephemeral(
        core,
        vec![FieldName::new("close")],
        "CN",
        PanelPriceBasis::Raw,
    )
    .expect("valid synthetic ephemeral Panel")
}

#[test]
fn expr_construction_proptest_ast_builder_evaluation_equivalence_1024() {
    let synthetic_daily_ohlc = synthetic_daily_ohlc_panel();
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

        let built = registry
            .check_expr(Expr::Binary {
                left: Arc::new(Expr::Column("1d:close".to_string())),
                op: operator.to_string(),
                right: Arc::new(Expr::Literal(Literal::Integer(literal))),
            })
            .expect("checked expr result");

        prop_assert_eq!(parsed.canonical(), built.canonical());
        prop_assert_eq!(parsed.key(), built.key());
        prop_assert_eq!(
            parsed.operator_construction_closure(),
            built.operator_construction_closure()
        );

        let parsed_request = PreparedEvalRequest::new(
            FactorId::new(91_001),
            parsed,
            vec![ExprInput::panel(synthetic_daily_ohlc.clone())],
            "CN".to_string(),
            None,
            None,
            &registry,
        )
        .expect("parsed request prepares");
        let built_request = PreparedEvalRequest::new(
            FactorId::new(91_002),
            built,
            vec![ExprInput::panel(synthetic_daily_ohlc.clone())],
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

// ---------------------------------------------------------------------------
// Recursive typed AST generator & synthetic OHLCV fixtures for oracle suites
// ---------------------------------------------------------------------------

const OHLCV_FIELDS: [&str; 5] = ["1d:close", "1d:high", "1d:low", "1d:open", "1d:volume"];
const OHLCV_BASENAMES: [&str; 5] = ["close", "high", "low", "open", "volume"];

#[derive(Debug, Clone, Copy)]
enum GenBinOp {
    Add,
    Sub,
    Mul,
    Div,
    Gt,
    Ge,
    Lt,
    Le,
    Eq,
    Ne,
    And,
    Or,
}

impl GenBinOp {
    const ALL: [Self; 12] = [
        Self::Add,
        Self::Sub,
        Self::Mul,
        Self::Div,
        Self::Gt,
        Self::Ge,
        Self::Lt,
        Self::Le,
        Self::Eq,
        Self::Ne,
        Self::And,
        Self::Or,
    ];

    const fn infix(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::Div => "/",
            Self::Gt => ">",
            Self::Ge => ">=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Eq => "==",
            Self::Ne => "!=",
            Self::And => "&",
            Self::Or => "|",
        }
    }

    const fn call_name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Div => "div",
            Self::Gt => "gt",
            Self::Ge => "ge",
            Self::Lt => "lt",
            Self::Le => "le",
            Self::Eq => "eq",
            Self::Ne => "ne",
            Self::And => "and",
            Self::Or => "or",
        }
    }

    const fn word_infix(self) -> Option<&'static str> {
        match self {
            Self::Gt => Some("gt"),
            Self::Ge => Some("ge"),
            Self::Lt => Some("lt"),
            Self::Le => Some("le"),
            Self::Eq => Some("eq"),
            Self::Ne => Some("ne"),
            Self::And => Some("and"),
            Self::Or => Some("or"),
            Self::Add | Self::Sub | Self::Mul | Self::Div => None,
        }
    }

    const fn is_commutative(self) -> bool {
        matches!(self, Self::Add | Self::Mul)
    }
}

#[derive(Debug, Clone, Copy)]
enum GenTsUnaryOp {
    Mean,
    Std,
    Sum,
    Delay,
    Delta,
    Max,
    Min,
    Rank,
}

impl GenTsUnaryOp {
    const ALL: [Self; 8] = [
        Self::Mean,
        Self::Std,
        Self::Sum,
        Self::Delay,
        Self::Delta,
        Self::Max,
        Self::Min,
        Self::Rank,
    ];

    const fn canonical_name(self) -> &'static str {
        match self {
            Self::Mean => "ts_mean",
            Self::Std => "ts_std",
            Self::Sum => "ts_sum",
            Self::Delay => "ts_delay",
            Self::Delta => "ts_delta",
            Self::Max => "ts_max",
            Self::Min => "ts_min",
            Self::Rank => "ts_rank",
        }
    }

    const fn alias_name(self) -> &'static str {
        match self {
            Self::Delay => "delay",
            other => other.canonical_name(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum GenCsUnaryOp {
    Rank,
    Zscore,
    Demean,
    WinsorDefault,
}

impl GenCsUnaryOp {
    const ALL: [Self; 4] = [Self::Rank, Self::Zscore, Self::Demean, Self::WinsorDefault];

    const fn canonical_name(self) -> &'static str {
        match self {
            Self::Rank => "cs_rank",
            Self::Zscore => "cs_zscore",
            Self::Demean => "cs_demean",
            Self::WinsorDefault => "cs_winsor",
        }
    }

    const fn alias_name(self) -> &'static str {
        match self {
            Self::Rank => "rank",
            Self::Zscore => "zscore",
            Self::WinsorDefault => "winsor",
            Self::Demean => "cs_demean",
        }
    }
}

#[derive(Debug, Clone)]
enum GenExpr {
    Field(usize),
    IntLit(i64),
    FloatLit(f64),
    UnaryNeg(Box<GenExpr>),
    UnaryNot(Box<GenExpr>),
    Binary {
        op: GenBinOp,
        left: Box<GenExpr>,
        right: Box<GenExpr>,
    },
    Pow {
        base: Box<GenExpr>,
        exp: u8,
    },
    Conditional {
        cond: Box<GenExpr>,
        then_expr: Box<GenExpr>,
        else_expr: Box<GenExpr>,
    },
    TsUnary {
        op: GenTsUnaryOp,
        arg: Box<GenExpr>,
        window: usize,
    },
    TsCorr {
        left: Box<GenExpr>,
        right: Box<GenExpr>,
        window: usize,
    },
    CsUnary {
        op: GenCsUnaryOp,
        arg: Box<GenExpr>,
    },
    CsWinsor {
        arg: Box<GenExpr>,
        n_sigma: u8,
    },
}

struct StyleRng(u64);

impl StyleRng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn choose(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }

    fn coin(&mut self) -> bool {
        (self.next_u64() & 1) == 1
    }

    fn ws_inline(&mut self) -> &'static str {
        match self.choose(4) {
            0 => " ",
            1 => "  ",
            2 => "\t",
            _ => " \t ",
        }
    }

    fn ws_inside_parens(&mut self) -> &'static str {
        match self.choose(5) {
            0 => "",
            1 => " ",
            2 => "\n  ",
            3 => " \n\t ",
            _ => "\t",
        }
    }
}

impl GenExpr {
    fn to_source(&self) -> String {
        match self {
            Self::Field(idx) => OHLCV_FIELDS[*idx].to_string(),
            Self::IntLit(v) => v.to_string(),
            Self::FloatLit(v) => format_clean_float(*v),
            Self::UnaryNeg(inner) => format!("(-({}))", inner.to_source()),
            Self::UnaryNot(inner) => format!("(~({}))", inner.to_source()),
            Self::Binary { op, left, right } => {
                format!(
                    "(({}) {} ({}))",
                    left.to_source(),
                    op.infix(),
                    right.to_source()
                )
            }
            Self::Pow { base, exp } => format!("(({}) ^ {exp})", base.to_source()),
            Self::Conditional {
                cond,
                then_expr,
                else_expr,
            } => format!(
                "if({}, {}, {})",
                cond.to_source(),
                then_expr.to_source(),
                else_expr.to_source()
            ),
            Self::TsUnary { op, arg, window } => {
                format!("{}({}, {window})", op.canonical_name(), arg.to_source())
            }
            Self::TsCorr {
                left,
                right,
                window,
            } => format!(
                "ts_corr({}, {}, {window})",
                left.to_source(),
                right.to_source()
            ),
            Self::CsUnary { op, arg } => format!("{}({})", op.canonical_name(), arg.to_source()),
            Self::CsWinsor { arg, n_sigma } => {
                format!("cs_winsor({}, {n_sigma})", arg.to_source())
            }
        }
    }

    /// Render a semantically equivalent surface form by randomly injecting
    /// whitespace/newlines, redundant grouping parentheses, field prefix
    /// omission (`1d:close` <-> `close`), commutative swaps (`+`, `*`), and
    /// operator aliases / infix <-> call forms.
    fn to_metamorphic_source(&self, rng: &mut StyleRng) -> String {
        let core = match self {
            Self::Field(idx) => {
                if rng.coin() {
                    OHLCV_FIELDS[*idx].to_string()
                } else {
                    OHLCV_BASENAMES[*idx].to_string()
                }
            }
            Self::IntLit(v) => {
                if *v < 0 && rng.coin() {
                    format!("neg({})", v.unsigned_abs())
                } else {
                    v.to_string()
                }
            }
            Self::FloatLit(v) => {
                if *v < 0.0 && rng.coin() {
                    format!("neg({})", format_clean_float(-*v))
                } else {
                    format_clean_float(*v)
                }
            }
            Self::UnaryNeg(inner) => {
                let rendered = inner.to_metamorphic_source(rng);
                let pad = rng.ws_inside_parens();
                if rng.coin() {
                    format!("neg({pad}{rendered}{pad})")
                } else {
                    format!("(-({pad}{rendered}{pad}))")
                }
            }
            Self::UnaryNot(inner) => {
                let rendered = inner.to_metamorphic_source(rng);
                let pad = rng.ws_inside_parens();
                match rng.choose(3) {
                    0 => format!("(~({pad}{rendered}{pad}))"),
                    1 => format!("not({pad}{rendered}{pad})"),
                    _ => format!("(not ({pad}{rendered}{pad}))"),
                }
            }
            Self::Binary { op, left, right } => {
                let (l_expr, r_expr) = if op.is_commutative() && rng.coin() {
                    (right.as_ref(), left.as_ref())
                } else {
                    (left.as_ref(), right.as_ref())
                };
                let l = l_expr.to_metamorphic_source(rng);
                let r = r_expr.to_metamorphic_source(rng);
                let pad = rng.ws_inside_parens();
                let sep = rng.ws_inline();
                let mode = if op.word_infix().is_some() {
                    rng.choose(3)
                } else {
                    rng.choose(2)
                };
                match mode {
                    0 => format!("({pad}({l}){sep}{}{sep}({r}){pad})", op.infix()),
                    1 => format!("{}({pad}{l},{pad}{r}{pad})", op.call_name()),
                    _ => format!(
                        "({pad}({l}){sep}{}{sep}({r}){pad})",
                        op.word_infix().unwrap_or(op.infix())
                    ),
                }
            }
            Self::Pow { base, exp } => {
                let b = base.to_metamorphic_source(rng);
                let pad = rng.ws_inside_parens();
                let sep = rng.ws_inline();
                if rng.coin() {
                    format!("pow({pad}{b},{pad}{exp}{pad})")
                } else {
                    format!("({pad}({b}){sep}^{sep}({exp}){pad})")
                }
            }
            Self::Conditional {
                cond,
                then_expr,
                else_expr,
            } => {
                let c = cond.to_metamorphic_source(rng);
                let t = then_expr.to_metamorphic_source(rng);
                let e = else_expr.to_metamorphic_source(rng);
                let pad = rng.ws_inside_parens();
                format!("if({pad}{c},{pad}{t},{pad}{e}{pad})")
            }
            Self::TsUnary { op, arg, window } => {
                let a = arg.to_metamorphic_source(rng);
                let pad = rng.ws_inside_parens();
                let name = if rng.coin() {
                    op.canonical_name()
                } else {
                    op.alias_name()
                };
                format!("{name}({pad}{a},{pad}{window}{pad})")
            }
            Self::TsCorr {
                left,
                right,
                window,
            } => {
                let l = left.to_metamorphic_source(rng);
                let r = right.to_metamorphic_source(rng);
                let pad = rng.ws_inside_parens();
                let name = if rng.coin() {
                    "ts_corr"
                } else {
                    "ts_correlation"
                };
                format!("{name}({pad}{l},{pad}{r},{pad}{window}{pad})")
            }
            Self::CsUnary { op, arg } => {
                let a = arg.to_metamorphic_source(rng);
                let pad = rng.ws_inside_parens();
                let name = if rng.coin() {
                    op.canonical_name()
                } else {
                    op.alias_name()
                };
                format!("{name}({pad}{a}{pad})")
            }
            Self::CsWinsor { arg, n_sigma } => {
                let a = arg.to_metamorphic_source(rng);
                let pad = rng.ws_inside_parens();
                let name = if rng.coin() { "cs_winsor" } else { "winsor" };
                format!("{name}({pad}{a},{pad}{n_sigma}{pad})")
            }
        };
        let extra_parens = rng.choose(3);
        let mut wrapped = core;
        for _ in 0..extra_parens {
            let pad = rng.ws_inside_parens();
            wrapped = format!("({pad}{wrapped}{pad})");
        }
        wrapped
    }
}

fn format_clean_float(v: f64) -> String {
    let s = v.to_string();
    if s.contains('.') || s.contains('e') || s.contains('E') {
        s
    } else {
        format!("{s}.0")
    }
}

fn arb_leaf() -> BoxedStrategy<GenExpr> {
    let floats: Vec<f64> = vec![-2.5, -0.75, -0.25, 0.0, 0.25, 0.5, 1.5, 2.25, 3.5];
    prop_oneof![
        6 => (0_usize..OHLCV_FIELDS.len()).prop_map(GenExpr::Field),
        2 => (-5_i64..=8_i64).prop_map(GenExpr::IntLit),
        2 => proptest::sample::select(floats).prop_map(GenExpr::FloatLit),
    ]
    .boxed()
}

fn arb_expr_tree(max_depth: u32, max_window: usize, include_pow: bool) -> BoxedStrategy<GenExpr> {
    let leaf = arb_leaf();
    leaf.prop_recursive(max_depth, 48, 3, move |inner| {
        let unary_neg = inner.clone().prop_map(|e| GenExpr::UnaryNeg(Box::new(e)));
        let unary_not = inner.clone().prop_map(|e| GenExpr::UnaryNot(Box::new(e)));
        let binary = (
            proptest::sample::select(GenBinOp::ALL.to_vec()),
            inner.clone(),
            inner.clone(),
        )
            .prop_map(|(op, left, right)| GenExpr::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
            });
        let cond = (inner.clone(), inner.clone(), inner.clone()).prop_map(
            |(cond, then_expr, else_expr)| GenExpr::Conditional {
                cond: Box::new(cond),
                then_expr: Box::new(then_expr),
                else_expr: Box::new(else_expr),
            },
        );
        let ts_unary = (
            proptest::sample::select(GenTsUnaryOp::ALL.to_vec()),
            inner.clone(),
            2_usize..=max_window,
        )
            .prop_map(|(op, arg, window)| GenExpr::TsUnary {
                op,
                arg: Box::new(arg),
                window,
            });
        let ts_corr = (inner.clone(), inner.clone(), 2_usize..=max_window).prop_map(
            |(left, right, window)| GenExpr::TsCorr {
                left: Box::new(left),
                right: Box::new(right),
                window,
            },
        );
        let cs_unary = (
            proptest::sample::select(GenCsUnaryOp::ALL.to_vec()),
            inner.clone(),
        )
            .prop_map(|(op, arg)| GenExpr::CsUnary {
                op,
                arg: Box::new(arg),
            });
        let cs_winsor = (inner.clone(), 1_u8..=4_u8).prop_map(|(arg, n_sigma)| GenExpr::CsWinsor {
            arg: Box::new(arg),
            n_sigma,
        });
        if include_pow {
            let pow = (inner, 1_u8..=3_u8).prop_map(|(base, exp)| GenExpr::Pow {
                base: Box::new(base),
                exp,
            });
            prop_oneof![
                2 => unary_neg,
                1 => unary_not,
                4 => binary,
                1 => pow,
                2 => cond,
                4 => ts_unary,
                2 => ts_corr,
                3 => cs_unary,
                1 => cs_winsor,
            ]
            .boxed()
        } else {
            prop_oneof![
                2 => unary_neg,
                1 => unary_not,
                4 => binary,
                2 => cond,
                5 => ts_unary,
                2 => ts_corr,
                3 => cs_unary,
                1 => cs_winsor,
            ]
            .boxed()
        }
    })
    .boxed()
}

/// Explicit synthetic multi-instrument × multi-date daily OHLCV panel with
/// positive realistic prices/volumes and intentional `NaN` / `MissingReason::Missing`
/// holes. Strictly synthetic offline fixture for differential and warmup oracles.
fn synthetic_ohlcv_panel(
    n_dates: usize,
    n_instruments: usize,
    mutate_prefix_before: Option<usize>,
) -> Panel {
    let dates: Vec<TradingDate> = (0..n_dates)
        .map(|d| TradingDate::from_days(19_800 + d as u64))
        .collect();
    let instruments: Vec<InstrumentId> = (1..=n_instruments)
        .map(|i| InstrumentId::new(i as u64))
        .collect();
    let fields: Vec<FieldName> = OHLCV_BASENAMES
        .iter()
        .map(|name| FieldName::new(*name))
        .collect();

    let mut values = Vec::with_capacity(OHLCV_BASENAMES.len() * n_dates * n_instruments);
    for (f_idx, &field) in OHLCV_BASENAMES.iter().enumerate() {
        for t in 0..n_dates {
            for i in 0..n_instruments {
                let v = if mutate_prefix_before.is_some_and(|cutoff| t < cutoff) {
                    match (t + i + f_idx) % 5 {
                        0 => 1.0e9,
                        1 => -1.0e9,
                        2 => f64::NAN,
                        3 => 9.876_543_21e8,
                        _ => -4.321_987_65e8,
                    }
                } else {
                    let close_base = 20.0
                        + (i as f64) * 3.1
                        + ((t as f64) * 0.27 + (i as f64) * 0.73).sin() * 2.5
                        + ((t * 5 + i * 7) % 11) as f64 * 0.13;
                    let open_base = close_base * (1.0 + 0.015 * ((t + 2 * i) as f64).cos());
                    // Intentional sparse missing cells across distinct dates/instruments/fields.
                    let is_hole = (field == "close" && t == 5 && i == 1)
                        || (field == "open" && t == 11 && i == 3)
                        || (field == "volume" && t == 16 && i == 2)
                        || (field == "high" && t == 19 && i == 0);
                    if is_hole {
                        f64::NAN
                    } else {
                        match field {
                            "close" => close_base,
                            "open" => open_base,
                            "high" => close_base.max(open_base) + 0.65 + (i as f64) * 0.04,
                            "low" => (close_base.min(open_base) - 0.55).max(1.0),
                            "volume" => {
                                1_500.0 + ((t * 37 + i * 53) % 700) as f64 + (t as f64) * 11.25
                            }
                            _ => f64::NAN,
                        }
                    }
                };
                values.push(v);
            }
        }
    }
    let missing = values
        .iter()
        .map(|v| v.is_nan().then_some(MissingReason::Missing))
        .collect();
    let core = PanelCore::try_new(OHLCV_BASENAMES.len(), dates, instruments, values, missing)
        .expect("valid synthetic OHLCV PanelCore");
    Panel::try_new_ephemeral(core, fields, "CN", PanelPriceBasis::Raw)
        .expect("valid synthetic ephemeral OHLCV Panel")
}

fn prepare_request(
    factor_id: u64,
    checked: super::CheckedExpr,
    panel: &Panel,
    registry: &OperatorRegistry,
) -> PreparedEvalRequest {
    PreparedEvalRequest::new(
        FactorId::new(factor_id),
        checked,
        vec![ExprInput::panel(panel.clone())],
        "CN".to_string(),
        None,
        None,
        registry,
    )
    .expect("prepared request")
}

fn assert_slice_bit_exact(lhs: &[f64], rhs: &[f64], label: &str) -> Result<(), TestCaseError> {
    prop_assert_eq!(lhs.len(), rhs.len(), "{}: length mismatch", label);
    for (idx, (&a, &b)) in lhs.iter().zip(rhs.iter()).enumerate() {
        prop_assert_eq!(
            a.is_nan(),
            b.is_nan(),
            "{}: NaN mask mismatch at cell {} (lhs={:?}, rhs={:?})",
            label,
            idx,
            a,
            b
        );
        if !a.is_nan() {
            prop_assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{}: finite bit mismatch at cell {} (lhs={:?}, rhs={:?})",
                label,
                idx,
                a,
                b
            );
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 1. Recursive Typed AST Generator + Round-Trip & Canonical Idempotence Oracle
// ---------------------------------------------------------------------------

#[test]
fn expr_proptest_recursive_ast_roundtrip_canonical_idempotence_256() {
    let registry = OperatorRegistry::platform();
    let strategy = arb_expr_tree(5, 5, true);
    runner_with_cases(
        "expr_proptest_recursive_ast_roundtrip_canonical_idempotence_256",
        0xC200_0001,
        256,
    )
    .run(&strategy, |tree| {
        let source = tree.to_source();
        let checked = parse_checked_expression(&source, &registry)
            .map_err(|err| TestCaseError::fail(format!("parse failed for {source:?}: {err:?}")))?;

        // DSL round-trip via render_source(): checked -> DSL -> checked.
        let rendered = checked.normalized().render_source();
        let reparsed = parse_checked_expression(&rendered, &registry).map_err(|err| {
            TestCaseError::fail(format!(
                "round-trip parse failed for rendered {rendered:?} (origin {source:?}): {err:?}"
            ))
        })?;

        prop_assert_eq!(checked.canonical(), reparsed.canonical());
        prop_assert_eq!(checked.key(), reparsed.key());
        prop_assert_eq!(checked.structural(), reparsed.structural());
        prop_assert_eq!(checked.referenced_fields(), reparsed.referenced_fields());
        prop_assert_eq!(
            checked.operator_construction_closure(),
            reparsed.operator_construction_closure()
        );
        prop_assert_eq!(rendered, reparsed.normalized().render_source());

        // Direct AST re-checking idempotence.
        let rechecked = registry
            .check_expr(checked.normalized().clone())
            .map_err(|err| TestCaseError::fail(format!("re-check failed: {err:?}")))?;
        prop_assert_eq!(checked.canonical(), rechecked.canonical());
        prop_assert_eq!(checked.key(), rechecked.key());
        prop_assert_eq!(checked.structural(), rechecked.structural());
        prop_assert_eq!(checked.referenced_fields(), rechecked.referenced_fields());
        prop_assert_eq!(
            checked.operator_construction_closure(),
            rechecked.operator_construction_closure()
        );
        Ok(())
    })
    .expect("256 deterministic recursive AST round-trip & canonical idempotence cases");
}

// ---------------------------------------------------------------------------
// 2. Metamorphic Normalization Invariance Oracle
// ---------------------------------------------------------------------------

#[test]
fn expr_proptest_metamorphic_normalization_invariance_256() {
    let registry = OperatorRegistry::platform();
    let strategy = (arb_expr_tree(5, 5, true), any::<u64>(), any::<u64>());
    runner_with_cases(
        "expr_proptest_metamorphic_normalization_invariance_256",
        0xC200_0002,
        256,
    )
    .run(&strategy, |(tree, seed_a, seed_b)| {
        let mut rng_a = StyleRng::new(seed_a ^ 0xA5A5_5A5A_1234_5678);
        let mut rng_b = StyleRng::new(seed_b ^ 0x5A5A_A5A5_8765_4321);
        let surface_a = tree.to_metamorphic_source(&mut rng_a);
        let surface_b = tree.to_metamorphic_source(&mut rng_b);

        let checked_a = parse_checked_expression(&surface_a, &registry).map_err(|err| {
            TestCaseError::fail(format!("metamorphic A failed {surface_a:?}: {err:?}"))
        })?;
        let checked_b = parse_checked_expression(&surface_b, &registry).map_err(|err| {
            TestCaseError::fail(format!("metamorphic B failed {surface_b:?}: {err:?}"))
        })?;

        prop_assert_eq!(
            checked_a.canonical(),
            checked_b.canonical(),
            "canonical divergence between {:?} and {:?}",
            surface_a,
            surface_b
        );
        prop_assert_eq!(checked_a.key(), checked_b.key());
        Ok(())
    })
    .expect("256 deterministic metamorphic normalization invariance cases");
}

// ---------------------------------------------------------------------------
// 3. `let` Program & Label Grammar Oracle
// ---------------------------------------------------------------------------

#[test]
fn expr_proptest_let_program_and_label_grammar_oracle_192() {
    let registry = OperatorRegistry::platform();
    let engine = EvalEngine::new(&registry);
    // Synthetic 4-instrument × 16-date OHLCV panel for `let` vs inlined eval equivalence.
    let panel = synthetic_ohlcv_panel(16, 4, None);

    // Deterministic resource bound checks near MAX_PROGRAM_DEPTH:
    // Exact boundary (MAX_PROGRAM_DEPTH - 1 unary negations + 1 literal = depth MAX_PROGRAM_DEPTH)
    // must succeed; one level deeper must fail closed with FactorError::ResourceLimit.
    let at_depth_limit = format!("{}1", "-".repeat(MAX_PROGRAM_DEPTH - 1));
    let checked_at_limit = parse_checked_expression(&at_depth_limit, &registry)
        .expect("exact MAX_PROGRAM_DEPTH unary chain must parse");
    assert_eq!(
        checked_at_limit.structural().maximum_depth(),
        MAX_PROGRAM_DEPTH
    );

    let over_depth_limit = format!("{}1", "-".repeat(MAX_PROGRAM_DEPTH));
    assert!(matches!(
        parse_checked_expression(&over_depth_limit, &registry),
        Err(FactorError::ResourceLimit { .. })
    ));

    let strategy = (
        arb_expr_tree(2, 4, false),
        arb_expr_tree(2, 4, false),
        arb_expr_tree(2, 4, false),
        1_usize..=8_usize,
        1_usize..=8_usize,
        0_u8..3_u8,
    );
    runner_with_cases(
        "expr_proptest_let_program_and_label_grammar_oracle_192",
        0xC200_0003,
        192,
    )
    .run(&strategy, |(e0, e1, e2, h1, h2, label_mode)| {
        let s0 = e0.to_source();
        let s1 = e1.to_source();
        let s2 = e2.to_source();

        // Multi-binding `let` program with shared subexpressions.
        let prog_src = format!(
            "v0 = {s0};\n\
             v1 = ts_mean(v0, 3) + ({s1});\n\
             v2 = cs_rank(v1) - ({s2});\n\
             (v1 * v2) + (v0 - v2)"
        );
        let alpha_renamed_src = format!(
            "alpha_a = {s0};\n\
             alpha_b = ts_mean(alpha_a, 3) + ({s1});\n\
             alpha_c = cs_rank(alpha_b) - ({s2});\n\
             (alpha_b * alpha_c) + (alpha_a - alpha_c)"
        );
        let inlined_v1 = format!("(ts_mean(({s0}), 3) + ({s1}))");
        let inlined_v2 = format!("(cs_rank({inlined_v1}) - ({s2}))");
        let inlined_src = format!("(({inlined_v1} * {inlined_v2}) + (({s0}) - {inlined_v2}))");

        let checked_prog = parse_checked_program(&prog_src, &registry)
            .map_err(|err| TestCaseError::fail(format!("let program failed: {err:?}")))?;
        let checked_alpha = parse_checked_program(&alpha_renamed_src, &registry)
            .map_err(|err| TestCaseError::fail(format!("alpha-renamed program failed: {err:?}")))?;
        let checked_inlined = parse_checked_expression(&inlined_src, &registry)
            .map_err(|err| TestCaseError::fail(format!("inlined expr failed: {err:?}")))?;

        // Alpha-renaming invariance and render_source round-trip for `let` programs.
        prop_assert_eq!(checked_prog.canonical(), checked_alpha.canonical());
        prop_assert_eq!(checked_prog.key(), checked_alpha.key());
        prop_assert_eq!(checked_prog.structural(), checked_alpha.structural());

        let prog_rendered = checked_prog.normalized().render_source();
        let prog_reparsed = parse_checked_program(&prog_rendered, &registry)
            .map_err(|err| TestCaseError::fail(format!("let render round-trip failed: {err:?}")))?;
        prop_assert_eq!(checked_prog.canonical(), prog_reparsed.canonical());
        prop_assert_eq!(checked_prog.key(), prog_reparsed.key());

        // `let` program vs inlined single expression: warmup, fields, and bit-exact evaluation.
        let w_prog = checked_prog
            .warmup_requirements(&registry)
            .map_err(|err| TestCaseError::fail(format!("warmup prog failed: {err:?}")))?;
        let w_inlined = checked_inlined
            .warmup_requirements(&registry)
            .map_err(|err| TestCaseError::fail(format!("warmup inlined failed: {err:?}")))?;
        prop_assert_eq!(w_prog, w_inlined);

        let fields_prog: BTreeSet<&str> = checked_prog
            .referenced_fields()
            .iter()
            .map(FieldName::as_str)
            .collect();
        let fields_inlined: BTreeSet<&str> = checked_inlined
            .referenced_fields()
            .iter()
            .map(FieldName::as_str)
            .collect();
        prop_assert_eq!(fields_prog, fields_inlined);

        let req_prog = prepare_request(92_001, checked_prog, &panel, &registry);
        let req_inlined = prepare_request(92_002, checked_inlined, &panel, &registry);
        let val_prog = engine
            .evaluate_batch(&req_prog)
            .map_err(|err| TestCaseError::fail(format!("eval let prog failed: {err:?}")))?;
        let val_inlined = engine
            .evaluate_batch(&req_inlined)
            .map_err(|err| TestCaseError::fail(format!("eval inlined failed: {err:?}")))?;
        prop_assert_eq!(val_prog.dates(), val_inlined.dates());
        prop_assert_eq!(val_prog.instruments(), val_inlined.instruments());
        prop_assert_eq!(val_prog.missing(), val_inlined.missing());
        assert_slice_bit_exact(val_prog.values(), val_inlined.values(), "let vs inlined")?;

        // Surface duplicate binding name is strictly rejected (SSA rule in parse_checked_program).
        let dup_ssa = format!("x = {s0}; x = {s1}; x");
        prop_assert!(
            matches!(
                parse_checked_program(&dup_ssa, &registry),
                Err(FactorError::Parse { .. })
            ),
            "duplicate SSA binding must be rejected with Parse error"
        );

        // Programmatic nested `Expr::Let` shadowing is admitted, alpha-equivalent to
        // distinct names, and evaluates bit-identically to the inner-binding inline form.
        let b1 = Arc::new(
            parse_checked_expression(&s0, &registry)
                .expect("b1")
                .into_normalized(),
        );
        let b2 = Arc::new(
            parse_checked_expression(&s1, &registry)
                .expect("b2")
                .into_normalized(),
        );
        let body_shadow = Arc::new(Expr::Binary {
            left: Arc::clone(&b2),
            op: "add".to_string(),
            right: Arc::clone(&b2),
        });
        let shadowed_ast = Expr::Let {
            name: "shadow_var".to_string(),
            binding: Arc::clone(&b1),
            body: Arc::new(Expr::Let {
                name: "shadow_var".to_string(),
                binding: Arc::clone(&b2),
                body: Arc::clone(&body_shadow),
            }),
        };
        let renamed_ast = Expr::Let {
            name: "outer_v".to_string(),
            binding: b1,
            body: Arc::new(Expr::Let {
                name: "inner_v".to_string(),
                binding: b2,
                body: body_shadow,
            }),
        };
        let checked_shadowed = registry
            .check_expr(shadowed_ast)
            .map_err(|err| TestCaseError::fail(format!("shadowed AST check failed: {err:?}")))?;
        let checked_renamed = registry
            .check_expr(renamed_ast)
            .map_err(|err| TestCaseError::fail(format!("renamed AST check failed: {err:?}")))?;
        prop_assert_eq!(checked_shadowed.canonical(), checked_renamed.canonical());
        prop_assert_eq!(checked_shadowed.key(), checked_renamed.key());

        let shadow_inline = parse_checked_expression(&format!("({s1}) + ({s1})"), &registry)
            .expect("shadow inline");
        let val_shadow = engine
            .evaluate_batch(&prepare_request(
                92_003,
                checked_shadowed,
                &panel,
                &registry,
            ))
            .expect("eval shadowed");
        let val_shadow_inline = engine
            .evaluate_batch(&prepare_request(92_004, shadow_inline, &panel, &registry))
            .expect("eval shadow inline");
        assert_slice_bit_exact(
            val_shadow.values(),
            val_shadow_inline.values(),
            "shadowed let vs inline",
        )?;

        // Label grammar vs causal firewall:
        let (label_src, expected_nodes, expected_purge) = match label_mode {
            0 => (
                format!("cs_rank(fwd_ret({s0}, {h1}))"),
                vec![(LabelFwdOpKind::Forward, h1)],
                h1,
            ),
            1 => (
                format!("cs_zscore(fwd_ret_c2c({s1}, {h2}))"),
                vec![(LabelFwdOpKind::CloseToClose, h2)],
                0,
            ),
            _ => (
                format!("fwd_ret({s0}, {h1}) - fwd_ret_c2c({s1}, {h2})"),
                vec![
                    (LabelFwdOpKind::Forward, h1),
                    (LabelFwdOpKind::CloseToClose, h2),
                ],
                h1,
            ),
        };
        let checked_label = parse_checked_label_expression(&label_src, &registry)
            .map_err(|err| TestCaseError::fail(format!("label parse failed: {err:?}")))?;
        prop_assert_eq!(checked_label.required_purge_sessions, expected_purge);
        prop_assert_eq!(checked_label.fwd_nodes.len(), expected_nodes.len());
        for (node, (exp_kind, exp_h)) in checked_label.fwd_nodes.iter().zip(expected_nodes) {
            prop_assert_eq!(node.kind, exp_kind);
            prop_assert_eq!(node.horizon, exp_h);
        }

        // Causal factor parsers & firewall strictly reject forward label ops.
        prop_assert!(
            matches!(
                reject_label_only_ops(&label_src),
                Err(FactorError::ContractViolation { .. })
            ),
            "reject_label_only_ops must reject forward label ops"
        );
        prop_assert!(
            matches!(
                parse_checked_expression(&label_src, &registry),
                Err(FactorError::UnknownOperator { .. })
            ),
            "parse_checked_expression must reject forward label ops"
        );
        // Comments mentioning fwd_ret do not trigger false positives.
        let causal_with_comment = format!("{s0} # fwd_ret(1d:close, {h1})");
        prop_assert!(reject_label_only_ops(&causal_with_comment).is_ok());

        // Nested fwd_ret and invalid horizons are rejected by label parser.
        let nested_label = format!("fwd_ret(fwd_ret({s0}, {h1}), {h2})");
        prop_assert!(
            matches!(
                parse_checked_label_expression(&nested_label, &registry),
                Err(FactorError::ContractViolation { .. })
            ),
            "nested fwd_ret must be rejected"
        );
        let zero_horizon = format!("fwd_ret({s0}, 0)");
        prop_assert!(
            matches!(
                parse_checked_label_expression(&zero_horizon, &registry),
                Err(FactorError::ContractViolation { .. })
            ),
            "zero-horizon fwd_ret must be rejected"
        );
        Ok(())
    })
    .expect("192 deterministic let-program and label-grammar cases");
}

// ---------------------------------------------------------------------------
// 4. Naive Per-Factor Eval vs. `evaluate_raw_batch_cse` Differential Oracle
// ---------------------------------------------------------------------------

#[test]
fn expr_proptest_batch_cse_differential_oracle_128() {
    let registry = OperatorRegistry::platform();
    let engine = EvalEngine::new(&registry);
    // Explicit synthetic 6-instrument × 24-date OHLCV panel with intentional NaN holes.
    let panel = synthetic_ohlcv_panel(24, 6, None);

    let strategy = (
        arb_expr_tree(2, 4, false),
        arb_expr_tree(2, 4, false),
        arb_expr_tree(2, 4, false),
        proptest::collection::vec((0_usize..8_usize, 2_usize..=5_usize), 4..=8),
    );
    runner_with_cases(
        "expr_proptest_batch_cse_differential_oracle_128",
        0xC200_0004,
        128,
    )
    .run(&strategy, |(shared_a, shared_b, shared_c, batch_specs)| {
        let sa = shared_a.to_source();
        let sb = shared_b.to_source();
        let sc = shared_c.to_source();

        let mut sources = Vec::with_capacity(batch_specs.len());
        for (template, w) in batch_specs {
            let expr_src = match template {
                0 => format!("ts_mean(({sa}), {w}) + cs_rank(({sb}))"),
                1 => format!("cs_zscore(ts_mean(({sa}), {w})) - ({sc})"),
                2 => format!("-(ts_mean(({sa}), {w}) + cs_rank(({sb})))"),
                3 => format!("ts_std(({sa}), {w}) * cs_demean(({sb}))"),
                4 => format!("if(({sa}) > ({sb}), ts_sum(({sa}), {w}), cs_winsor(({sc}), 2))"),
                5 => format!("ts_corr(({sa}), ({sb}), {w}) + ts_rank(({sc}), {w})"),
                6 => format!("ts_delay(cs_rank(({sb})), {w}) - ts_delta(({sa}), {w})"),
                _ => format!("cs_rank(ts_max(({sa}), {w}) - ts_min(({sb}), {w}))"),
            };
            sources.push(expr_src);
        }

        let requests: Vec<PreparedEvalRequest> = sources
            .iter()
            .enumerate()
            .map(|(idx, src)| {
                let checked = parse_checked_expression(src, &registry)
                    .unwrap_or_else(|err| panic!("CSE oracle parse failed for {src:?}: {err:?}"));
                prepare_request(93_000 + idx as u64, checked, &panel, &registry)
            })
            .collect();

        // Reference: independent per-factor `evaluate_batch`.
        let naive_results: Vec<Result<FactorValue, FactorError>> = requests
            .iter()
            .map(|req| engine.evaluate_batch(req))
            .collect();

        // Candidates: serial CSE, parallel CSE, and streamed FactorValue CSE.
        let cse_serial = engine.evaluate_raw_batch_cse(&requests, Some(1));
        let cse_parallel = engine.evaluate_raw_batch_cse(&requests, Some(4));
        let mut cse_stream: Vec<Result<FactorValue, FactorError>> =
            Vec::with_capacity(requests.len());
        let stream_res: Result<(), std::convert::Infallible> = engine.evaluate_batch_cse_stream(
            &requests,
            Some(4),
            |_idx, fv_res| Ok(fv_res),
            |_idx, fv_res| {
                cse_stream.push(fv_res);
                Ok(())
            },
        );
        stream_res.expect("infallible stream");

        prop_assert_eq!(cse_serial.len(), requests.len());
        prop_assert_eq!(cse_parallel.len(), requests.len());
        prop_assert_eq!(cse_stream.len(), requests.len());

        for idx in 0..requests.len() {
            match (
                &naive_results[idx],
                &cse_serial[idx],
                &cse_parallel[idx],
                &cse_stream[idx],
            ) {
                (Ok(naive_fv), Ok(raw_1), Ok(raw_4), Ok(stream_fv)) => {
                    prop_assert_eq!(naive_fv.dates(), stream_fv.dates());
                    prop_assert_eq!(naive_fv.instruments(), stream_fv.instruments());
                    prop_assert_eq!(naive_fv.missing(), stream_fv.missing());

                    assert_slice_bit_exact(
                        naive_fv.values(),
                        raw_1,
                        &format!("cse_serial[{idx}] {}", sources[idx]),
                    )?;
                    assert_slice_bit_exact(
                        naive_fv.values(),
                        raw_4,
                        &format!("cse_parallel[{idx}] {}", sources[idx]),
                    )?;
                    assert_slice_bit_exact(
                        naive_fv.values(),
                        stream_fv.values(),
                        &format!("cse_stream[{idx}] {}", sources[idx]),
                    )?;
                }
                (n, s1, s4, st) => {
                    return Err(TestCaseError::fail(format!(
                        "CSE evaluation failed or mismatched at factor {idx} ({}): naive={:?} serial={:?} par={:?} stream={:?}",
                        sources[idx],
                        n.as_ref().err(),
                        s1.as_ref().err(),
                        s4.as_ref().err(),
                        st.as_ref().err(),
                    )));
                }
            }
        }
        Ok(())
    })
    .expect("128 deterministic batch CSE differential oracle cases");
}

// ---------------------------------------------------------------------------
// 5. Warmup Prefix-Perturbation Oracle
// ---------------------------------------------------------------------------

#[test]
fn expr_proptest_warmup_prefix_perturbation_oracle_192() {
    let registry = OperatorRegistry::platform();
    let engine = EvalEngine::new(&registry);
    let n_dates = 30_usize;
    let n_instr = 5_usize;
    // Explicit synthetic 5-instrument × 30-date OHLCV panel.
    let base_panel = synthetic_ohlcv_panel(n_dates, n_instr, None);

    // Sanity check: recursive operators report `all_available_history == true`.
    for recursive_src in [
        "ema(1d:close, 5)",
        "sma(1d:close, 5, 1)",
        "cumsum(1d:close)",
    ] {
        let checked = parse_checked_expression(recursive_src, &registry).expect("recursive parse");
        let w = checked
            .warmup_requirements(&registry)
            .expect("recursive warmup");
        assert!(
            w.all_available_history,
            "{recursive_src} must report all_available_history"
        );
    }

    // Pre-build perturbed panels for every possible prefix cutoff `2..n_dates` once so
    // the 192-case property loop avoids rebuilding PanelCore per case.
    let perturbed_panels: Vec<Panel> = (0..n_dates)
        .map(|cutoff| synthetic_ohlcv_panel(n_dates, n_instr, Some(cutoff)))
        .collect();

    // Depth <= 4 with window <= 4 guarantees lookback <= 16, leaving >= 12 rows after
    // `lookback + 2` on a 30-date panel and strictly bounded magnitudes under ±1e9 mutation.
    let strategy = (arb_expr_tree(4, 4, false), any::<usize>());
    runner_with_cases(
        "expr_proptest_warmup_prefix_perturbation_oracle_192",
        0xC200_0005,
        192,
    )
    .run(&strategy, |(tree, t0_selector)| {
        let source = tree.to_source();
        let checked = parse_checked_expression(&source, &registry)
            .map_err(|err| TestCaseError::fail(format!("parse failed for {source:?}: {err:?}")))?;
        let warmup = checked
            .warmup_requirements(&registry)
            .map_err(|err| TestCaseError::fail(format!("warmup failed for {source:?}: {err:?}")))?;
        prop_assert!(
            !warmup.all_available_history,
            "finite-window expression {source:?} unexpectedly flagged all_available_history"
        );
        prop_assert!(warmup.minimum_observations >= 1);

        let lookback = usize::try_from(warmup.minimum_observations - 1)
            .map_err(|_| TestCaseError::fail("lookback overflow"))?;
        let min_t0 = lookback + 2;
        prop_assert!(
            min_t0 < n_dates,
            "lookback {lookback} too large for {n_dates}-date panel (expr {source:?})"
        );
        let t0 = min_t0 + (t0_selector % (n_dates - min_t0));
        let mutate_before = t0 - lookback;
        prop_assert!(mutate_before >= 2);

        let req_orig = prepare_request(94_001, checked.clone(), &base_panel, &registry);
        let req_pert = prepare_request(
            94_002,
            checked,
            &perturbed_panels[mutate_before],
            &registry,
        );

        let orig = engine
            .evaluate_batch(&req_orig)
            .map_err(|err| TestCaseError::fail(format!("orig eval failed ({source:?}): {err:?}")))?;
        let pert = engine
            .evaluate_batch(&req_pert)
            .map_err(|err| TestCaseError::fail(format!("pert eval failed ({source:?}): {err:?}")))?;

        let start_cell = t0 * n_instr;
        prop_assert_eq!(
            &orig.missing()[start_cell..],
            &pert.missing()[start_cell..],
            "missing mask mismatch on rows >= {} (lookback={}, mutate_before={}, expr={:?})",
            t0,
            lookback,
            mutate_before,
            source
        );
        for row in t0..n_dates {
            for col in 0..n_instr {
                let idx = row * n_instr + col;
                let a = orig.values()[idx];
                let b = pert.values()[idx];
                prop_assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "0-ULP warmup violation at row={} col={} (t0={}, lookback={}, mutate_before={}, expr={:?}): orig={:?} pert={:?}",
                    row,
                    col,
                    t0,
                    lookback,
                    mutate_before,
                    source,
                    a,
                    b
                );
            }
        }
        Ok(())
    })
    .expect("192 deterministic warmup prefix-perturbation cases");
}

// ---------------------------------------------------------------------------
// 6. Grammar-Guided Mutation Fuzzing Oracle
// ---------------------------------------------------------------------------

#[test]
fn expr_proptest_grammar_guided_mutation_fuzzing_256() {
    let registry = OperatorRegistry::platform();

    // Deterministic extreme depth mutation beyond MAX_PROGRAM_DEPTH (both unary chain and
    // nested calls) must never panic and must return typed Err(FactorError::ResourceLimit).
    let deep_unary = format!("{}1d:close", "-".repeat(MAX_PROGRAM_DEPTH + 5));
    let deep_res = catch_unwind(AssertUnwindSafe(|| {
        parse_checked_expression(&deep_unary, &registry)
    }))
    .expect("deep unary chain must not panic");
    assert!(matches!(deep_res, Err(FactorError::ResourceLimit { .. })));

    let deep_unbalanced = format!("{}1d:close", "(".repeat(MAX_PROGRAM_DEPTH + 5));
    let deep_unbal_res = catch_unwind(AssertUnwindSafe(|| {
        parse_checked_expression(&deep_unbalanced, &registry)
    }))
    .expect("deep unbalanced parens must not panic");
    assert!(deep_unbal_res.is_err());

    let strategy = (
        arb_expr_tree(3, 4, true),
        arb_expr_tree(2, 4, false),
        any::<usize>(),
        0_u8..12_u8,
    );
    runner_with_cases(
        "expr_proptest_grammar_guided_mutation_fuzzing_256",
        0xC200_0006,
        256,
    )
    .run(
        &strategy,
        |(base_a, base_b, pos_selector, mutation_kind)| {
            let sa = base_a.to_source();
            let sb = base_b.to_source();
            // Wrap in a call so there are guaranteed parentheses, commas, and operators.
            let valid_expr = format!("ts_mean(({sa}) + ({sb}), 3)");

            let check_no_panic_expr =
                |src: &str| -> Result<Result<super::CheckedExpr, FactorError>, TestCaseError> {
                    catch_unwind(AssertUnwindSafe(|| {
                        parse_checked_expression(src, &registry)
                    }))
                    .map_err(|_| {
                        TestCaseError::fail(format!("parse_checked_expression panicked on {src:?}"))
                    })
                };
            let check_no_panic_prog = |src: &str| -> Result<
                Result<super::CheckedExpr, FactorError>,
                TestCaseError,
            > {
                catch_unwind(AssertUnwindSafe(|| parse_checked_program(src, &registry))).map_err(
                    |_| TestCaseError::fail(format!("parse_checked_program panicked on {src:?}")),
                )
            };

            match mutation_kind {
                // 0: Delete a single parenthesis -> strictly unbalanced -> must return Err.
                0 => {
                    let paren_positions: Vec<usize> = valid_expr
                        .char_indices()
                        .filter_map(|(i, c)| matches!(c, '(' | ')').then_some(i))
                        .collect();
                    let drop_idx = paren_positions[pos_selector % paren_positions.len()];
                    let mut mutated = valid_expr.clone();
                    mutated.remove(drop_idx);
                    let res = check_no_panic_expr(&mutated)?;
                    prop_assert!(
                        res.is_err(),
                        "deleted paren unexpectedly parsed: {mutated:?}"
                    );
                }
                // 1: Duplicate non-unary binary operator -> must return Err.
                1 => {
                    let ops = ["+", "*", "/", "^", "&", "|", ">", "<", "==", "!="];
                    let op = ops[pos_selector % ops.len()];
                    let mutated = format!("({sa}) {op} {op} ({sb})");
                    let res = check_no_panic_expr(&mutated)?;
                    prop_assert!(
                        res.is_err(),
                        "duplicated op unexpectedly parsed: {mutated:?}"
                    );
                }
                // 2: Truncate strictly inside an open call -> must return Err.
                2 => {
                    let prefix_len = 8 + (pos_selector % (valid_expr.len() - 9).max(1));
                    let cut = valid_expr
                        .char_indices()
                        .map(|(i, _)| i)
                        .take_while(|&i| i <= prefix_len)
                        .last()
                        .unwrap_or(8);
                    let truncated = &valid_expr[..cut];
                    let res = check_no_panic_expr(truncated)?;
                    prop_assert!(
                        res.is_err(),
                        "truncated call unexpectedly parsed: {truncated:?}"
                    );
                }
                // 3: Inject non-positive or float window (0, -3, 2.5) -> must return Err.
                3 => {
                    let bad_windows = ["0", "-3", "2.5"];
                    let w = bad_windows[pos_selector % bad_windows.len()];
                    let ts_ops = ["ts_mean", "ts_std", "ts_delay", "ts_rank"];
                    let op = ts_ops[(pos_selector / 3) % ts_ops.len()];
                    let mutated = format!("{op}(({sa}), {w})");
                    let res = check_no_panic_expr(&mutated)?;
                    prop_assert!(
                        res.is_err(),
                        "invalid window unexpectedly parsed: {mutated:?}"
                    );
                }
                // 4: Inject wrong arity -> must return Err.
                4 => {
                    let wrong_arity = match pos_selector % 4 {
                        0 => format!("ts_mean(({sa}))"),
                        1 => format!("cs_rank(({sa}), 2)"),
                        2 => format!("ts_corr(({sa}), ({sb}))"),
                        _ => format!("if(({sa}), ({sb}))"),
                    };
                    let res = check_no_panic_expr(&wrong_arity)?;
                    prop_assert!(
                        res.is_err(),
                        "wrong arity unexpectedly parsed: {wrong_arity:?}"
                    );
                }
                // 5: Overflowing integer (i64::MAX + 1) or non-finite float (1e309) -> must return Err.
                5 => {
                    let mutated = if pos_selector.is_multiple_of(2) {
                        format!("({sa}) + 9223372036854775808")
                    } else {
                        format!("({sa}) + 1e309")
                    };
                    let res = check_no_panic_expr(&mutated)?;
                    prop_assert!(
                        res.is_err(),
                        "overflowing literal unexpectedly parsed: {mutated:?}"
                    );
                }
                // 6: Edge valid literals (i64::MAX and -0.0) -> must not panic & normalize cleanly.
                6 => {
                    let max_src = format!("({sa}) + {}", i64::MAX);
                    let checked_max = check_no_panic_expr(&max_src)?
                        .map_err(|err| TestCaseError::fail(format!("i64::MAX failed: {err:?}")))?;
                    prop_assert!(
                        checked_max
                            .canonical()
                            .contains("lit_int(9223372036854775807)")
                    );

                    let neg_zero_src = format!("({sa}) + (-0.0)");
                    let pos_zero_src = format!("({sa}) + (0.0)");
                    let checked_nz = check_no_panic_expr(&neg_zero_src)?
                        .map_err(|err| TestCaseError::fail(format!("-0.0 failed: {err:?}")))?;
                    let checked_pz = check_no_panic_expr(&pos_zero_src)?
                        .map_err(|err| TestCaseError::fail(format!("0.0 failed: {err:?}")))?;
                    prop_assert_eq!(checked_nz.canonical(), checked_pz.canonical());
                }
                // 7: Duplicate SSA binding in `let` program -> must return Err(FactorError::Parse).
                7 => {
                    let prog = format!("dup_v = {sa}; dup_v = {sb}; dup_v + 1");
                    let res = check_no_panic_prog(&prog)?;
                    prop_assert!(
                        matches!(res, Err(FactorError::Parse { .. })),
                        "duplicate SSA binding must return Parse error: {:?}",
                        prog
                    );
                }
                // 8: Self-referential cyclic binding -> must return Err(FactorError::Parse).
                8 => {
                    let prog = format!("cyc_v = cyc_v + ({sa}); cyc_v");
                    let res = check_no_panic_prog(&prog)?;
                    prop_assert!(
                        matches!(res, Err(FactorError::Parse { .. })),
                        "cyclic binding must return Parse error: {:?}",
                        prog
                    );
                }
                // 9: Reserved binding name or field-colliding binding -> must return Err.
                9 => {
                    let prog = if pos_selector.is_multiple_of(2) {
                        format!("if = {sa}; if")
                    } else {
                        format!("close = {sa}; close + 1d:close")
                    };
                    let res = check_no_panic_prog(&prog)?;
                    prop_assert!(res.is_err(), "reserved/colliding binding parsed: {prog:?}");
                }
                // 10: Deep mismatched parentheses -> must return Err without panic.
                10 => {
                    let depth = 64 + (pos_selector % 192);
                    let mutated = format!("{}({sa}){}", "(".repeat(depth), ")".repeat(depth - 1));
                    let res = check_no_panic_expr(&mutated)?;
                    prop_assert!(res.is_err(), "mismatched deep parens parsed");
                }
                // 11: Arbitrary UTF-8 char-boundary truncation -> must never panic across all parsers.
                _ => {
                    let char_boundaries: Vec<usize> =
                        valid_expr.char_indices().map(|(i, _)| i).collect();
                    let cut = char_boundaries[pos_selector % char_boundaries.len()];
                    let slice = &valid_expr[..cut];
                    let _ = check_no_panic_expr(slice)?;
                    let _ = check_no_panic_prog(slice)?;
                    let _ = catch_unwind(AssertUnwindSafe(|| {
                        parse_checked_label_expression(slice, &registry)
                    }))
                    .map_err(|_| {
                        TestCaseError::fail(format!(
                            "parse_checked_label_expression panicked on {slice:?}"
                        ))
                    })?;
                }
            }
            Ok(())
        },
    )
    .expect("256 deterministic grammar-guided mutation fuzzing cases");
}
