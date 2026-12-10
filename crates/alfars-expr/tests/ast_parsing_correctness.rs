use std::sync::Arc;
use std::time::Instant;

use alfars_contracts::domain_ids::expr::FactorId;
use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::{DataVersion, InstrumentId, SchemaVersion, SourceId, StorageHandle};
use alfars_core::time::{CalendarDay, CalendarFacts, CalendarKind, CalendarVersion};
use alfars_core::time::{Date, Frequency, ResampleRule, Timestamp, TradingDate};
use alfars_data::storage::sources::stable_category_hash_i64;
use alfars_data::{
    AssetClass, BoundCalendar, CaliberDecl, DatasetDescriptor, DatasetRegistry, DisclosureDecl,
    FieldName, Panel, PanelCore, PanelInputLineage, PanelPriceBasis, PanelVersion, PitRule,
};
use alfars_expr::eval::ScalarPartition;
use alfars_expr::{
    EvalEngine, Expr, ExprInput, FactorError, GroupKeyDecl, Literal, OperatorRegistry,
    PreparedEvalRequest, parse_checked_expression, parse_checked_program,
};

/// Build a canonical multi-field daily `Panel` from `(field_name, rows_x_instr)` matrices.
fn make_panel(mut fields: Vec<(&str, Vec<Vec<f64>>)>) -> Panel {
    assert!(!fields.is_empty());
    fields.sort_by_key(|(name, _)| *name);
    let row_count = fields[0].1.len();
    assert!(row_count > 0);
    let instrument_count = fields[0].1[0].len();
    assert!(instrument_count > 0);
    assert!(fields.iter().all(|(_, rows)| {
        rows.len() == row_count && rows.iter().all(|r| r.len() == instrument_count)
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
    for (_, rows) in &fields {
        for row in rows {
            values.extend_from_slice(row);
        }
    }
    let missing = values
        .iter()
        .map(|v| v.is_nan().then_some(MissingReason::Missing))
        .collect::<Vec<_>>();

    let core = PanelCore::try_new(fields.len(), dates, instruments.clone(), values, missing)
        .expect("canonical PanelCore");

    let mut registry = DatasetRegistry::new();
    let mut lineages = Vec::with_capacity(instrument_count);
    for (offset, instrument) in instruments.iter().enumerate() {
        let descriptor = DatasetDescriptor {
            name: format!("ast-correctness-fixture-{}", offset + 1),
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
        let dataset = registry.register(descriptor).expect("register dataset");
        lineages.push(PanelInputLineage::new(
            *instrument,
            field_names.clone(),
            DataVersion {
                dataset,
                schema: SchemaVersion { major: 1, minor: 0 },
                fingerprint: format!("ast-correctness-ver-{}", offset + 1),
                created_at: Timestamp::from_micros(1),
                supersedes: None,
            },
        ));
    }

    let civil_date = Date::from_civil(2024, 6, 12).expect("valid fixture date");
    let session = |hour, minute| {
        Timestamp::from_civil_utc(2024, 6, 12, hour, minute, 0, 0).expect("valid CN session")
    };
    let calendar = BoundCalendar::try_new(
        "ast-correctness-calendar".to_string(),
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
    .expect("valid calendar");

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
    .expect("valid PanelVersion");
    Panel::try_new(core, Vec::new(), version).expect("valid Panel")
}

fn eval_program_panel(program: &str, panel: &Panel) -> Vec<f64> {
    let reg = OperatorRegistry::platform();
    let checked = parse_checked_program(program, &reg).expect("parse program");
    let engine = EvalEngine::new(&reg);
    let request = PreparedEvalRequest::new(
        FactorId::new(1),
        checked,
        vec![ExprInput::panel(panel.clone())],
        "CN".to_string(),
        None,
        None,
        &reg,
    )
    .expect("prepare request");
    let out = engine.evaluate_batch(&request).expect("eval program");
    out.values().to_vec()
}

fn eval_partition_panel(program: &str, panel: &Panel) -> Vec<f64> {
    let reg = OperatorRegistry::platform();
    let checked = parse_checked_program(program, &reg).expect("parse program");
    let partition = ScalarPartition::new(&checked, &reg, 1, false).expect("build ScalarPartition");
    let engine = EvalEngine::new(&reg);
    let request = PreparedEvalRequest::new(
        FactorId::new(2),
        checked,
        vec![ExprInput::panel(panel.clone())],
        "CN".to_string(),
        None,
        None,
        &reg,
    )
    .expect("prepare partition request");
    let out = engine
        .evaluate_partitioned(&request, &partition)
        .expect("partition eval");
    out.values().to_vec()
}

fn assert_vec_eq_nan(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (idx, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        if a.is_nan() && e.is_nan() {
            continue;
        }
        assert!(
            (a - e).abs() <= 1e-12,
            "mismatch at index {idx}: actual={a:?} vs expected={e:?}"
        );
    }
}

#[test]
fn p0_1_frequency_prefix_normalization_and_canonicalization() {
    let reg = OperatorRegistry::platform();

    // Case-insensitive frequency prefix normalizes to lowercase while preserving field name case.
    for (raw, expected_col, expected_freq) in [
        ("1D:Close", "1d:Close", Frequency::D1),
        ("1d:Close", "1d:Close", Frequency::D1),
        ("1M:Vol", "1m:Vol", Frequency::M1),
        ("5M:vol", "5m:vol", Frequency::M5),
        ("15M:vol", "15m:vol", Frequency::M15),
        ("30M:vol", "30m:vol", Frequency::M30),
        ("1H:Open", "1h:Open", Frequency::H1),
        ("8H:Open", "8h:Open", Frequency::H8),
        ("1W:High", "1w:High", Frequency::W1),
        ("1MN:Rev", "1mn:Rev", Frequency::MN1),
        ("1Q:NetProfit", "1q:NetProfit", Frequency::Q1),
    ] {
        let checked = parse_checked_expression(raw, &reg)
            .unwrap_or_else(|e| panic!("failed to parse {raw}: {e:?}"));
        assert_eq!(
            checked.normalized(),
            &Expr::Column(expected_col.to_string())
        );
        assert_eq!(checked.canonical(), format!("col({expected_col})"));
        assert_eq!(checked.root_frequency(), expected_freq);
        assert_eq!(checked.referenced_fields(), &[FieldName::new(expected_col)]);
    }

    // Bare column, lowercase prefix, uppercase prefix, and direct check_expr all align.
    let parsed_bare = parse_checked_expression("close", &reg).expect("bare");
    let parsed_lower = parse_checked_expression("1d:close", &reg).expect("lower");
    let parsed_upper = parse_checked_expression("1D:close", &reg).expect("upper");

    let built_bare = reg
        .check_expr(Expr::Column("close".to_string()))
        .expect("check bare");
    let built_upper = reg
        .check_expr(Expr::Column("1D:close".to_string()))
        .expect("check upper");

    for other in [&parsed_lower, &parsed_upper, &built_bare, &built_upper] {
        assert_eq!(parsed_bare.canonical(), other.canonical());
        assert_eq!(parsed_bare.key(), other.key());
        assert_eq!(parsed_bare.referenced_fields(), other.referenced_fields());
    }
    assert_eq!(parsed_bare.canonical(), "col(1d:close)");
    assert_eq!(
        parsed_bare.referenced_fields(),
        &[FieldName::new("1d:close")]
    );

    // Historical v1 canonicalization preserves bare `col(close)` while v2 emits `col(1d:close)`.
    let raw_bare = Expr::Column("close".to_string());
    assert_eq!(
        raw_bare
            .canonical_for_version("expr-canonical-v1")
            .expect("v1"),
        "col(close)"
    );
    assert_eq!(
        raw_bare
            .canonical_for_version("expr-canonical-v2")
            .expect("v2"),
        "col(1d:close)"
    );
    let raw_upper = Expr::Column("1D:Close".to_string());
    assert_eq!(
        raw_upper
            .canonical_for_version("expr-canonical-v1")
            .expect("v1"),
        "col(1d:Close)"
    );
    assert_eq!(
        raw_upper
            .canonical_for_version("expr-canonical-v2")
            .expect("v2"),
        "col(1d:Close)"
    );

    // GroupBy field + Column do not duplicate referenced_fields; duplicate group_by keys rejected.
    let gb = parse_checked_expression("group_by(1d:industry, industry)", &reg).expect("gb");
    assert_eq!(gb.referenced_fields(), &[FieldName::new("1d:industry")]);
    assert!(matches!(
        parse_checked_expression("group_by(1d:close, industry, 1d:industry)", &reg),
        Err(FactorError::ContractViolation { .. })
    ));

    // VectorInput remains unprefixed in both inputs() and referenced_fields().
    let vec_expr = parse_checked_expression("vec_std(vec(book_l1))", &reg).expect("vec");
    assert_eq!(
        vec_expr.normalized().inputs(),
        vec![FieldName::new("book_l1")]
    );
    assert_eq!(vec_expr.referenced_fields(), &[FieldName::new("book_l1")]);

    // End-to-end evaluation parity on uppercase frequency prefix.
    let panel = make_panel(vec![("close", vec![vec![10.0, 20.0], vec![30.0, 40.0]])]);
    let upper_vals = eval_program_panel("1D:close + 1", &panel);
    let lower_vals = eval_program_panel("1d:close + 1", &panel);
    assert_vec_eq_nan(&upper_vals, &lower_vals);
    assert_vec_eq_nan(&upper_vals, &[11.0, 21.0, 31.0, 41.0]);
}

#[test]
fn p0_2_diamond_dag_parameter_memoization() {
    let reg = OperatorRegistry::platform();

    let mut lines = vec!["a0 = 1".to_string()];
    for i in 1..=50 {
        lines.push(format!("a{i} = a{} + a{}", i - 1, i - 1));
    }
    let ema_program = format!("{}; ts_ema_var(1d:close, a50 / a50)", lines.join("; "));
    let mean_program = format!("{}; ts_mean(1d:close, a50 / a50 + 2)", lines.join("; "));

    let started = Instant::now();
    let checked_ema = parse_checked_program(&ema_program, &reg).expect("diamond ema checks");
    let checked_mean = parse_checked_program(&mean_program, &reg).expect("diamond mean checks");
    assert!(
        started.elapsed().as_secs() < 2,
        "diamond DAG check took too long: {:?}",
        started.elapsed()
    );
    assert_eq!(checked_ema.root_frequency(), Frequency::D1);
    assert_eq!(checked_mean.root_frequency(), Frequency::D1);

    let panel = make_panel(vec![(
        "close",
        vec![
            vec![10.0, 100.0],
            vec![20.0, 110.0],
            vec![30.0, 120.0],
            vec![40.0, 130.0],
            vec![50.0, 140.0],
        ],
    )]);

    let eval_start = Instant::now();
    let ema_actual = eval_program_panel(&ema_program, &panel);
    let ema_expected = eval_program_panel("ts_ema_var(1d:close, 1.0)", &panel);
    assert_vec_eq_nan(&ema_actual, &ema_expected);

    let mean_actual = eval_program_panel(&mean_program, &panel);
    let mean_part = eval_partition_panel(&mean_program, &panel);
    let mean_expected = eval_program_panel("ts_mean(1d:close, 3)", &panel);
    assert_vec_eq_nan(&mean_actual, &mean_expected);
    assert_vec_eq_nan(&mean_part, &mean_expected);
    assert!(
        eval_start.elapsed().as_secs() < 2,
        "diamond DAG eval took too long: {:?}",
        eval_start.elapsed()
    );
}

#[test]
fn p1_3_lexer_newline_continuation_vs_unary_minus() {
    let reg = OperatorRegistry::platform();
    let panel = make_panel(vec![
        ("close", vec![vec![10.0, 20.0], vec![30.0, 40.0]]),
        ("open", vec![vec![1.0, 2.0], vec![3.0, 4.0]]),
    ]);

    // Leading `-x`, `-1d:open`, `-1 * x`, `-(open + x)` on a new line start a new statement.
    let neg_x = parse_checked_program("x = 1d:close\n-x", &reg).expect("neg x");
    assert_eq!(neg_x.canonical(), "let(%1,col(1d:close),neg(ref(%1)))");
    assert_vec_eq_nan(
        &eval_program_panel("x = 1d:close\n-x", &panel),
        &[-10.0, -20.0, -30.0, -40.0],
    );

    let neg_open = parse_checked_program("x = 1d:close\n-1d:open", &reg).expect("neg open");
    assert_eq!(
        neg_open.canonical(),
        "let(%1,col(1d:close),neg(col(1d:open)))"
    );
    assert_vec_eq_nan(
        &eval_program_panel("x = 1d:close\n-1d:open", &panel),
        &[-1.0, -2.0, -3.0, -4.0],
    );

    let neg_mul = parse_checked_program("x = 1d:close\n-1 * x", &reg).expect("neg mul");
    assert_eq!(
        neg_mul.canonical(),
        "let(%1,col(1d:close),mul(neg(lit(1)),ref(%1)))"
    );
    assert_vec_eq_nan(
        &eval_program_panel("x = 1d:close\n-1 * x", &panel),
        &[-10.0, -20.0, -30.0, -40.0],
    );

    let neg_group = parse_checked_program("x = 1d:close\n-(1d:open + x)", &reg).expect("neg group");
    assert_eq!(
        neg_group.canonical(),
        "let(%1,col(1d:close),neg(add(col(1d:open),ref(%1))))"
    );
    assert_vec_eq_nan(
        &eval_program_panel("x = 1d:close\n-(1d:open + x)", &panel),
        &[-11.0, -22.0, -33.0, -44.0],
    );

    // Binary `- ` (with space/tab after `-`), other leading infix ops, and trailing ops continue.
    let cont_sub = parse_checked_program("result = 1d:close * 100\n - 20", &reg).expect("cont sub");
    assert!(cont_sub.canonical().contains("sub("));
    assert_vec_eq_nan(
        &eval_program_panel("result = 1d:close * 100\n - 20", &panel),
        &[980.0, 1980.0, 2980.0, 3980.0],
    );

    let cont_div = parse_checked_program("result = 1d:close * 100\n / 20", &reg).expect("cont div");
    assert!(cont_div.canonical().contains("div("));

    for (src, expected_op) in [
        ("x = 1d:close +\n 1d:open", "add("),
        ("x = 1d:close -\n 1d:open", "sub("),
        ("x =\n 1d:close", "col(1d:close)"),
        ("(1d:close\n-1d:open)", "sub("),
    ] {
        let checked = parse_checked_program(src, &reg)
            .unwrap_or_else(|e| panic!("expected continuation for `{src}`: {e:?}"));
        assert!(
            checked.canonical().contains(expected_op),
            "canonical `{}` did not contain `{expected_op}`",
            checked.canonical()
        );
    }
}

#[test]
fn p1_4_cs_neutralize_bracket_list_no_silent_rewrite() {
    let reg = OperatorRegistry::platform();

    // cs_neutralize does not accept min_obs after [...] and must NOT silently rewrite to cs_regresi_min.
    let err = parse_checked_expression("cs_neutralize(1d:close, [1d:open, 1d:high], 5)", &reg)
        .expect_err("cs_neutralize must reject min_obs");
    assert!(
        matches!(err, FactorError::Parse { ref source } if source.contains("cs_neutralize") && source.contains("min_obs")),
        "unexpected error: {err:?}"
    );

    // Empty bracket list error names the actual operator.
    let empty_err = parse_checked_expression("cs_neutralize(1d:close, [])", &reg)
        .expect_err("empty covariate list must fail");
    assert!(
        matches!(empty_err, FactorError::Parse { ref source } if source.contains("cs_neutralize")),
        "unexpected error: {empty_err:?}"
    );

    // cs_neutralize without min_obs works normally.
    let ok_neu = parse_checked_expression("cs_neutralize(1d:close, [1d:open, 1d:high])", &reg)
        .expect("cs_neutralize with covariate list");
    assert!(ok_neu.canonical().starts_with("cs_neutralize("));

    // cs_regresi with min_obs resolves cs_regresi_min via registry.
    let ok_reg = parse_checked_expression("cs_regresi(1d:close, [1d:open, 1d:high], 5)", &reg)
        .expect("cs_regresi with min_obs");
    assert!(ok_reg.canonical().starts_with("cs_regresi_min("));
}

#[test]
fn p1_5_statement_separator_required_after_bindings() {
    let reg = OperatorRegistry::platform();

    for bad in [
        "a = 1 b = 2; a + b",
        "a = 1 a + 2",
        "a = 1d:close (1d:open)",
    ] {
        let err = parse_checked_program(bad, &reg)
            .expect_err(&format!("expected parse error for `{bad}`"));
        assert!(
            matches!(err, FactorError::Parse { .. }),
            "expected Parse error for `{bad}`, got {err:?}"
        );
    }

    for good in ["a = 1; b = 2; a + b", "a = 1\nb = 2\na + b", "a = 1"] {
        parse_checked_program(good, &reg)
            .unwrap_or_else(|e| panic!("expected valid program `{good}`: {e:?}"));
    }
}

#[test]
fn p1_6_output_freq_aligned_with_checked_root_frequency() {
    let reg = OperatorRegistry::platform();

    for (src, expected) in [
        ("1q:net_profit + 1", Frequency::Q1),
        ("ts_mean(1q:net_profit, 4)", Frequency::Q1),
        ("ts_mean(1w:close, 4)", Frequency::W1),
        ("if(1, 1q:a, 1q:b)", Frequency::Q1),
        ("1 + 2", Frequency::D1),
        ("1m:close + 1d:close", Frequency::M1),
        ("1h:close + 8h:close", Frequency::H1),
        ("8h:close + 1d:close", Frequency::H8),
        ("align(1q:a, asof_prev_quarter_v1, 1d)", Frequency::D1),
        ("1d:close + 1", Frequency::D1),
    ] {
        let checked =
            parse_checked_expression(src, &reg).unwrap_or_else(|e| panic!("failed `{src}`: {e:?}"));
        assert_eq!(
            checked.root_frequency(),
            expected,
            "root_frequency for `{src}`"
        );
        assert_eq!(
            checked.normalized().output_freq(),
            checked.root_frequency(),
            "output_freq mismatch for `{src}`"
        );
    }
}

#[test]
fn p1_7_parameter_evaluation_aligned_across_checked_eval_and_partition() {
    let reg = OperatorRegistry::platform();

    // Reject fractional or out-of-range parameters at construction time.
    for invalid in [
        "eq_str(1d:sym, 1.5)",
        "in_str(1d:sym, 1.5)",
        "startswith(1d:sym, 1.5)",
        "endswith(1d:sym, 1.5)",
        "contains_str(1d:sym, 1.5)",
        "eq_str(1d:sym, 1e20)",
        "str_slice(1d:sym, 1.5, 2)",
        "str_slice(1d:sym, 0, 2.5)",
        "str_slice(1d:sym, -1, 2)",
        "str_slice(1d:sym, 1e20, 2)",
    ] {
        let err = parse_checked_expression(invalid, &reg)
            .expect_err(&format!("expected ContractViolation for `{invalid}`"));
        assert!(
            matches!(err, FactorError::ContractViolation { .. }),
            "expected ContractViolation for `{invalid}`, got {err:?}"
        );
    }

    // Constant-arithmetic windows evaluate identically in EvalEngine and ScalarPartition.
    let h_abc = stable_category_hash_i64("ABC") as f64;
    let h_xyz = stable_category_hash_i64("XYZ") as f64;
    let panel = make_panel(vec![
        (
            "close",
            vec![
                vec![10.0, 100.0],
                vec![20.0, 110.0],
                vec![30.0, 120.0],
                vec![40.0, 130.0],
                vec![50.0, 140.0],
                vec![60.0, 150.0],
            ],
        ),
        (
            "sym",
            vec![
                vec![h_abc, h_xyz],
                vec![h_abc, h_xyz],
                vec![h_abc, h_xyz],
                vec![h_abc, h_xyz],
                vec![h_abc, h_xyz],
                vec![h_abc, h_xyz],
            ],
        ),
    ]);

    for (arith, literal) in [
        ("ts_mean(1d:close, 2 + 3)", "ts_mean(1d:close, 5)"),
        ("ts_delay(1d:close, 10 / 2)", "ts_delay(1d:close, 5)"),
        ("ts_std(1d:close, 2 * 2, 1 + 1)", "ts_std(1d:close, 4, 2)"),
        ("str_slice(1d:sym, 1 + 0, 1 + 1)", "str_slice(1d:sym, 1, 2)"),
    ] {
        let eval_arith = eval_program_panel(arith, &panel);
        let eval_lit = eval_program_panel(literal, &panel);
        let part_arith = eval_partition_panel(arith, &panel);
        assert_vec_eq_nan(&eval_arith, &eval_lit);
        assert_vec_eq_nan(&part_arith, &eval_lit);
    }

    // Verify str_slice result matches expected hash of "BC" and "YZ".
    let sliced = eval_program_panel("str_slice(1d:sym, 1 + 0, 1 + 1)", &panel);
    let h_bc = stable_category_hash_i64("BC") as f64;
    let h_yz = stable_category_hash_i64("YZ") as f64;
    assert_vec_eq_nan(&sliced[0..2], &[h_bc, h_yz]);

    // Verify eq_str / in_str / startswith / endswith / contains_str with string literals.
    assert_vec_eq_nan(
        &eval_program_panel("eq_str(1d:sym, \"ABC\")", &panel)[0..2],
        &[1.0, 0.0],
    );
    assert_vec_eq_nan(
        &eval_program_panel("in_str(1d:sym, \"ABC\", \"DEF\")", &panel)[0..2],
        &[1.0, 0.0],
    );
    assert_vec_eq_nan(
        &eval_program_panel("startswith(1d:sym, \"AB\")", &panel)[0..2],
        &[1.0, 0.0],
    );
    assert_vec_eq_nan(
        &eval_program_panel("endswith(1d:sym, \"YZ\")", &panel)[0..2],
        &[0.0, 1.0],
    );
    assert_vec_eq_nan(
        &eval_program_panel("contains_str(1d:sym, \"B\")", &panel)[0..2],
        &[1.0, 0.0],
    );

    // Verify max_ts_window sees evaluated constant arithmetic (via estimate_memory).
    let engine = EvalEngine::new(&reg);
    let req_arith = PreparedEvalRequest::new(
        FactorId::new(10),
        parse_checked_expression("ts_mean(1d:close, 2 + 3)", &reg).expect("arith"),
        vec![ExprInput::panel(panel.clone())],
        "CN".to_string(),
        None,
        None,
        &reg,
    )
    .expect("req arith");
    let req_lit = PreparedEvalRequest::new(
        FactorId::new(11),
        parse_checked_expression("ts_mean(1d:close, 5)", &reg).expect("lit"),
        vec![ExprInput::panel(panel.clone())],
        "CN".to_string(),
        None,
        None,
        &reg,
    )
    .expect("req lit");
    let req_small = PreparedEvalRequest::new(
        FactorId::new(12),
        parse_checked_expression("ts_mean(1d:close, 2)", &reg).expect("small"),
        vec![ExprInput::panel(panel)],
        "CN".to_string(),
        None,
        None,
        &reg,
    )
    .expect("req small");
    let mem_arith = engine.estimate_memory(&req_arith).expect("mem arith");
    let mem_lit = engine.estimate_memory(&req_lit).expect("mem lit");
    let mem_small = engine.estimate_memory(&req_small).expect("mem small");
    assert!(mem_arith > mem_small);
    // Difference between req_arith and req_lit is only the extra binary node in live slots (if any)
    // while rolling scratch for window=5 is identical and larger than window=2.
    assert!(mem_lit > mem_small);
}

#[test]
fn p2_8_boolean_null_literals_reserved_bindings_and_scope_call_shadowing() {
    let reg = OperatorRegistry::platform();

    assert_eq!(
        parse_checked_expression("true", &reg)
            .expect("true")
            .normalized(),
        &Expr::Literal(Literal::Boolean(true))
    );
    assert_eq!(
        parse_checked_expression("false", &reg)
            .expect("false")
            .normalized(),
        &Expr::Literal(Literal::Boolean(false))
    );
    for null_src in ["null", "nan", "NaN"] {
        assert_eq!(
            parse_checked_expression(null_src, &reg)
                .expect(null_src)
                .normalized(),
            &Expr::Literal(Literal::Null)
        );
    }

    let panel = make_panel(vec![
        ("close", vec![vec![10.0, -20.0]]),
        ("open", vec![vec![-5.0, 7.0]]),
    ]);
    assert_vec_eq_nan(
        &eval_program_panel("if(true, 1d:close, 1d:open)", &panel),
        &[10.0, -20.0],
    );
    assert_vec_eq_nan(
        &eval_program_panel("if(false, 1d:close, 1d:open)", &panel),
        &[-5.0, 7.0],
    );
    assert_vec_eq_nan(&eval_program_panel("isnan(null)", &panel), &[1.0, 1.0]);

    // Unified reserved binding names rejected by both parser and ExprBuilder.
    let reserved = [
        "align",
        "group_by",
        "vec",
        "if",
        "not",
        "true",
        "false",
        "null",
        "nan",
        "NaN",
        "in_universe",
        "vec_std",
        "vec_mean",
        "vec_sum",
        "vec_min",
        "vec_max",
        "vec_count",
        "vec_index",
    ];
    for name in reserved {
        let program = format!("{name} = 1; 2");
        assert!(
            matches!(
                parse_checked_program(&program, &reg),
                Err(FactorError::Parse { .. })
            ),
            "parser should reject reserved binding `{name}`"
        );
        let let_expr = Expr::Let {
            name: name.to_string(),
            binding: Arc::new(Expr::Literal(Literal::Integer(1))),
            body: Arc::new(Expr::Literal(Literal::Integer(2))),
        };
        assert!(
            matches!(reg.check_expr(let_expr), Err(FactorError::Parse { .. })),
            "check_expr should reject reserved binding `{name}`"
        );
    }

    // Scope variable does not shadow a registered function call, while bare reference still resolves.
    assert_vec_eq_nan(
        &eval_program_panel("abs = 1d:close; abs(1d:open)", &panel),
        &[5.0, 7.0],
    );
    let rank_prog = parse_checked_program("rank = cs_rank(1d:close); rank", &reg).expect("rank");
    assert_eq!(
        rank_prog.canonical(),
        "let(%1,cs_rank(col(1d:close)),ref(%1))"
    );
}

#[test]
fn p2_9_not_call_vs_prefix_precedence() {
    let reg = OperatorRegistry::platform();

    let call_pow = parse_checked_expression("not(1d:close) ^ 2", &reg).expect("not(x) ^ 2");
    assert_eq!(call_pow.canonical(), "pow(not(col(1d:close)),lit(2))");

    let prefix_pow = parse_checked_expression("not 1d:close ^ 2", &reg).expect("not x ^ 2");
    assert_eq!(prefix_pow.canonical(), "not(pow(col(1d:close),lit(2)))");

    let call_plain = parse_checked_expression("not(1d:close)", &reg).expect("not(x)");
    let prefix_plain = parse_checked_expression("not 1d:close", &reg).expect("not x");
    assert_eq!(call_plain.canonical(), prefix_plain.canonical());

    assert!(matches!(
        parse_checked_expression("not(1d:close, 1d:open)", &reg),
        Err(FactorError::ContractViolation { .. })
    ));
    assert!(matches!(
        parse_checked_expression("not()", &reg),
        Err(FactorError::ContractViolation { .. })
    ));

    let panel = make_panel(vec![("close", vec![vec![0.0, 2.0]])]);
    assert_vec_eq_nan(
        &eval_program_panel("not(1d:close) ^ 2", &panel),
        &[1.0, 0.0],
    );
    assert_vec_eq_nan(&eval_program_panel("not 1d:close ^ 2", &panel), &[1.0, 0.0]);
    // With exponent 0: (not(2.0))^0 = 0^0 = 1.0, whereas not(2.0^0) = not(1.0) = 0.0.
    assert_vec_eq_nan(
        &eval_program_panel("not(1d:close) ^ 0", &panel),
        &[1.0, 1.0],
    );
    assert_vec_eq_nan(&eval_program_panel("not 1d:close ^ 0", &panel), &[0.0, 0.0]);
}

#[test]
fn p2_10_zero_folding_arc_sharing_symmetry() {
    let reg = OperatorRegistry::platform();

    for program in ["z = 0; -z", "z = 0.0; -z", "z = 0.0; neg(z)"] {
        let checked = parse_checked_program(program, &reg)
            .unwrap_or_else(|e| panic!("failed `{program}`: {e:?}"));
        assert_eq!(
            checked.canonical(),
            "let(%1,lit(0),ref(%1))",
            "canonical for `{program}`"
        );
        let Expr::Let { binding, body, .. } = checked.normalized() else {
            panic!("expected Let for `{program}`");
        };
        assert!(
            Arc::ptr_eq(binding, body),
            "expected Arc::ptr_eq sharing for `{program}`"
        );
    }

    let neg_zero = parse_checked_expression("-0.0", &reg).expect("-0.0");
    let neg_call_zero = parse_checked_expression("neg(0.0)", &reg).expect("neg(0.0)");
    assert_eq!(neg_zero.structural().unique_nodes(), 1);
    assert_eq!(neg_call_zero.structural().unique_nodes(), 1);
    assert_eq!(neg_zero.canonical(), "lit(0)");
    assert_eq!(neg_call_zero.canonical(), "lit(0)");
}

#[test]
fn p2_11_and_p3_polish() {
    let reg = OperatorRegistry::platform();

    // ns.in_universe trims and rejects empty/whitespace names.
    let ns_univ = parse_checked_expression("ns.in_universe(\"  hs300  \")", &reg).expect("ns univ");
    assert_eq!(
        ns_univ.normalized(),
        &Expr::Column("1d:__fa_univ__ns__hs300".to_string())
    );
    for bad_univ in [
        "ns.in_universe(\"\")",
        "ns.in_universe(\"   \")",
        "in_universe(\"   \")",
    ] {
        assert!(
            matches!(
                parse_checked_expression(bad_univ, &reg),
                Err(FactorError::Parse { .. })
            ),
            "expected Parse error for `{bad_univ}`"
        );
    }

    // group_by accepts frequency-prefixed fields and normalizes prefix case.
    let gb_lower = parse_checked_expression("group_by(1d:close, 1d:industry)", &reg).expect("gb1");
    let gb_upper = parse_checked_expression("group_by(1d:close, 1D:industry)", &reg).expect("gb2");
    assert_eq!(gb_lower.normalized(), gb_upper.normalized());
    assert_eq!(
        gb_lower.referenced_fields(),
        &[FieldName::new("1d:close"), FieldName::new("1d:industry")]
    );
    assert!(matches!(
        parse_checked_expression("group_by(1d:close, 2d:industry)", &reg),
        Err(FactorError::Parse { .. })
    ));

    // Parser rejects binding colliding with GroupBy field key.
    for colliding in [
        "industry = 1d:close; group_by(industry, industry)",
        "industry = 1d:close; group_by(industry, 1d:industry)",
    ] {
        assert!(
            matches!(
                parse_checked_program(colliding, &reg),
                Err(FactorError::Parse { .. })
            ),
            "expected collision error for `{colliding}`"
        );
    }

    // check_expr rejects binding colliding with GroupBy field key.
    {
        let c = Arc::new(Expr::Column("1d:close".to_string()));
        let gb = Arc::new(Expr::GroupBy {
            expr: Arc::clone(&c),
            keys: vec![GroupKeyDecl::Field(FieldName::new("1d:industry"))],
        });
        let root = Expr::Let {
            name: "industry".to_string(),
            binding: c,
            body: gb,
        };
        assert!(matches!(
            reg.check_expr(root),
            Err(FactorError::Parse { ref source }) if source.contains("collides with a data field")
        ));
    }

    // check_expr catches pre-completed Let binding bypass:
    // `let x = 1d:y + 1 in let y = 1d:close in x + y`.
    {
        let x_val = Arc::new(Expr::Binary {
            left: Arc::new(Expr::Column("1d:y".to_string())),
            op: "add".to_string(),
            right: Arc::new(Expr::Literal(Literal::Integer(1))),
        });
        let y_val = Arc::new(Expr::Column("1d:close".to_string()));
        let sum = Arc::new(Expr::Binary {
            left: Arc::clone(&x_val),
            op: "add".to_string(),
            right: Arc::clone(&y_val),
        });
        let inner = Arc::new(Expr::Let {
            name: "y".to_string(),
            binding: y_val,
            body: sum,
        });
        let outer = Expr::Let {
            name: "x".to_string(),
            binding: x_val,
            body: inner,
        };
        assert!(matches!(
            reg.check_expr(outer),
            Err(FactorError::Parse { ref source }) if source.contains("collides with a data field")
        ));
    }

    // Disjoint sibling Let scopes and shadowing still succeed in check_expr.
    {
        let a = Arc::new(Expr::Column("1d:a".to_string()));
        let l1 = Arc::new(Expr::Let {
            name: "local".to_string(),
            binding: Arc::clone(&a),
            body: a,
        });
        let col_b = Arc::new(Expr::Column("1d:b".to_string()));
        let l2 = Arc::new(Expr::Let {
            name: "local".to_string(),
            binding: Arc::clone(&col_b),
            body: col_b,
        });
        let root = Expr::Binary {
            left: l1,
            op: "add".to_string(),
            right: l2,
        };
        reg.check_expr(root)
            .expect("disjoint sibling Let scopes pass");
    }
    {
        let one = Arc::new(Expr::Literal(Literal::Integer(1)));
        let two = Arc::new(Expr::Literal(Literal::Integer(2)));
        let inner = Arc::new(Expr::Let {
            name: "x".to_string(),
            binding: Arc::clone(&two),
            body: two,
        });
        let outer = Expr::Let {
            name: "x".to_string(),
            binding: one,
            body: inner,
        };
        reg.check_expr(outer).expect("shadowed Let passes");
    }

    // parse_checked_expression skips leading newlines, and still rejects bindings after newlines.
    let leading_nl =
        parse_checked_expression("\n\n  1d:close + 1", &reg).expect("leading newlines ok");
    assert_eq!(leading_nl.canonical(), "add(col(1d:close),lit(1))");
    assert!(matches!(
        parse_checked_expression("\n  x = 1", &reg),
        Err(FactorError::Parse { .. })
    ));

    // Lexer string escapes map \n, \t, \r, \\, \", \'.
    for (src_lit, rust_str) in [
        (r#""a\nb""#, "a\nb"),
        (r#""a\tb""#, "a\tb"),
        (r#""a\rb""#, "a\rb"),
        (r#""a\\b""#, "a\\b"),
        (r#""a\"b""#, "a\"b"),
        (r#"'a\'b'"#, "a'b"),
    ] {
        let checked = parse_checked_expression(src_lit, &reg)
            .unwrap_or_else(|e| panic!("failed string literal `{src_lit}`: {e:?}"));
        assert_eq!(
            checked.normalized(),
            &Expr::Literal(Literal::Integer(stable_category_hash_i64(rust_str))),
            "escape mismatch for `{src_lit}`"
        );
    }

    // vec_index accepts parenthesized non-negative integer literals.
    let vi_plain = parse_checked_expression("vec_index(vec(book), 0)", &reg).expect("vi plain");
    let vi_paren = parse_checked_expression("vec_index(vec(book), (0))", &reg).expect("vi paren");
    let vi_double =
        parse_checked_expression("vec_index(vec(book), ((2)))", &reg).expect("vi double");
    assert_eq!(vi_plain.normalized(), vi_paren.normalized());
    assert_eq!(vi_double.canonical(), "vec_index(vec(book),2)");
    assert!(matches!(
        parse_checked_expression("vec_index(vec(book), (0)", &reg),
        Err(FactorError::Parse { .. })
    ));
    assert!(matches!(
        parse_checked_expression("vec_index(vec(book), (-1))", &reg),
        Err(FactorError::Parse { .. })
    ));

    // Align with valid rule still parses and validates cleanly.
    let checked_aligned = reg
        .check_expr(Expr::Align {
            expr: Arc::new(Expr::Column("1Q:net_profit".to_string())),
            target: Frequency::D1,
            rule: ResampleRule::AsofPrevQuarterV1,
        })
        .expect("check aligned");
    assert_eq!(checked_aligned.root_frequency(), Frequency::D1);
    assert_eq!(
        checked_aligned.referenced_fields(),
        &[FieldName::new("1q:net_profit")]
    );
}

#[test]
fn adversarial_review_regression_checks() {
    let reg = OperatorRegistry::platform();

    // 1. Exact i64 parameter arithmetic parity between checked.rs and eval.rs:
    // (2^53 + 1 - 2^53) / 2 == 0.5 (median), NOT 0.0 (minimum) from premature leaf f64 cast.
    let panel = make_panel(vec![("close", vec![vec![10.0, 20.0, 30.0, 40.0, 50.0]])]);
    let q_exact = eval_program_panel(
        "cs_quantile(1d:close, (9007199254740993 - 9007199254740992) / 2)",
        &panel,
    );
    let q_half = eval_program_panel("cs_quantile(1d:close, 0.5)", &panel);
    assert_vec_eq_nan(&q_exact, &q_half);
    assert!(
        (q_exact[0] - 30.0).abs() < 1e-12,
        "expected median 30.0, got {}",
        q_exact[0]
    );

    // 2. GroupBy field-key canonicalization across bare, lowercase, uppercase, and check_expr.
    let gb_bare = parse_checked_expression("group_by(1d:close, industry)", &reg).expect("gb_bare");
    let gb_low = parse_checked_expression("group_by(1d:close, 1d:industry)", &reg).expect("gb_low");
    let gb_up = parse_checked_expression("group_by(1d:close, 1D:industry)", &reg).expect("gb_up");
    let gb_built = reg
        .check_expr(Expr::GroupBy {
            expr: Arc::new(Expr::Column("1D:close".to_string())),
            keys: vec![GroupKeyDecl::Field(FieldName::new("1D:industry"))],
        })
        .expect("gb_built");
    for candidate in [&gb_bare, &gb_low, &gb_up, &gb_built] {
        assert_eq!(
            candidate.canonical(),
            "group_by([1d:industry],col(1d:close))"
        );
        assert_eq!(candidate.key(), gb_low.key());
    }
    // Historical v1 replay still preserves bare GroupBy field form.
    assert_eq!(
        gb_bare
            .normalized()
            .canonical_for_version("expr-canonical-v1")
            .expect("v1"),
        "group_by([industry],col(1d:close))"
    );

    // 3. Wide distinct-field expression chain does not trigger O(N*F) blowup in check_expression.
    let wide = (0..1000)
        .map(|i| format!("f{i:04}"))
        .collect::<Vec<_>>()
        .join(" + ");
    let start = Instant::now();
    let checked_wide = parse_checked_expression(&wide, &reg).expect("wide chain");
    assert_eq!(checked_wide.referenced_fields().len(), 1000);
    assert!(
        start.elapsed().as_secs_f64() < 2.0,
        "wide field chain check took too long: {:?}",
        start.elapsed()
    );
}
