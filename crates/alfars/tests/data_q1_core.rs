//! Q1 core verification.

use alfars::expr::{FactorError, OperatorRegistry, ValueType, parse_checked_expression};
use alfars::temporal::Frequency;

#[test]
fn cr201_q1_checked_frequency() {
    let operators = OperatorRegistry::platform();
    let checked =
        parse_checked_expression("abs(ts_delay(1q:equity_parent_q, 4)) + 1e-12", &operators)
            .expect("pure-Q1 expression checks");
    assert_eq!(checked.root_frequency(), Frequency::Q1);
    assert_eq!(checked.root_type(), ValueType::Scalar);

    assert!(matches!(
        parse_checked_expression("1q:equity_parent_q + 1d:close", &operators),
        Err(FactorError::FrequencyGuardrail {
            from: Frequency::Q1,
            to: Frequency::D1,
        })
    ));

    let aligned = parse_checked_expression(
        "align(1q:equity_parent_q, asof_prev_quarter_v1, 1d)",
        &operators,
    )
    .expect("declared Q1 to D1 alignment checks");
    assert_eq!(aligned.root_frequency(), Frequency::D1);

    // §3.8: align wraps the Q1 subexpression; the daily grid then wins.
    let corrected = parse_checked_expression(
        "align(ts_delay(1q:equity_parent_q, 4), asof_prev_quarter_v1, 1d) / 1d:close",
        &operators,
    )
    .expect("aligned Q1 subexpression on the daily grid checks");
    assert_eq!(corrected.root_frequency(), Frequency::D1);

    // Align does not exempt mixed nodes inside its own argument.
    assert!(matches!(
        parse_checked_expression(
            "align(ts_delay(1q:equity_parent_q, 4) / 1d:close, asof_prev_quarter_v1, 1d)",
            &operators,
        ),
        Err(FactorError::FrequencyGuardrail { .. })
    ));

    for target in ["1w", "1mn"] {
        let expression = format!("align(1q:equity_parent_q, asof_prev_quarter_v1, {target})");
        assert!(matches!(
            parse_checked_expression(&expression, &operators),
            Err(FactorError::FrequencyGuardrail { .. })
        ));
    }

    let existing = parse_checked_expression("align(1d:close, down_mean, 1d)", &operators)
        .expect("existing align rule checks");
    assert_eq!(existing.root_frequency(), Frequency::D1);

    for unsupported in ["1y:close", "align(1d:close, asof_prev_quarter_v1, 1y)"] {
        assert!(matches!(
            parse_checked_expression(unsupported, &operators),
            Err(FactorError::Parse { .. })
        ));
    }
}
