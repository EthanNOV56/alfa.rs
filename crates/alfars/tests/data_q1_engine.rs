//! P2 Q1 engine structural anchors (public surface).
//!
//! P2 makes a pure-1q factor executable through `FactorRun`. The behavioral
//! anchors — the panel-bound evaluator leaf gate, the Q1 factor-value record
//! format 3 / lag 0 projection, and the real-panel `FactorRun` E2E — live in
//! in-module tests because the Lab station and its Data carriers are
//! crate-private. This file pins the public structural surface that P2 relies
//! on: the exact booked expression checks as pure Q1, and the `1q` wire label
//! is the one the stable panel/record carriers use.

use alfars::data::{CanonicalFieldCatalog, catalog_frequency_label, frequency_from_catalog_label};
use alfars::expr::{FactorError, OperatorRegistry, ValueType, parse_checked_expression};
use alfars::temporal::Frequency;

const BOOK_LEVERAGE: &str = "1q:total_assets / 1q:total_hldr_eqy_exc_min_int";

#[test]
fn cr201_q1_engine_expression_and_wire_frequency_surface() {
    let operators = OperatorRegistry::platform();
    let expression = parse_checked_expression(BOOK_LEVERAGE, &operators)
        .expect("the P2 E2E book-leverage expression checks");
    assert_eq!(expression.root_frequency(), Frequency::Q1);
    assert_eq!(expression.root_type(), ValueType::Scalar);

    // The Q1 wire vocabulary is exactly the canonical catalog label; the
    // stable PanelVersion/FactorValueRecord carriers compare against this
    // function rather than a literal.
    assert_eq!(frequency_from_catalog_label("1q"), Some(Frequency::Q1));
    assert_eq!(catalog_frequency_label(Frequency::Q1), "1q");
    // D1 stays byte-identical: the same label a pre-record carries.
    assert_eq!(frequency_from_catalog_label("1d"), Some(Frequency::D1));
    assert_eq!(catalog_frequency_label(Frequency::D1), "1d");

    // Both raw stock fields behind the E2E are registered 1q fields (no
    // derivation is claimed by the P2 path).
    let catalog = CanonicalFieldCatalog::seed();
    for field in ["total_assets", "total_hldr_eqy_exc_min_int"] {
        let spec = catalog
            .lookup("1q", field)
            .unwrap_or_else(|| panic!("1q:{field} is registered"));
        let name = serde_json::to_value(&spec.name)
            .expect("FieldName serializes")
            .as_str()
            .expect("FieldName serializes as a string")
            .to_owned();
        assert_eq!(name, field);
    }
    assert!(catalog.lookup("1d", "total_assets").is_none());

    // A pure-Q1 expression is Q1 at every non-neutral node; a mixed tree
    // without the declared `align` boundary stays a guardrail.
    assert!(matches!(
        parse_checked_expression("1q:total_assets + 1d:close", &operators),
        Err(FactorError::FrequencyGuardrail {
            from: Frequency::Q1,
            to: Frequency::D1,
        })
    ));
    // Unknown frequency families keep failing closed at the parser.
    for unsupported in ["1y:total_assets", "9q:total_assets"] {
        assert!(matches!(
            parse_checked_expression(unsupported, &operators),
            Err(FactorError::Parse { .. })
        ));
    }
}
