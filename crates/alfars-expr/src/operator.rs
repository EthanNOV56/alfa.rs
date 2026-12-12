//! Operator contracts and registry (expr-surface §1.1 / appendix A; L2-P1).

mod registry_cs;
mod registry_math;
mod registry_ts;
mod spec;

pub use spec::{
    AllMissing, ArgSpec, BoundarySemantics, ConstructionArg, ConstructionArgRole,
    ConstructionDomain, DomainSemantics, EmptyInput, NegativeValue, OperatorCapability,
    OperatorContract, OperatorDep, OperatorDepKind, OperatorDescriptor, OperatorId,
    OperatorRegistry, OperatorSyntax, OperatorVersion, OutputSpec, RankSemantics, RankStability,
    TieRule, ValueDomain, WindowFill, ZeroDivision,
};

impl OperatorRegistry {
    /// Built-in platform registry (expr-surface §1.1 + appendix A §3).
    pub fn platform() -> Self {
        let mut r = Self::empty();
        registry_math::register_elementwise(&mut r);
        registry_ts::register_ts_core(&mut r);
        registry_cs::register_cs_core(&mut r);
        registry_math::register_vector_and_event(&mut r);
        registry_ts::register_ts_rolling_reg(&mut r);
        registry_cs::register_cs_grouped_and_reg(&mut r);
        registry_ts::register_ts_ols_and_ema(&mut r);
        registry_cs::register_cs_transforms_and_group(&mut r);
        registry_ts::register_ts_cond_and_multi_ols(&mut r);
        registry_cs::register_cs_multi_ols(&mut r);
        registry_math::register_tail_and_microstructure(&mut r);
        registry_cs::register_cs_v013(&mut r);
        registry_ts::register_ts_v014(&mut r);
        r
    }
}

#[cfg(test)]
mod tests {
    use crate::ast::ValueType;
    use crate::error::FactorError;

    use super::*;

    #[test]
    fn registry_rejects_canonical_id_colliding_with_existing_alias() {
        let mut registry = OperatorRegistry::platform();
        let mut contract = registry.resolve("abs").unwrap().clone();
        contract.id = OperatorId::from_name_for_tests("+");
        contract.aliases.clear();
        assert!(matches!(
            registry.register(contract),
            Err(FactorError::ContractViolation { detail })
                if detail.contains("existing alias")
        ));
    }

    #[test]
    fn platform_registry_assigns_tilde_only_to_not() {
        let registry = OperatorRegistry::platform();
        assert_eq!(registry.resolve("~").unwrap().id.0, "not");
        assert!(
            registry
                .resolve("neg")
                .unwrap()
                .aliases
                .iter()
                .all(|alias| alias != "~")
        );
    }

    #[test]
    fn platform_power_exponent_is_a_data_operand() {
        let registry = OperatorRegistry::platform();
        let power = registry.resolve("power").unwrap();
        assert_eq!(power.input_schema.len(), 2);
        assert!(!power.input_schema[1].is_parameter);
    }

    #[test]
    fn registry_register_rejects_duplicate_incoming_aliases() {
        let mut registry = OperatorRegistry::platform();
        let mut contract = registry.resolve("abs").unwrap().clone();
        contract.id = OperatorId::from_name_for_tests("new_abs");
        contract.aliases = vec!["same".to_string(), "same".to_string()];
        assert!(matches!(
            registry.register(contract),
            Err(FactorError::ContractViolation { detail })
                if detail.contains("duplicate incoming alias")
        ));
    }

    #[test]
    fn custom_registration_capability_error_is_exact() {
        let mut registry = OperatorRegistry::empty_for_tests();
        let id = "external_formula";
        registry
            .register(OperatorContract {
                id: OperatorId::from_name_for_tests(id),
                aliases: Vec::new(),
                input_schema: vec![ArgSpec {
                    name: "x".to_string(),
                    dtype: ValueType::Scalar,
                    is_parameter: false,
                    optional: false,
                }],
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
            })
            .expect("valid external descriptor");
        assert_eq!(
            registry.descriptor(id).map(OperatorDescriptor::capability),
            Some(&OperatorCapability::DeclaredOnly {
                detail: "operator 'external_formula' is declared-only: external custom operators have no platform executable-kernel token",
            })
        );
    }
}
