//! Mine-landing bridge (L2-P3; cr-l2-009 A-20).

use super::ast::Expr;
use super::checked::CheckedExpr;
use super::deps::Dependency;
use super::error::FactorError;
use super::eval::FactorValue;
use super::operator::OperatorRegistry;
use super::registry::{
    CheckedFactorContract, CoverageDecl, FactorContract, FactorId, MarketParamsDecl, PremiseDecl,
};
use super::version::{GoldenDiffReport, GoldenViolation};

/// Dual-engine comparison tolerance (internal constant; cr-l2-009 A-20.2).
const MINE_LANDING_TOLERANCE: f64 = 1e-9;

pub struct MineLanding {
    registry: OperatorRegistry,
}

impl MineLanding {
    pub fn new(registry: &OperatorRegistry) -> Self {
        Self {
            registry: registry.clone(),
        }
    }

    /// Checked Mine candidate → checked FactorContract conversion (B75).
    pub fn convert_checked(
        &self,
        expression: &CheckedExpr,
        dependencies: Vec<Dependency>,
    ) -> Result<CheckedFactorContract, FactorError> {
        expression.exact_matches_registry(&self.registry)?;
        let operator_refs = expression
            .operator_construction_closure()
            .iter()
            .map(|entry| entry.operator().clone())
            .collect();
        CheckedFactorContract::check(
            FactorContract {
                id: FactorId::unassigned(),
                expression: expression.normalized().clone(),
                output_freq: expression.root_frequency(),
                market_params: MarketParamsDecl {
                    markets: Vec::new(),
                },
                coverage: CoverageDecl {
                    covered_range: None,
                    min_coverage: 0.0,
                    expected_missing_ratio: 0.0,
                    changes_watch: false,
                },
                premise: PremiseDecl {
                    premises: Vec::new(),
                },
                dependencies,
                cs_pipeline: None,
                operator_refs,
            },
            &self.registry,
        )
    }

    /// Deprecated raw compatibility entry; repository production callers use
    /// `convert_checked` and carry explicit Data/Factor dependencies.
    #[deprecated(note = "use OperatorRegistry::check_expr plus MineLanding::convert_checked")]
    pub fn convert(&self, tree: &Expr) -> Result<FactorContract, FactorError> {
        let checked = self.registry.check_expr(tree.clone())?;
        Ok(self.convert_checked(&checked, Vec::new())?.into_raw())
    }

    /// Dual-engine comparison: mining values vs production values must agree
    /// within tolerance, else `GoldenDrift` (B75, I-23).
    pub fn compare(
        &self,
        contract: &FactorContract,
        mine_values: &FactorValue,
        prod_values: &FactorValue,
    ) -> Result<(), FactorError> {
        let contract_key = contract.expression.key();
        if mine_values.expression.key() != contract_key
            || prod_values.expression.key() != contract_key
        {
            return Err(FactorError::ContractViolation {
                detail: "mine/prod value expression does not match landing contract".to_string(),
            });
        }
        if mine_values.dates() != prod_values.dates()
            || mine_values.instruments() != prod_values.instruments()
            || mine_values.values().len() != prod_values.values().len()
        {
            return Err(FactorError::ContractViolation {
                detail: "mine/prod values misaligned".to_string(),
            });
        }
        let mut max_delta = 0.0f64;
        let mut violations = Vec::new();
        for r in 0..mine_values.dates().len() {
            for i in 0..mine_values.instruments().len() {
                let idx = r * mine_values.instruments().len() + i;
                let delta = match (&mine_values.missing()[idx], &prod_values.missing()[idx]) {
                    (None, None) => (mine_values.values()[idx] - prod_values.values()[idx]).abs(),
                    (Some(left), Some(right)) if left == right => 0.0,
                    _ => f64::INFINITY,
                };
                max_delta = max_delta.max(delta);
                if delta > MINE_LANDING_TOLERANCE && violations.len() < 1000 {
                    violations.push(GoldenViolation {
                        at: mine_values.dates()[r],
                        instrument: mine_values.instruments()[i],
                        delta,
                    });
                }
            }
        }
        let report = GoldenDiffReport {
            matched: max_delta <= MINE_LANDING_TOLERANCE,
            max_delta,
            violations,
            tolerance: MINE_LANDING_TOLERANCE,
        };
        if report.matched {
            Ok(())
        } else {
            Err(FactorError::GoldenDrift { report })
        }
    }
}
