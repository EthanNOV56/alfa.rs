//! Constraint assembly surface (L3-P3, cr-l3-008 A-03).

use crate::error::FeasibilityError;
use alfars_core::ids::InstrumentId;
// DEBT-081: opt<->risk cycle — shared constraint/covariance decl types sink per ownership ruling.
use alfars_risk::{ConstraintDecl, ConstraintKind, PortfolioBudget};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConstraintSource {
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub name: String,
    pub declaration: alfars_risk::ConstraintDeclId,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub version: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupConstraint {
    pub name: String,
    pub members: Vec<InstrumentId>,
    pub min_weight: Option<f64>,
    pub max_weight: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FactorExposureConstraint {
    pub name: String,
    pub target: f64,
    pub tolerance: f64,
    pub dimension: alfars_risk::Exposure,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CashBufferConstraint {
    pub cash_floor: f64,
    pub upper_idle: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaintenanceMarginConstraint {
    pub margin_floor: f64,
    pub warning_margin: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SecurityFilter {
    pub rules: Vec<SecurityFilterRule>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SecurityFilterRule {
    ExcludeSt,
    FreezeLimitLocked,
    FreezeSuspended,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizerConstraints {
    pub sources: Vec<ConstraintSource>,
    pub long_only: bool,
    pub market_neutral: bool,
    pub full_investment: bool,
    pub leverage_limit: Option<f64>,
    pub max_assets: Option<usize>,
    pub min_position: Option<f64>,
    pub max_position: Option<f64>,
    pub group_constraints: Vec<GroupConstraint>,
    pub factor_exposure_constraints: Vec<FactorExposureConstraint>,
    pub turnover_limit: Option<f64>,
    pub cash_buffer: Option<CashBufferConstraint>,
    pub maintenance_margin: Option<MaintenanceMarginConstraint>,
}

pub fn assemble(
    declarations: &[ConstraintDecl],
    budget: &PortfolioBudget,
) -> Result<OptimizerConstraints, FeasibilityError> {
    let mut sources = Vec::new();
    let mut long_only = false;
    let market_neutral_default = false;
    let mut market_neutral = market_neutral_default;
    // cr-042 (DEBT-041-3): PortfolioBudget.total == 1.0 => full-investment
    // weight-sum budget (I-04 assembly path no longer off by default).
    let full_investment = (budget.total - 1.0).abs() < 1e-9;
    let mut leverage_limit = budget.leverage_limit;
    let mut turnover_limit = budget.turnover_limit;
    let mut min_position = None;
    let mut max_position = None;
    let mut group_constraints = Vec::new();
    let mut factor_exposure_constraints = Vec::new();
    let mut cash_buffer = None;
    let mut maintenance_margin = None;
    let max_assets = None;
    for d in declarations {
        sources.push(ConstraintSource {
            name: d.name.clone(),
            declaration: d.id,
            version: d.version.clone(),
        });
        match d.kind {
            ConstraintKind::MaxPosition => {
                long_only = true;
                max_position = Some(d.target);
            }
            ConstraintKind::MinPosition => {
                min_position = Some(d.target);
                if d.target < 0.0 {
                    market_neutral = true;
                }
            }
            ConstraintKind::MaxLeverage => leverage_limit = Some(d.target),
            ConstraintKind::MaxTurnover => turnover_limit = Some(d.target),
            ConstraintKind::CashFloor => {
                cash_buffer = Some(CashBufferConstraint {
                    cash_floor: d.target,
                    upper_idle: None,
                })
            }
            ConstraintKind::MarginFloor => {
                maintenance_margin = Some(MaintenanceMarginConstraint {
                    margin_floor: d.target,
                    warning_margin: 0.0,
                })
            }
            ConstraintKind::Group => {
                if let Some(g) = &d.group {
                    group_constraints.push(GroupConstraint {
                        name: d.name.clone(),
                        members: g.members.clone(),
                        min_weight: g.min_weight,
                        max_weight: g.max_weight,
                    });
                }
            }
            ConstraintKind::FactorExposure => {
                factor_exposure_constraints.push(FactorExposureConstraint {
                    name: d.name.clone(),
                    target: d.target,
                    tolerance: d.tolerance.unwrap_or(0.0),
                    // cr-047: risk-model id and time source await assembly (DEBT-050 formal channel; transfer registered)
                    dimension: alfars_risk::Exposure {
                        model: alfars_risk::RiskModelId::new(0),
                        dimension: d.source.clone(),
                        value: 0.0,
                        at: alfars_core::temporal::Timestamp::from_u64(0),
                    },
                });
            }
        }
    }
    // Feasibility conflict (A-03 / I-02): long_only + market_neutral.
    if long_only && market_neutral {
        return Err(FeasibilityError::ConstraintConflict {
            // cr-047: built-in conflict constraints have no external declaration source (formal channel follows the global-seam CR; transfer registered)
            source: ConstraintSource {
                name: "long_only_market_neutral".into(),
                declaration: alfars_risk::ConstraintDeclId::new(0),
                version: "0".into(),
            },
        });
    }
    Ok(OptimizerConstraints {
        sources,
        long_only,
        market_neutral,
        full_investment,
        leverage_limit,
        max_assets,
        min_position,
        max_position,
        group_constraints,
        factor_exposure_constraints,
        turnover_limit,
        cash_buffer,
        maintenance_margin,
    })
}

/// Group-sum feasibility (I-02): min-weight sum > 1 or, under
/// full_investment, max-weight sum < 1 -> infeasible.
pub fn check_group_feasibility(cons: &OptimizerConstraints) -> Result<(), FeasibilityError> {
    if cons.group_constraints.is_empty() {
        return Ok(());
    }
    let min_sum: f64 = cons
        .group_constraints
        .iter()
        .filter_map(|g| g.min_weight)
        .sum();
    if min_sum > 1.0 {
        return Err(FeasibilityError::InfeasibleSet {
            reason: "group min weight sum > 1".into(),
        });
    }
    let max_sum: f64 = cons
        .group_constraints
        .iter()
        .filter_map(|g| g.max_weight)
        .sum();
    if cons.full_investment && max_sum < 1.0 {
        return Err(FeasibilityError::InfeasibleSet {
            reason: "full_investment group max weight sum < 1".into(),
        });
    }
    Ok(())
}
