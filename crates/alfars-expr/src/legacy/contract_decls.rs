//! Shared quarantined contract, dependency, and CS pipeline declaration DTOs
//! re-exported via `alfars_expr::legacy::registry` (breaks `factor_warehouse <-> registry`).

use std::collections::{HashMap, HashSet, VecDeque};

use alfars_contracts::domain_ids::expr::FactorId;
use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::{DatasetHandle, FieldName};
use alfars_core::time::{DateRange, Frequency};

use crate::ast::Expr;
use crate::checked::{CheckedExpr, OperatorConstructionClosureEntry};
use crate::error::FactorError;
use crate::operator::{OperatorId, OperatorRegistry};

// ---------------------------------------------------------------------------
// Minimal dependency declaration and internal forward-edge graph (from deps.rs)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct Dependency {
    pub kind: DependencyKind,
    pub role: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum DependencyKind {
    Factor(FactorId),
    Data(DatasetHandle),
}

#[derive(Clone)]
pub struct DependencyGraph {
    /// factor -> direct dependents (forward edges).
    forward: HashMap<FactorId, Vec<FactorId>>,
}

impl Default for DependencyGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl DependencyGraph {
    pub fn new() -> Self {
        Self {
            forward: HashMap::new(),
        }
    }

    pub(crate) fn register_factor_edges(&mut self, dependent: &FactorId, deps: &[Dependency]) {
        for dep in deps {
            if let DependencyKind::Factor(upstream) = &dep.kind {
                let dependents = self.forward.entry(upstream.clone()).or_default();
                if !dependents.contains(dependent) {
                    dependents.push(dependent.clone());
                }
            }
        }
    }

    pub(crate) fn transitive_dependents(&self, seed: &FactorId) -> Vec<FactorId> {
        let mut queue: VecDeque<FactorId> = VecDeque::from([seed.clone()]);
        let mut visited: HashSet<FactorId> = HashSet::new();
        let mut order: Vec<FactorId> = Vec::new();
        while let Some(f) = queue.pop_front() {
            if !visited.insert(f.clone()) {
                continue;
            }
            order.push(f.clone());
            if let Some(deps) = self.forward.get(&f) {
                for d in deps {
                    if !visited.contains(d) {
                        queue.push_back(d.clone());
                    }
                }
            }
        }
        order
    }
}

// ---------------------------------------------------------------------------
// Declaration-only CS pipeline DTOs (from cs.rs)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct CsPipelineDecl {
    pub winsorize: Option<WinsorDecl>,
    pub standardize: Option<StdDecl>,
    pub neutralize: Option<NeutralizeDecl>,
    pub missing: MissingHandlingDecl,
    pub statistics_window: StatsWindow,
}

impl CsPipelineDecl {
    pub(crate) fn validate(&self) -> Result<(), FactorError> {
        if self.statistics_window.length < 1 {
            return Err(FactorError::ContractViolation {
                detail: "statistics_window.length must be >= 1".to_string(),
            });
        }
        if !matches!(self.statistics_window.kind, StatsWindowKind::Rolling)
            || self.statistics_window.length != 1
        {
            return Err(FactorError::ContractViolation {
                detail: "CS statistics_window is executable only for Rolling length=1; multi-row Rolling/Expanding estimation semantics are not frozen and must not be ignored"
                    .to_string(),
            });
        }
        if let Some(w) = &self.winsorize {
            let (lower, upper) = w.bounds;
            if !lower.is_finite() || !upper.is_finite() || lower > upper {
                return Err(FactorError::ContractViolation {
                    detail: "winsor output bounds must be finite and ordered".to_string(),
                });
            }
            match w.method {
                WinsorMethod::Sigma(n) if !n.is_finite() || n < 0.0 => {
                    return Err(FactorError::ContractViolation {
                        detail: "winsor sigma must be finite and >= 0".to_string(),
                    });
                }
                WinsorMethod::Quantile(lo, hi)
                    if !lo.is_finite()
                        || !hi.is_finite()
                        || !(0.0..=1.0).contains(&lo)
                        || !(0.0..=1.0).contains(&hi)
                        || lo > hi =>
                {
                    return Err(FactorError::ContractViolation {
                        detail: "winsor quantile bounds must satisfy 0 <= lo <= hi <= 1"
                            .to_string(),
                    });
                }
                WinsorMethod::Sigma(_) | WinsorMethod::Quantile(_, _) => {}
            }
            return Err(FactorError::ContractViolation {
                detail: "CsPipeline WinsorDecl.bounds has no frozen numeric application; use the registered cs_winsor operator or obtain a reviewed contract before pipeline winsorization"
                    .to_string(),
            });
        }
        if self
            .missing
            .mapping
            .iter()
            .any(|(_, action)| !matches!(action, MissingAction::Leave))
        {
            return Err(FactorError::ContractViolation {
                detail: "CS missing-value repair/mark actions require authoritative QualityMark source/time provenance"
                    .to_string(),
            });
        }
        if let Some(n) = &self.neutralize {
            if n.factors.is_empty() {
                return Err(FactorError::ContractViolation {
                    detail: "neutralize requires at least one factor".to_string(),
                });
            }
            if n.factors
                .iter()
                .any(|factor| factor.field.as_str().is_empty())
            {
                return Err(FactorError::ContractViolation {
                    detail: "neutralize factor fields must be non-empty".to_string(),
                });
            }
            return Err(FactorError::ContractViolation {
                detail:
                    "neutralize requires external factor columns (seam pending; cr-l2-007 A-14)"
                        .to_string(),
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct WinsorDecl {
    pub method: WinsorMethod,
    pub bounds: (f64, f64),
}

#[derive(Debug, Clone, PartialEq)]
pub enum WinsorMethod {
    Sigma(f64),
    Quantile(f64, f64),
}

#[derive(Debug, Clone, PartialEq)]
pub struct StdDecl {
    pub method: StdMethod,
}

#[derive(Debug, Clone, PartialEq)]
pub enum StdMethod {
    ZScore,
    Rank,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NeutralizeDecl {
    pub factors: Vec<NeutralizeFactor>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NeutralizeFactor {
    pub field: FieldName,
    pub version: Option<alfars_core::ids::DataVersion>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MissingHandlingDecl {
    pub mapping: Vec<(MissingReason, MissingAction)>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum MissingAction {
    Leave,
    FillForward,
    Zero,
    Mark,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StatsWindow {
    pub kind: StatsWindowKind,
    pub length: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub enum StatsWindowKind {
    Rolling,
    Expanding,
}

// ---------------------------------------------------------------------------
// Factor contract declaration DTOs (shared by factor_warehouse & registry)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct FactorContract {
    pub id: FactorId,
    pub expression: Expr,
    pub output_freq: Frequency,
    pub market_params: MarketParamsDecl,
    pub coverage: CoverageDecl,
    pub premise: PremiseDecl,
    pub dependencies: Vec<Dependency>,
    pub cs_pipeline: Option<CsPipelineDecl>,
    pub operator_refs: Vec<OperatorId>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CheckedFactorContract {
    raw: FactorContract,
    expression: CheckedExpr,
    explicit_dependencies: Vec<Dependency>,
    operator_construction_closure: Vec<OperatorConstructionClosureEntry>,
}

impl CheckedFactorContract {
    pub fn check(raw: FactorContract, registry: &OperatorRegistry) -> Result<Self, FactorError> {
        let expression = registry.check_expr(raw.expression.clone())?;
        if raw.output_freq != expression.root_frequency() {
            return Err(contract_error(
                "factor contract output frequency does not match checked expression",
            ));
        }
        let mut expected_operators = expression
            .operator_construction_closure()
            .iter()
            .map(|entry| entry.operator().clone())
            .collect::<Vec<_>>();
        expected_operators.sort_by(|left, right| left.0.cmp(&right.0));
        let mut declared_operators = raw.operator_refs.clone();
        declared_operators.sort_by(|left, right| left.0.cmp(&right.0));
        if declared_operators.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(contract_error(
                "factor contract operator references must be unique",
            ));
        }
        if declared_operators != expected_operators {
            return Err(contract_error(
                "factor contract operator references do not match checked expression",
            ));
        }
        validate_explicit_dependencies(&raw.dependencies)?;
        Ok(Self {
            explicit_dependencies: raw.dependencies.clone(),
            operator_construction_closure: expression.operator_construction_closure().to_vec(),
            raw,
            expression,
        })
    }

    pub fn expression(&self) -> &CheckedExpr {
        &self.expression
    }

    pub fn explicit_dependencies(&self) -> &[Dependency] {
        &self.explicit_dependencies
    }

    pub fn operator_construction_closure(&self) -> &[OperatorConstructionClosureEntry] {
        &self.operator_construction_closure
    }

    pub fn raw(&self) -> &FactorContract {
        &self.raw
    }

    pub fn into_raw(self) -> FactorContract {
        self.raw
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GateEvidence {
    pub definition_doc: String,
    pub inspection_report: String,
    pub code_id: String,
    pub dependency_data: Vec<DatasetHandle>,
    pub version: String,
    pub author: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CoverageDecl {
    pub covered_range: Option<DateRange>,
    pub min_coverage: f64,
    pub expected_missing_ratio: f64,
    pub changes_watch: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PremiseDecl {
    pub premises: Vec<Premise>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Premise {
    pub kind: String,
    pub description: String,
    pub watch: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MarketParamsDecl {
    pub markets: Vec<MarketParams>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MarketParams {
    pub market: String,
    pub params: Vec<(String, f64)>,
    pub version: String,
}

fn contract_error(detail: impl Into<String>) -> FactorError {
    FactorError::ContractViolation {
        detail: detail.into(),
    }
}

fn validate_explicit_dependencies(dependencies: &[Dependency]) -> Result<(), FactorError> {
    let mut seen = HashSet::new();
    for dependency in dependencies {
        if dependency.role.trim().is_empty() {
            return Err(contract_error("factor dependency role must be nonempty"));
        }
        let key = match &dependency.kind {
            DependencyKind::Factor(id) => {
                if id.as_u64() == 0 {
                    return Err(contract_error(
                        "factor dependency must reference a registered FactorId",
                    ));
                }
                format!("factor:{}", id.as_u64())
            }
            DependencyKind::Data(handle) => {
                if handle.0 == 0 {
                    return Err(contract_error(
                        "Data dependency must reference a valid DatasetHandle",
                    ));
                }
                format!("data:{}", handle.0)
            }
        };
        if !seen.insert(key) {
            return Err(contract_error(
                "factor dependency declarations must be unique and nonconflicting",
            ));
        }
    }
    Ok(())
}
